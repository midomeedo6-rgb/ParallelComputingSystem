"""Real-time CPU and RAM telemetry monitor using psutil."""
from __future__ import annotations

from dataclasses import dataclass
import os
import threading
import time
from typing import List, Tuple
import psutil


@dataclass
class SystemSample:
    timestamp: float
    cpu_pct: float
    ram_mb: float
    ram_pct: float


class SystemMonitor:
    """Background sampler for real-time CPU utilization and process-tree RAM usage."""

    def __init__(self, interval_sec: float = 0.25) -> None:
        self.interval_sec = interval_sec
        self._samples: List[SystemSample] = []
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._proc = psutil.Process(os.getpid())

    def start(self) -> None:
        with self._lock:
            self._samples.clear()
        self._stop_event.clear()
        # Prime psutil cpu_percent so first sample is non-zero accurate
        psutil.cpu_percent(interval=None)
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)

    def _sample_once(self) -> SystemSample:
        cpu_pct = float(psutil.cpu_percent(interval=None))
        vm = psutil.virtual_memory()
        rss_bytes = 0
        try:
            rss_bytes += self._proc.memory_info().rss
            for child in self._proc.children(recursive=True):
                try:
                    rss_bytes += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        ram_mb = rss_bytes / (1024.0 * 1024.0)
        return SystemSample(
            timestamp=time.perf_counter(),
            cpu_pct=cpu_pct,
            ram_mb=ram_mb,
            ram_pct=float(vm.percent),
        )

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            sample = self._sample_once()
            with self._lock:
                self._samples.append(sample)
            self._stop_event.wait(self.interval_sec)

    def latest(self) -> SystemSample:
        with self._lock:
            if self._samples:
                return self._samples[-1]
        return self._sample_once()

    def summary(self) -> Tuple[float, float, float, float]:
        """Return (cpu_avg_pct, cpu_peak_pct, ram_avg_mb, ram_peak_mb)."""
        with self._lock:
            samples = list(self._samples)
        if not samples:
            s = self._sample_once()
            return s.cpu_pct, s.cpu_pct, s.ram_mb, s.ram_mb
        cpus = [s.cpu_pct for s in samples]
        rams = [s.ram_mb for s in samples]
        return (
            sum(cpus) / len(cpus),
            max(cpus),
            sum(rams) / len(rams),
            max(rams),
        )

    @staticmethod
    def hardware_info() -> dict:
        vm = psutil.virtual_memory()
        return {
            "physical_cores": psutil.cpu_count(logical=False) or 1,
            "logical_cores": psutil.cpu_count(logical=True) or 1,
            "total_ram_gb": round(vm.total / (1024.0 ** 3), 2),
            "available_ram_gb": round(vm.available / (1024.0 ** 3), 2),
            "ram_used_pct": float(vm.percent),
            "cpu_pct": float(psutil.cpu_percent(interval=None)),
        }
