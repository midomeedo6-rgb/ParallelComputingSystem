"""Performance evaluation formulas: Speedup, Efficiency, Imbalance, and Worker Utilization."""
from __future__ import annotations

from typing import List, Optional, Tuple
from core.models import WorkerMetric


def compute_speedup(sequential_time: Optional[float], parallel_time: float) -> Optional[float]:
    """Compute Speedup S = T_s / T_p."""
    if sequential_time is None or sequential_time <= 0 or parallel_time <= 0:
        return None
    return sequential_time / parallel_time


def compute_efficiency(speedup: Optional[float], num_workers: int) -> Optional[float]:
    """Compute Parallel Efficiency E = (S / P) * 100 (%)."""
    if speedup is None or num_workers <= 0:
        return None
    return (speedup / float(num_workers)) * 100.0


def compute_imbalance(worker_times: List[float]) -> float:
    """
    Compute Workload Imbalance (%) = ((T_max - T_avg) / T_avg) * 100.
    Returns 0.0 if fewer than 2 active workers or zero average time.
    """
    active = [t for t in worker_times if t > 0]
    if len(active) <= 1:
        return 0.0
    t_avg = sum(active) / len(active)
    if t_avg <= 1e-9:
        return 0.0
    t_max = max(active)
    return max(0.0, ((t_max - t_avg) / t_avg) * 100.0)


def finalize_worker_metrics(
    worker_metrics: List[WorkerMetric],
    wall_time_sec: float,
) -> Tuple[List[WorkerMetric], float, float]:
    """
    Populate idle_time_sec and utilization_pct on each WorkerMetric relative to total wall time.
    Returns (updated_metrics, imbalance_pct, avg_utilization_pct).
    """
    if not worker_metrics:
        return [], 0.0, 0.0

    denom = max(wall_time_sec, max((w.execution_time_sec for w in worker_metrics), default=0.0), 1e-6)
    for w in worker_metrics:
        w.idle_time_sec = max(0.0, denom - w.execution_time_sec)
        w.utilization_pct = min(100.0, max(0.0, (w.execution_time_sec / denom) * 100.0))

    imbalance = compute_imbalance([w.execution_time_sec for w in worker_metrics])
    avg_util = sum(w.utilization_pct for w in worker_metrics) / len(worker_metrics)
    return worker_metrics, imbalance, avg_util
