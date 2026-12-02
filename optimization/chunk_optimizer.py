"""Chunk-Size Optimization benchmark across [100, 1000, 10000, 50000]."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, List, Optional

from core.models import AlgorithmType, ExecutionMode, ExperimentConfig
from engines.multiprocessing_engine import MultiprocessingEngine
from engines.dask_engine import DaskEngine


REQUIRED_CHUNK_SIZES = [100, 1_000, 10_000, 50_000]


@dataclass
class ChunkBenchmarkRow:
    chunk_size: int
    total_tasks: int
    execution_time_sec: float
    task_creation_overhead_sec: float
    communication_overhead_sec: float
    worker_utilization_pct: float
    ram_peak_mb: float


def run_chunk_size_benchmark(
    base_config: ExperimentConfig,
    dataset: Any,
    chunk_sizes: Optional[List[int]] = None,
    progress_cb: Optional[Callable[[int, int, int], None]] = None,
) -> List[ChunkBenchmarkRow]:
    """
    Measure the impact of chunk size (100, 1000, 10000, 50000) on task creation overhead,
    communication overhead, worker utilization, peak RAM, and total execution time.
    """
    sizes = chunk_sizes or REQUIRED_CHUNK_SIZES
    rows: List[ChunkBenchmarkRow] = []

    engine = (
        DaskEngine()
        if base_config.execution_mode == ExecutionMode.DASK
        else MultiprocessingEngine()
    )

    # Cap iterations during chunk sweep if K-Means/PageRank to keep multi-run responsive
    sweep_iters = min(base_config.max_iterations, 5) if base_config.algorithm != AlgorithmType.MONTE_CARLO else base_config.max_iterations

    for idx, ch in enumerate(sizes):
        if progress_cb:
            progress_cb(idx + 1, len(sizes), ch)
        cfg = ExperimentConfig.from_dict(base_config.to_dict())
        cfg.chunk_size = ch
        cfg.max_iterations = sweep_iters
        cfg.simulate_worker_failure = False
        if cfg.execution_mode == ExecutionMode.SEQUENTIAL:
            cfg.execution_mode = ExecutionMode.MULTIPROCESSING

        res = engine.run(cfg, dataset)
        rows.append(
            ChunkBenchmarkRow(
                chunk_size=ch,
                total_tasks=res.total_tasks,
                execution_time_sec=res.execution_time_sec,
                task_creation_overhead_sec=res.task_creation_overhead_sec,
                communication_overhead_sec=res.communication_overhead_sec,
                worker_utilization_pct=res.avg_worker_utilization_pct,
                ram_peak_mb=res.ram_peak_mb,
            )
        )

    return rows
