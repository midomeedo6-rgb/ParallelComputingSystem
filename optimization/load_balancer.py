"""Load Balancing analysis and Before/After optimization benchmark."""
from __future__ import annotations

from dataclasses import dataclass
import multiprocessing as mp
import time
from typing import Callable, Dict, List, Optional
import numpy as np

from algorithms.kmeans import initialize_centroids, kmeans_chunk_task
from core.models import WorkerMetric
from engines.task_scheduler import (
    ScheduledTask,
    build_load_balanced_order,
    build_static_assignments,
    run_task_batch_static,
)
from monitoring.performance_metrics import finalize_worker_metrics


@dataclass
class LoadBalanceComparison:
    before_strategy: str
    after_strategy: str
    before_time_sec: float
    after_time_sec: float
    before_imbalance_pct: float
    after_imbalance_pct: float
    before_utilization_pct: float
    after_utilization_pct: float
    improvement_pct: float
    before_workers: List[WorkerMetric]
    after_workers: List[WorkerMetric]


def run_load_balancing_benchmark(
    num_workers: int = 4,
    total_points: int = 40_000,
    seed: int = 42,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> LoadBalanceComparison:
    """
    Demonstrate workload imbalance under naive Static Scheduling with skewed chunk weights
    vs Load-Balanced Dynamic Work-Stealing (LPT ordering + fine-grained queue).
    """
    p = max(2, num_workers)
    rng = np.random.default_rng(seed)
    data = rng.normal(0.0, 4.0, size=(total_points, 4))
    centroids = initialize_centroids(data, k=5, seed=seed)

    # Create intentionally uneven chunk sizes (heavy tasks + light tasks) to expose static imbalance
    skew_chunks: List[np.ndarray] = []
    idx = 0
    step_sizes = [6500, 4500, 1200, 800, 6000, 900, 700, 5000, 1000, 700, 600, 5500]
    si = 0
    while idx < total_points:
        sz = min(step_sizes[si % len(step_sizes)], total_points - idx)
        skew_chunks.append(data[idx : idx + sz])
        idx += sz
        si += 1

    # Add simulated compute skew on heavy chunks (>4000 pts) so static assignment becomes imbalanced
    tasks = [
        ScheduledTask(
            task_id=i,
            payload=(ch, centroids, i, 45.0 if len(ch) > 4000 else 0.0),
            estimated_weight=float(len(ch)),
        )
        for i, ch in enumerate(skew_chunks)
    ]

    ctx = mp.get_context("spawn")

    # 1) BEFORE: Static Scheduling (pre-assigned contiguous blocks)
    if progress_cb:
        progress_cb("Running Static Scheduling (Before Load Balancing)...")
    pool = ctx.Pool(processes=p)
    t0 = time.perf_counter()
    before_acc: Dict[int, WorkerMetric] = {}
    try:
        buckets = build_static_assignments(tasks, p)
        handles = [
            pool.apply_async(run_task_batch_static, ((kmeans_chunk_task, [(t.task_id, t.payload) for t in b]),))
            for b in buckets if b
        ]
        for h in handles:
            for item in h.get():
                pid = int(item["worker_pid"])
                if pid not in before_acc:
                    before_acc[pid] = WorkerMetric(worker_id=f"Worker-{len(before_acc) + 1}", pid=pid)
                before_acc[pid].tasks_completed += 1
                before_acc[pid].execution_time_sec += float(item["exec_time"])
                before_acc[pid].items_processed += int(item["num_points"])
    finally:
        pool.close()
        pool.join()
    before_wall = time.perf_counter() - t0
    before_wms, before_imb, before_util = finalize_worker_metrics(list(before_acc.values()), before_wall)

    # 2) AFTER: Load-Balanced Dynamic Work-Stealing (LPT order + dynamic queue)
    if progress_cb:
        progress_cb("Running Load-Balanced Dynamic Scheduling (After Optimization)...")
    pool2 = ctx.Pool(processes=p)
    t1 = time.perf_counter()
    after_acc: Dict[int, WorkerMetric] = {}
    try:
        ordered = build_load_balanced_order(tasks)
        handles2 = [pool2.apply_async(kmeans_chunk_task, t.payload) for t in ordered]
        for h in handles2:
            item = h.get()
            pid = int(item["worker_pid"])
            if pid not in after_acc:
                after_acc[pid] = WorkerMetric(worker_id=f"Worker-{len(after_acc) + 1}", pid=pid)
            after_acc[pid].tasks_completed += 1
            after_acc[pid].execution_time_sec += float(item["exec_time"])
            after_acc[pid].items_processed += int(item["num_points"])
    finally:
        pool2.close()
        pool2.join()
    after_wall = time.perf_counter() - t1
    after_wms, after_imb, after_util = finalize_worker_metrics(list(after_acc.values()), after_wall)

    improvement = ((before_wall - after_wall) / before_wall * 100.0) if before_wall > 0 else 0.0

    return LoadBalanceComparison(
        before_strategy="Static Scheduling (Pre-Partitioned)",
        after_strategy="Load-Balanced (LPT + Dynamic Queue)",
        before_time_sec=before_wall,
        after_time_sec=after_wall,
        before_imbalance_pct=before_imb,
        after_imbalance_pct=after_imb,
        before_utilization_pct=before_util,
        after_utilization_pct=after_util,
        improvement_pct=improvement,
        before_workers=before_wms,
        after_workers=after_wms,
    )
