"""Task scheduling strategies: Static, Dynamic, and Load-Balanced (LPT order + shared dynamic queue).
Now also records per-task execution times for detailed analysis.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from core.models import SchedulingStrategy


@dataclass
class ScheduledTask:
    task_id: int
    payload: Any
    estimated_weight: float = 1.0
    assigned_worker_idx: Optional[int] = None


@dataclass
class TaskTimingRecord:
    """Per-task timing record for detailed analysis."""
    task_id: int
    worker_pid: int
    start_time: float = 0.0
    end_time: float   = 0.0
    exec_time_sec: float = 0.0
    success: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id":       self.task_id,
            "worker_pid":    self.worker_pid,
            "start_time":    self.start_time,
            "end_time":      self.end_time,
            "exec_time_sec": self.exec_time_sec,
            "success":       self.success,
        }


def build_static_assignments(
    tasks: Sequence[ScheduledTask],
    num_workers: int,
) -> List[List[ScheduledTask]]:
    """
    Static Scheduling: partition tasks across `num_workers` before execution starts.
    Each worker receives a contiguous fixed block of tasks regardless of runtime speed.
    """
    p = max(1, num_workers)
    buckets: List[List[ScheduledTask]] = [[] for _ in range(p)]
    if not tasks:
        return buckets
    n = len(tasks)
    base, rem = divmod(n, p)
    idx = 0
    for w in range(p):
        count = base + (1 if w < rem else 0)
        for _ in range(count):
            t = tasks[idx]
            t.assigned_worker_idx = w
            buckets[w].append(t)
            idx += 1
    return buckets


def build_load_balanced_order(tasks: Sequence[ScheduledTask]) -> List[ScheduledTask]:
    """
    Load-Balanced Ordering (Longest Processing Time first):
    Orders heavier tasks first so dynamic workers pull large chunks early and finish
    together with small tail chunks, minimizing tail latency and idle time.
    """
    return sorted(tasks, key=lambda t: t.estimated_weight, reverse=True)


def run_task_batch_static(fn_and_items: Tuple[Callable[..., Any], List[Tuple[int, tuple]]]) -> List[Any]:
    """Worker entrypoint for Static Scheduling: executes all pre-assigned tasks in one batch.
    Records per-task timing using the exec_time field returned by each task function.
    """
    fn, items = fn_and_items
    results = []
    for task_id, args in items:
        t_start = time.perf_counter()
        r = fn(*args)
        t_end   = time.perf_counter()
        # Attach timing record if not already present in result dict
        if isinstance(r, dict):
            if "task_start" not in r:
                r["task_start"] = t_start
            if "task_end" not in r:
                r["task_end"]   = t_end
            if "task_wall_sec" not in r:
                r["task_wall_sec"] = t_end - t_start
        results.append(r)
    return results


def collect_task_timings(task_results: List[Dict[str, Any]]) -> List[TaskTimingRecord]:
    """Extract per-task timing records from a flat list of raw task result dicts."""
    records: List[TaskTimingRecord] = []
    for r in task_results:
        if not isinstance(r, dict):
            continue
        rec = TaskTimingRecord(
            task_id      = r.get("task_id", -1),
            worker_pid   = r.get("worker_pid", 0),
            start_time   = r.get("task_start", 0.0),
            end_time     = r.get("task_end", 0.0),
            exec_time_sec= r.get("exec_time", r.get("task_wall_sec", 0.0)),
            success      = True,
        )
        records.append(rec)
    return records


def choose_effective_chunk_size(
    total_items: int,
    requested_chunk_size: int,
    num_workers: int,
    strategy: SchedulingStrategy,
) -> int:
    """
    For Load-Balanced scheduling, refine oversized chunks so there are at least
    3 * num_workers tasks available for dynamic work stealing without violating small chunks.
    """
    if strategy != SchedulingStrategy.LOAD_BALANCED:
        return max(1, requested_chunk_size)
    target_min_tasks = max(4, num_workers * 4)
    adaptive_cap = max(100, total_items // target_min_tasks)
    return max(1, min(requested_chunk_size, adaptive_cap))
