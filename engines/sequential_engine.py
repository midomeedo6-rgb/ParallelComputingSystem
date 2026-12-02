"""Mode 1: Sequential single-process execution engine."""
from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional
import numpy as np

from algorithms.graph_processing import run_graph_sequential
from algorithms.kmeans import run_kmeans_sequential
from algorithms.monte_carlo import run_monte_carlo_sequential
from core.models import (
    AlgorithmType,
    ExecutionMode,
    ExperimentConfig,
    ExperimentResult,
    ProgressSnapshot,
    WorkerMetric,
)
from engines.base_engine import BaseExecutionEngine, CancelCheck, ProgressCallback
from monitoring.performance_metrics import finalize_worker_metrics
from monitoring.system_monitor import SystemMonitor


class SequentialEngine(BaseExecutionEngine):
    """Executes all algorithms strictly inside a single process without parallel workers."""

    def run(
        self,
        config: ExperimentConfig,
        dataset: Any,
        progress_cb: Optional[ProgressCallback] = None,
        cancel_check: Optional[CancelCheck] = None,
    ) -> ExperimentResult:
        monitor = SystemMonitor(interval_sec=0.2)
        monitor.start()
        t_start = time.perf_counter()
        pid = os.getpid()

        def emit(pct: float, done: int, total: int, msg: str) -> None:
            if not progress_cb:
                return
            sample = monitor.latest()
            elapsed = time.perf_counter() - t_start
            wm = WorkerMetric(
                worker_id="MainProcess-Seq",
                pid=pid,
                tasks_completed=done,
                tasks_failed=0,
                execution_time_sec=elapsed,
                utilization_pct=100.0,
                items_processed=config.dataset_size,
                status="Running" if pct < 100.0 else "Finished",
            )
            progress_cb(
                ProgressSnapshot(
                    progress_pct=pct,
                    execution_mode=ExecutionMode.SEQUENTIAL.value,
                    active_workers=1,
                    completed_tasks=done,
                    failed_tasks=0,
                    total_tasks=max(1, total),
                    cpu_usage_pct=sample.cpu_pct,
                    ram_usage_mb=sample.ram_mb,
                    ram_usage_pct=sample.ram_pct,
                    elapsed_time_sec=elapsed,
                    status_message=msg,
                    worker_metrics=[wm],
                )
            )

        algo_out: Dict[str, Any] = {}
        emit(2.0, 0, 1, f"Starting Sequential {config.algorithm.value}...")

        try:
            if config.algorithm == AlgorithmType.KMEANS:
                def km_cb(it: int, max_it: int, wcss: float) -> None:
                    emit(min(98.0, (it / max(1, max_it)) * 95.0), it, max_it, f"Iteration {it}/{max_it} | WCSS={wcss:,.2f}")

                algo_out = run_kmeans_sequential(
                    data=dataset,
                    k=config.num_clusters,
                    max_iterations=config.max_iterations,
                    tolerance=config.tolerance,
                    seed=config.random_seed,
                    chunk_size=config.chunk_size,
                    progress_cb=km_cb,
                    cancel_check=cancel_check,
                )
                total_tasks = max(1, algo_out.get("completed_tasks", 1))
                completed_tasks = total_tasks

            elif config.algorithm == AlgorithmType.GRAPH:
                def gr_cb(done: int, total: int) -> None:
                    emit(min(98.0, (done / max(1, total)) * 95.0), done, total, f"{config.graph_sub_algorithm.value}: step {done}/{total}")

                algo_out = run_graph_sequential(
                    graph=dataset,
                    sub_algorithm=config.graph_sub_algorithm.value,
                    source_node=config.source_node,
                    target_node=config.target_node,
                    num_sources=config.num_source_nodes,
                    damping=config.damping_factor,
                    max_iterations=config.max_iterations,
                    tolerance=config.tolerance,
                    chunk_size=config.chunk_size,
                    progress_cb=gr_cb,
                    cancel_check=cancel_check,
                )
                total_tasks = max(1, algo_out.get("completed_tasks", 1))
                completed_tasks = total_tasks

            else:  # Monte Carlo
                def mc_cb(done: int, total: int) -> None:
                    emit(min(98.0, (done / max(1, total)) * 95.0), done, total, f"Simulated batch {done}/{total}")

                algo_out = run_monte_carlo_sequential(
                    total_simulations=config.dataset_size,
                    initial_portfolio=config.initial_portfolio,
                    expected_return=config.expected_return,
                    volatility=config.volatility,
                    confidence_level=config.confidence_level,
                    time_horizon=config.time_horizon_years,
                    chunk_size=config.chunk_size,
                    seed=config.random_seed,
                    progress_cb=mc_cb,
                    cancel_check=cancel_check,
                )
                total_tasks = max(1, algo_out.get("completed_tasks", 1))
                completed_tasks = total_tasks
        finally:
            wall_time = time.perf_counter() - t_start
            monitor.stop()

        cpu_avg, cpu_peak, ram_avg, ram_peak = monitor.summary()
        stopped = bool(cancel_check and cancel_check())
        vis_payload = algo_out.pop("visualization_payload", {})
        if "centroids" in algo_out and isinstance(algo_out["centroids"], np.ndarray):
            algo_out["centroids"] = np.round(algo_out["centroids"], 4).tolist()

        worker_metrics, imbalance, avg_util = finalize_worker_metrics(
            [
                WorkerMetric(
                    worker_id="MainProcess-Seq",
                    pid=pid,
                    tasks_completed=completed_tasks,
                    tasks_failed=0,
                    execution_time_sec=wall_time,
                    items_processed=config.dataset_size,
                    status="Stopped" if stopped else "Finished",
                )
            ],
            wall_time,
        )

        emit(100.0 if not stopped else 0.0, completed_tasks, total_tasks, "Stopped" if stopped else "Completed")

        return ExperimentResult(
            config=config,
            status="Stopped" if stopped else "Completed",
            execution_time_sec=wall_time,
            cpu_avg_pct=cpu_avg,
            cpu_peak_pct=cpu_peak,
            ram_avg_mb=ram_avg,
            ram_peak_mb=ram_peak,
            completed_tasks=completed_tasks,
            failed_tasks=0,
            total_tasks=total_tasks,
            communication_overhead_sec=0.0,
            task_creation_overhead_sec=0.0,
            speedup=1.0,
            efficiency_pct=100.0,
            imbalance_pct=imbalance,
            avg_worker_utilization_pct=avg_util,
            worker_metrics=worker_metrics,
            algorithm_metrics=algo_out,
            visualization_payload=vis_payload,
        )
