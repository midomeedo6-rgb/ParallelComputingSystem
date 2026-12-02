"""Mode 2: Multi-Core Processing engine using Python multiprocessing."""
from __future__ import annotations

import multiprocessing as mp
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

from algorithms.graph_processing import (
    bfs_batch_task,
    build_graph_vis_payload,
    degree_centrality_chunk_task,
    pagerank_chunk_task,
    shortest_path_batch_task,
)
from algorithms.kmeans import (
    assign_labels_sample,
    initialize_centroids,
    kmeans_chunk_task,
    merge_kmeans_iterations,
)
from algorithms.monte_carlo import merge_monte_carlo_partials, monte_carlo_chunk_task
from core.models import (
    AlgorithmType,
    ExecutionMode,
    ExperimentConfig,
    ExperimentResult,
    ProgressSnapshot,
    SchedulingStrategy,
    WorkerMetric,
)
from data.dataset_generator import GraphData
from engines.base_engine import (
    BaseExecutionEngine,
    CancelCheck,
    ProgressCallback,
    build_graph_pairs,
    build_graph_sources,
    split_array_chunks,
    split_counts,
    split_node_ranges,
)
from engines.task_scheduler import (
    ScheduledTask,
    build_load_balanced_order,
    build_static_assignments,
    choose_effective_chunk_size,
    run_task_batch_static,
)
from monitoring.performance_metrics import finalize_worker_metrics
from monitoring.system_monitor import SystemMonitor


class MultiprocessingEngine(BaseExecutionEngine):
    """Executes chunked workloads across multiple CPU processes using multiprocessing.Pool."""

    def _dispatch_tasks(
        self,
        pool: mp.pool.Pool,
        fn: Callable[..., Any],
        tasks: List[ScheduledTask],
        num_workers: int,
        strategy: SchedulingStrategy,
        on_task_done: Callable[[int, int, Dict[str, Any]], None],
        cancel_check: Optional[CancelCheck],
    ) -> Tuple[List[Dict[str, Any]], float, int]:
        """Dispatch tasks via Static or Dynamic/Load-Balanced scheduling and return (results, overhead, failed)."""
        total_tasks = len(tasks)
        results: List[Dict[str, Any]] = []
        failed = 0
        t_create_start = time.perf_counter()

        if strategy == SchedulingStrategy.STATIC:
            buckets = build_static_assignments(tasks, num_workers)
            async_handles = []
            for bucket in buckets:
                if not bucket:
                    continue
                items = [(t.task_id, t.payload) for t in bucket]
                async_handles.append(pool.apply_async(run_task_batch_static, ((fn, items),)))
            t_create = time.perf_counter() - t_create_start

            done_count = 0
            for handle in async_handles:
                while not handle.ready():
                    if cancel_check and cancel_check():
                        return results, t_create, failed
                    time.sleep(0.02)
                try:
                    batch_out = handle.get()
                    for item in batch_out:
                        results.append(item)
                        done_count += 1
                        on_task_done(done_count, total_tasks, item)
                except Exception:
                    failed += 1
            return results, t_create, failed

        # Dynamic or Load-Balanced scheduling
        ordered = (
            build_load_balanced_order(tasks)
            if strategy == SchedulingStrategy.LOAD_BALANCED
            else list(tasks)
        )
        pending = [pool.apply_async(fn, t.payload) for t in ordered]
        t_create = time.perf_counter() - t_create_start

        done_count = 0
        remaining = list(pending)
        while remaining:
            if cancel_check and cancel_check():
                return results, t_create, failed
            still_running = []
            progressed = False
            for h in remaining:
                if h.ready():
                    progressed = True
                    try:
                        res = h.get()
                        results.append(res)
                        done_count += 1
                        on_task_done(done_count, total_tasks, res)
                    except Exception:
                        failed += 1
                else:
                    still_running.append(h)
            remaining = still_running
            if not progressed and remaining:
                time.sleep(0.015)

        return results, t_create, failed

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
        num_workers = max(1, config.num_workers)
        worker_acc: Dict[int, WorkerMetric] = {}
        total_create_overhead = 0.0
        total_completed = 0
        total_failed = 0
        total_tasks_planned = 0

        def record_worker(res: Dict[str, Any]) -> None:
            pid = int(res.get("worker_pid", 0))
            if pid not in worker_acc:
                worker_acc[pid] = WorkerMetric(
                    worker_id=f"MP-Worker-{len(worker_acc) + 1}",
                    pid=pid,
                    status="Running",
                )
            wm = worker_acc[pid]
            wm.tasks_completed += 1
            wm.execution_time_sec += float(res.get("exec_time", 0.0))
            wm.items_processed += int(res.get("num_points", res.get("num_items", res.get("n_sims", 0))))

        def emit(pct: float, done: int, total: int, msg: str) -> None:
            if not progress_cb:
                return
            sample = monitor.latest()
            elapsed = time.perf_counter() - t_start
            progress_cb(
                ProgressSnapshot(
                    progress_pct=pct,
                    execution_mode=ExecutionMode.MULTIPROCESSING.value,
                    active_workers=num_workers,
                    completed_tasks=done,
                    failed_tasks=total_failed,
                    total_tasks=max(1, total),
                    cpu_usage_pct=sample.cpu_pct,
                    ram_usage_mb=sample.ram_mb,
                    ram_usage_pct=sample.ram_pct,
                    elapsed_time_sec=elapsed,
                    status_message=msg,
                    worker_metrics=list(worker_acc.values()),
                )
            )

        ctx = mp.get_context("spawn")
        pool = ctx.Pool(processes=num_workers)
        algo_out: Dict[str, Any] = {}
        emit(2.0, 0, 1, f"Spawned {num_workers} Multiprocessing workers ({config.scheduling_strategy.value})...")

        try:
            if config.algorithm == AlgorithmType.KMEANS:
                data: np.ndarray = dataset
                eff_chunk = choose_effective_chunk_size(
                    len(data), config.chunk_size, num_workers, config.scheduling_strategy
                )
                chunks = split_array_chunks(data, eff_chunk)
                centroids = initialize_centroids(data, config.num_clusters, config.random_seed)
                wcss_history: List[float] = []
                iterations_run = 0
                converged = False
                total_tasks_planned = len(chunks) * config.max_iterations

                for it in range(config.max_iterations):
                    if cancel_check and cancel_check():
                        break
                    tasks = [
                        ScheduledTask(
                            task_id=idx,
                            payload=(chunk, centroids, idx),
                            estimated_weight=float(len(chunk)),
                        )
                        for idx, chunk in enumerate(chunks)
                    ]

                    def on_done(d: int, tot: int, item: Dict[str, Any]) -> None:
                        nonlocal total_completed
                        total_completed += 1
                        record_worker(item)
                        pct = min(98.0, ((it * len(chunks) + d) / max(1, total_tasks_planned)) * 95.0)
                        emit(pct, total_completed, total_tasks_planned, f"Iter {it + 1}/{config.max_iterations} | Task {d}/{tot}")

                    partials, c_ov, failed = self._dispatch_tasks(
                        pool, kmeans_chunk_task, tasks, num_workers, config.scheduling_strategy, on_done, cancel_check
                    )
                    total_create_overhead += c_ov
                    total_failed += failed
                    if cancel_check and cancel_check():
                        break
                    if not partials:
                        break

                    new_centroids, total_wcss, shift = merge_kmeans_iterations(
                        partials, centroids, data, config.random_seed, it
                    )
                    wcss_history.append(total_wcss)
                    centroids = new_centroids
                    iterations_run = it + 1
                    if shift <= config.tolerance:
                        converged = True
                        total_tasks_planned = total_completed
                        break

                final_part = kmeans_chunk_task(data, centroids, task_id=total_completed)
                algo_out = {
                    "centroids": np.round(centroids, 4).tolist(),
                    "wcss": float(final_part["partial_wcss"]),
                    "wcss_history": wcss_history,
                    "iterations": iterations_run,
                    "converged": converged,
                    "cluster_sizes": final_part["partial_counts"].tolist(),
                    "effective_chunk_size": eff_chunk,
                    "visualization_payload": assign_labels_sample(data, centroids),
                }

            elif config.algorithm == AlgorithmType.GRAPH:
                graph: GraphData = dataset
                sub = config.graph_sub_algorithm.value.lower()

                if "bfs" in sub and "shortest" not in sub:
                    sources = build_graph_sources(graph, config)
                    batch_sz = max(1, min(len(sources), max(1, config.chunk_size // 200)))
                    source_batches = [sources[i : i + batch_sz] for i in range(0, len(sources), batch_sz)]
                    # Ensure enough tasks for multiple workers
                    if len(source_batches) < num_workers and len(sources) >= num_workers:
                        source_batches = [[s] for s in sources]
                    tasks = [
                        ScheduledTask(task_id=i, payload=(graph.adj, b, i), estimated_weight=float(len(b)))
                        for i, b in enumerate(source_batches)
                    ]
                    total_tasks_planned = len(tasks)

                    def on_done(d: int, tot: int, item: Dict[str, Any]) -> None:
                        nonlocal total_completed
                        total_completed += 1
                        record_worker(item)
                        emit(min(98.0, (d / max(1, tot)) * 95.0), total_completed, tot, f"BFS batch {d}/{tot}")

                    partials, c_ov, failed = self._dispatch_tasks(
                        pool, bfs_batch_task, tasks, num_workers, config.scheduling_strategy, on_done, cancel_check
                    )
                    total_create_overhead += c_ov
                    total_failed += failed
                    partials.sort(key=lambda p: p["task_id"])
                    all_bfs = [r for p in partials for r in p["results"]]
                    primary = all_bfs[0] if all_bfs else {"source": 0, "reachable_count": 0, "max_distance": 0, "visit_order_sample": []}
                    avg_reach = float(np.mean([r["reachable_count"] for r in all_bfs])) if all_bfs else 0.0
                    algo_out = {
                        "sub_algorithm": config.graph_sub_algorithm.value,
                        "sources_tested": len(all_bfs),
                        "primary_source": primary["source"],
                        "reachable_nodes": primary["reachable_count"],
                        "avg_reachable_nodes": avg_reach,
                        "max_bfs_depth": primary["max_distance"],
                        "visit_order_sample": primary["visit_order_sample"][:15],
                        "visualization_payload": build_graph_vis_payload(graph, highlight_path=primary["visit_order_sample"][:12], metric_label="Out-Degree"),
                    }

                elif "shortest" in sub:
                    weighted = "dijkstra" in sub or graph.weighted
                    pairs = build_graph_pairs(graph, config)
                    pair_batches = [[p] for p in pairs] if len(pairs) >= num_workers else [pairs]
                    tasks = [
                        ScheduledTask(task_id=i, payload=(graph.adj, b, weighted, i), estimated_weight=float(len(b)))
                        for i, b in enumerate(pair_batches)
                    ]
                    total_tasks_planned = len(tasks)

                    def on_done(d: int, tot: int, item: Dict[str, Any]) -> None:
                        nonlocal total_completed
                        total_completed += 1
                        record_worker(item)
                        emit(min(98.0, (d / max(1, tot)) * 95.0), total_completed, tot, f"Shortest Path {d}/{tot}")

                    partials, c_ov, failed = self._dispatch_tasks(
                        pool, shortest_path_batch_task, tasks, num_workers, config.scheduling_strategy, on_done, cancel_check
                    )
                    total_create_overhead += c_ov
                    total_failed += failed
                    partials.sort(key=lambda p: p["task_id"])
                    all_sp = [r for p in partials for r in p["results"]]
                    primary = all_sp[0] if all_sp else {"source": 0, "target": 0, "distance": -1, "path": []}
                    valid_dists = [r["distance"] for r in all_sp if r["distance"] >= 0]
                    algo_out = {
                        "sub_algorithm": config.graph_sub_algorithm.value,
                        "weighted": weighted,
                        "pairs_tested": len(all_sp),
                        "primary_source": primary["source"],
                        "primary_target": primary["target"],
                        "shortest_distance": primary["distance"],
                        "shortest_path": primary["path"][:20],
                        "path_hops": max(0, len(primary["path"]) - 1),
                        "avg_pair_distance": float(np.mean(valid_dists)) if valid_dists else -1.0,
                        "visualization_payload": build_graph_vis_payload(graph, highlight_path=primary["path"], metric_label="Out-Degree"),
                    }

                elif "pagerank" in sub:
                    n = graph.num_nodes
                    eff_chunk = choose_effective_chunk_size(
                        n, config.chunk_size, num_workers, config.scheduling_strategy
                    )
                    ranges = split_node_ranges(n, eff_chunk)
                    out_degrees = np.array([len(graph.adj[i]) for i in range(n)], dtype=np.int32)
                    dangling_nodes = np.where(out_degrees == 0)[0]
                    pr = np.full(n, 1.0 / n, dtype=np.float64)
                    iterations_run = 0
                    converged = False
                    total_tasks_planned = len(ranges) * config.max_iterations

                    for it in range(config.max_iterations):
                        if cancel_check and cancel_check():
                            break
                        dangling_mass = float(np.sum(pr[dangling_nodes])) if len(dangling_nodes) > 0 else 0.0
                        tasks = [
                            ScheduledTask(
                                task_id=idx,
                                payload=(
                                    s, e, graph.in_adj[s:e], out_degrees, pr,
                                    dangling_mass, config.damping_factor, n, idx
                                ),
                                estimated_weight=float(sum(len(graph.in_adj[u]) for u in range(s, e)) + (e - s)),
                            )
                            for idx, (s, e) in enumerate(ranges)
                        ]

                        def on_done(d: int, tot: int, item: Dict[str, Any]) -> None:
                            nonlocal total_completed
                            total_completed += 1
                            record_worker(item)
                            pct = min(98.0, ((it * len(ranges) + d) / max(1, total_tasks_planned)) * 95.0)
                            emit(pct, total_completed, total_tasks_planned, f"PageRank iter {it + 1}/{config.max_iterations}")

                        partials, c_ov, failed = self._dispatch_tasks(
                            pool, pagerank_chunk_task, tasks, num_workers, config.scheduling_strategy, on_done, cancel_check
                        )
                        total_create_overhead += c_ov
                        total_failed += failed
                        if cancel_check and cancel_check():
                            break

                        pr_next = np.empty(n, dtype=np.float64)
                        total_diff = 0.0
                        for part in partials:
                            pr_next[part["node_start"]:part["node_end"]] = part["pr_chunk"]
                            total_diff += float(part["local_diff"])
                        pr_sum = float(np.sum(pr_next))
                        if pr_sum > 0:
                            pr_next /= pr_sum
                        pr = pr_next
                        iterations_run = it + 1
                        if total_diff <= config.tolerance:
                            converged = True
                            total_tasks_planned = total_completed
                            break

                    top_idx = np.argsort(pr)[::-1][:10]
                    algo_out = {
                        "sub_algorithm": config.graph_sub_algorithm.value,
                        "iterations": iterations_run,
                        "converged": converged,
                        "pagerank_sum": float(np.sum(pr)),
                        "max_pagerank": float(np.max(pr)),
                        "min_pagerank": float(np.min(pr)),
                        "top_nodes": [(int(i), round(float(pr[i]), 6)) for i in top_idx],
                        "visualization_payload": build_graph_vis_payload(graph, scores=pr, metric_label="PageRank"),
                    }

                else:  # Degree Centrality
                    n = graph.num_nodes
                    eff_chunk = choose_effective_chunk_size(
                        n, config.chunk_size, num_workers, config.scheduling_strategy
                    )
                    ranges = split_node_ranges(n, eff_chunk)
                    tasks = [
                        ScheduledTask(
                            task_id=idx,
                            payload=(s, e, graph.adj[s:e], graph.in_adj[s:e], n, graph.directed, idx),
                            estimated_weight=float(e - s),
                        )
                        for idx, (s, e) in enumerate(ranges)
                    ]
                    total_tasks_planned = len(tasks)

                    def on_done(d: int, tot: int, item: Dict[str, Any]) -> None:
                        nonlocal total_completed
                        total_completed += 1
                        record_worker(item)
                        emit(min(98.0, (d / max(1, tot)) * 95.0), total_completed, tot, f"Degree Centrality {d}/{tot}")

                    partials, c_ov, failed = self._dispatch_tasks(
                        pool, degree_centrality_chunk_task, tasks, num_workers, config.scheduling_strategy, on_done, cancel_check
                    )
                    total_create_overhead += c_ov
                    total_failed += failed
                    in_c = np.empty(n, dtype=np.float64)
                    out_c = np.empty(n, dtype=np.float64)
                    for part in partials:
                        s, e = part["node_start"], part["node_end"]
                        in_c[s:e] = part["in_centrality"]
                        out_c[s:e] = part["out_centrality"]
                    combined = (in_c + out_c) / 2.0 if graph.directed else out_c
                    top_idx = np.argsort(combined)[::-1][:10]
                    algo_out = {
                        "sub_algorithm": config.graph_sub_algorithm.value,
                        "directed": graph.directed,
                        "mean_in_centrality": float(np.mean(in_c)),
                        "mean_out_centrality": float(np.mean(out_c)),
                        "max_in_centrality": float(np.max(in_c)),
                        "max_out_centrality": float(np.max(out_c)),
                        "top_nodes": [(int(i), round(float(combined[i]), 6)) for i in top_idx],
                        "visualization_payload": build_graph_vis_payload(graph, scores=combined, metric_label="Degree Centrality"),
                    }

            else:  # Monte Carlo
                eff_chunk = choose_effective_chunk_size(
                    config.dataset_size, max(1_000, config.chunk_size), num_workers, config.scheduling_strategy
                )
                counts = split_counts(config.dataset_size, eff_chunk)
                master_seq = np.random.SeedSequence(config.random_seed)
                child_seeds = master_seq.spawn(len(counts))
                tasks = [
                    ScheduledTask(
                        task_id=idx,
                        payload=(
                            cnt, config.initial_portfolio, config.expected_return,
                            config.volatility, config.time_horizon_years, child_seed, idx
                        ),
                        estimated_weight=float(cnt),
                    )
                    for idx, (cnt, child_seed) in enumerate(zip(counts, child_seeds))
                ]
                total_tasks_planned = len(tasks)

                def on_done(d: int, tot: int, item: Dict[str, Any]) -> None:
                    nonlocal total_completed
                    total_completed += 1
                    record_worker(item)
                    emit(min(98.0, (d / max(1, tot)) * 95.0), total_completed, tot, f"Monte Carlo chunk {d}/{tot}")

                partials, c_ov, failed = self._dispatch_tasks(
                    pool, monte_carlo_chunk_task, tasks, num_workers, config.scheduling_strategy, on_done, cancel_check
                )
                total_create_overhead += c_ov
                total_failed += failed
                if partials:
                    algo_out = merge_monte_carlo_partials(
                        partials, config.initial_portfolio, config.confidence_level
                    )
                    algo_out["effective_chunk_size"] = eff_chunk

        finally:
            if cancel_check and cancel_check():
                pool.terminate()
                pool.join()
            else:
                pool.close()
                pool.join()
            wall_time = time.perf_counter() - t_start
            monitor.stop()

        cpu_avg, cpu_peak, ram_avg, ram_peak = monitor.summary()
        stopped = bool(cancel_check and cancel_check())
        vis_payload = algo_out.pop("visualization_payload", {})

        for wm in worker_acc.values():
            wm.status = "Stopped" if stopped else "Finished"

        worker_metrics, imbalance, avg_util = finalize_worker_metrics(
            list(worker_acc.values()), wall_time
        )
        total_worker_cpu_time = sum(w.execution_time_sec for w in worker_metrics)
        effective_parallel_compute = total_worker_cpu_time / max(1, len(worker_metrics))
        comm_overhead = max(0.0, wall_time - effective_parallel_compute - total_create_overhead)

        emit(100.0 if not stopped else 0.0, total_completed, max(1, total_tasks_planned), "Stopped" if stopped else "Completed")

        return ExperimentResult(
            config=config,
            status="Stopped" if stopped else "Completed",
            execution_time_sec=wall_time,
            cpu_avg_pct=cpu_avg,
            cpu_peak_pct=cpu_peak,
            ram_avg_mb=ram_avg,
            ram_peak_mb=ram_peak,
            completed_tasks=total_completed,
            failed_tasks=total_failed,
            total_tasks=max(1, total_tasks_planned),
            communication_overhead_sec=comm_overhead,
            task_creation_overhead_sec=total_create_overhead,
            imbalance_pct=imbalance,
            avg_worker_utilization_pct=avg_util,
            worker_metrics=worker_metrics,
            algorithm_metrics=algo_out,
            visualization_payload=vis_payload,
        )
