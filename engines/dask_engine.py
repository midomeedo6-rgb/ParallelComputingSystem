"""Mode 3: Distributed Processing engine using Dask Distributed with real Fault Tolerance."""
from __future__ import annotations

from datetime import datetime
import logging
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import psutil

from dask.distributed import Client, LocalCluster, as_completed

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
    FaultRecoveryInfo,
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
)
from monitoring.performance_metrics import finalize_worker_metrics
from monitoring.system_monitor import SystemMonitor


def _dask_batch_wrapper(fn: Callable[..., Any], items: List[Tuple[int, tuple]]) -> List[Any]:
    return [fn(*args) for _, args in items]


class DaskEngine(BaseExecutionEngine):
    """
    Executes distributed tasks across a local Dask Distributed cluster (LocalCluster + Client).
    Supports Static/Dynamic/Load-Balanced scheduling, communication overhead measurement,
    worker state tracking, and live worker crash simulation & task recovery.
    """

    def __init__(self) -> None:
        self._manual_failure_requested = False

    def trigger_worker_failure(self) -> None:
        """Allow GUI 'Simulate Worker Failure' button to inject a failure mid-run."""
        self._manual_failure_requested = True

    def _run_dask_tasks(
        self,
        client: Client,
        fn: Callable[..., Any],
        tasks: List[ScheduledTask],
        num_workers: int,
        strategy: SchedulingStrategy,
        fault_info: FaultRecoveryInfo,
        simulate_failure: bool,
        failure_after_n: int,
        on_task_done: Callable[[int, int, Dict[str, Any]], None],
        on_fault_event: Callable[[str], None],
        cancel_check: Optional[CancelCheck],
        t_run_start: float,
    ) -> Tuple[List[Dict[str, Any]], float, float, int]:
        """
        Submit tasks to Dask Distributed, track communication overhead, and optionally
        simulate a real worker crash + detect failure + recover unfinished tasks.
        """
        total_tasks = len(tasks)
        results: List[Dict[str, Any]] = []
        failed_count = 0

        t_submit_start = time.perf_counter()
        future_to_task: Dict[Any, ScheduledTask] = {}
        worker_addrs = list(client.scheduler_info().get("workers", {}).keys())

        if strategy == SchedulingStrategy.STATIC and not simulate_failure:
            buckets = build_static_assignments(tasks, len(worker_addrs) or num_workers)
            for w_idx, bucket in enumerate(buckets):
                if not bucket:
                    continue
                target_worker = [worker_addrs[w_idx % len(worker_addrs)]] if worker_addrs else None
                items = [(t.task_id, t.payload) for t in bucket]
                fut = client.submit(_dask_batch_wrapper, fn, items, workers=target_worker, pure=False, retries=2)
                future_to_task[fut] = bucket[0]
        else:
            ordered = (
                build_load_balanced_order(tasks)
                if strategy == SchedulingStrategy.LOAD_BALANCED
                else list(tasks)
            )
            # For Static + fault simulation, still pin individual tasks round-robin so we can track per-task recovery
            for idx, t in enumerate(ordered):
                target = None
                if strategy == SchedulingStrategy.STATIC and worker_addrs:
                    target = [worker_addrs[idx % len(worker_addrs)]]
                fut = client.submit(fn, *t.payload, workers=target, pure=False, retries=2)
                future_to_task[fut] = t

        create_overhead = time.perf_counter() - t_submit_start

        done_count = 0
        failure_injected = fault_info.failure_simulated
        t_gather_start = time.perf_counter()
        resubmitted_tasks: List[ScheduledTask] = []

        ac = as_completed(list(future_to_task.keys()), with_results=False)
        for fut in ac:
            if cancel_check and cancel_check():
                for f in future_to_task:
                    f.cancel()
                break

            task_obj = future_to_task[fut]
            try:
                res = fut.result()
                if isinstance(res, list):
                    for item in res:
                        results.append(item)
                        done_count += 1
                        on_task_done(done_count, total_tasks, item)
                else:
                    results.append(res)
                    done_count += 1
                    on_task_done(done_count, total_tasks, res)
            except Exception as exc:
                failed_count += 1
                fault_info.affected_tasks += 1
                resubmitted_tasks.append(task_obj)
                on_fault_event(f"Task {task_obj.task_id} interrupted ({type(exc).__name__}); queued for recovery.")

            # Trigger genuine worker process termination mid-computation if requested
            should_fail = (simulate_failure or self._manual_failure_requested) and not failure_injected
            if should_fail and done_count >= min(max(1, failure_after_n), max(1, total_tasks - 1)):
                failure_injected = True
                self._manual_failure_requested = False
                info_now = client.scheduler_info().get("workers", {})
                live_addrs = list(info_now.keys())
                if len(live_addrs) >= 2:
                    victim_addr = live_addrs[0]
                    victim_meta = info_now[victim_addr]
                    victim_pid = victim_meta.get("pid")
                    victim_name = victim_meta.get("name", victim_addr)
                    fault_info.failure_simulated = True
                    fault_info.failed_worker_name = f"{victim_name} (PID {victim_pid})"
                    fault_info.failure_time_sec = time.perf_counter() - t_run_start
                    fault_info.failure_timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                    # Estimate remaining unfinished tasks on victim
                    remaining_count = max(1, total_tasks - done_count)
                    estimated_on_victim = max(1, remaining_count // len(live_addrs))
                    fault_info.affected_tasks += estimated_on_victim
                    try:
                        if victim_pid:
                            psutil.Process(int(victim_pid)).kill()
                        else:
                            client.retire_workers([victim_addr], close_workers=True)
                        on_fault_event(
                            f"WORKER FAILURE DETECTED: {fault_info.failed_worker_name} crashed at "
                            f"{fault_info.failure_time_sec:.2f}s! Rescheduling ~{estimated_on_victim} tasks to surviving workers."
                        )
                    except Exception as kill_exc:
                        on_fault_event(f"Worker termination note: {kill_exc}")
                    fault_info.recovered_tasks += estimated_on_victim
                elif len(live_addrs) == 1:
                    fault_info.failure_simulated = True
                    fault_info.failed_worker_name = "Single-Worker Pool"
                    fault_info.failure_time_sec = time.perf_counter() - t_run_start
                    fault_info.failure_timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                    fault_info.recovery_notes = (
                        "Cannot terminate the sole remaining worker without losing all compute capacity; "
                        "at least 2 workers are required for failover."
                    )
                    on_fault_event(fault_info.recovery_notes)

        # Explicitly recover any tasks that raised CancelledError/KilledWorker beyond Dask's built-in retries
        if resubmitted_tasks and not (cancel_check and cancel_check()):
            surviving = list(client.scheduler_info().get("workers", {}).keys())
            if surviving:
                recovery_futs = [
                    client.submit(fn, *t.payload, pure=False, retries=1)
                    for t in resubmitted_tasks
                ]
                for rf in recovery_futs:
                    try:
                        r_out = rf.result()
                        results.append(r_out)
                        done_count += 1
                        fault_info.recovered_tasks += 1
                        on_task_done(done_count, total_tasks, r_out)
                    except Exception:
                        fault_info.lost_tasks += 1
                fault_info.recovery_notes = (
                    f"Detected crash of {fault_info.failed_worker_name} at {fault_info.failure_time_sec:.2f}s. "
                    f"Recovered {fault_info.recovered_tasks} tasks on {len(surviving)} surviving worker(s)."
                )
            else:
                fault_info.lost_tasks += len(resubmitted_tasks)
                fault_info.computation_completed = False
                fault_info.recovery_notes = "No surviving workers available to recover failed tasks."
        elif fault_info.failure_simulated and not fault_info.recovery_notes:
            surviving = list(client.scheduler_info().get("workers", {}).keys())
            fault_info.recovery_notes = (
                f"Detected crash of {fault_info.failed_worker_name} at {fault_info.failure_time_sec:.2f}s. "
                f"Dask automatically rescheduled ~{fault_info.recovered_tasks} affected tasks onto "
                f"{len(surviving)} surviving worker(s) and completed the computation."
            )

        gather_elapsed = time.perf_counter() - t_gather_start
        return results, create_overhead, gather_elapsed, failed_count

    def run(
        self,
        config: ExperimentConfig,
        dataset: Any,
        progress_cb: Optional[ProgressCallback] = None,
        cancel_check: Optional[CancelCheck] = None,
    ) -> ExperimentResult:
        self._manual_failure_requested = False
        monitor = SystemMonitor(interval_sec=0.2)
        monitor.start()
        t_start = time.perf_counter()

        # Ensure at least 2 workers if fault-tolerance failover simulation is enabled
        effective_workers = max(2, config.num_workers) if config.simulate_worker_failure else max(1, config.num_workers)
        worker_acc: Dict[int, WorkerMetric] = {}
        total_create_overhead = 0.0
        total_completed = 0
        total_failed = 0
        total_tasks_planned = 0
        fault_info = FaultRecoveryInfo()
        latest_fault_msg: Optional[str] = None

        def record_worker(res: Dict[str, Any]) -> None:
            pid = int(res.get("worker_pid", 0))
            if pid not in worker_acc:
                worker_acc[pid] = WorkerMetric(
                    worker_id=f"Dask-Worker-{len(worker_acc) + 1}",
                    pid=pid,
                    status="Running",
                )
            wm = worker_acc[pid]
            wm.tasks_completed += 1
            wm.execution_time_sec += float(res.get("exec_time", 0.0))
            wm.items_processed += int(res.get("num_points", res.get("num_items", res.get("n_sims", 0))))

        def emit(pct: float, done: int, total: int, msg: str, fault_evt: Optional[str] = None) -> None:
            if not progress_cb:
                return
            sample = monitor.latest()
            elapsed = time.perf_counter() - t_start
            active = max(1, effective_workers - (1 if fault_info.failure_simulated else 0))
            progress_cb(
                ProgressSnapshot(
                    progress_pct=pct,
                    execution_mode=ExecutionMode.DASK.value,
                    active_workers=active,
                    completed_tasks=done,
                    failed_tasks=total_failed,
                    total_tasks=max(1, total),
                    cpu_usage_pct=sample.cpu_pct,
                    ram_usage_mb=sample.ram_mb,
                    ram_usage_pct=sample.ram_pct,
                    elapsed_time_sec=elapsed,
                    status_message=msg,
                    worker_metrics=list(worker_acc.values()),
                    fault_event=fault_evt,
                )
            )

        def on_fault(msg: str) -> None:
            nonlocal latest_fault_msg
            latest_fault_msg = msg
            emit(0.0, total_completed, max(1, total_tasks_planned), msg, fault_evt=msg)

        emit(1.0, 0, 1, f"Starting local Dask Cluster ({effective_workers} workers)...")
        cluster = LocalCluster(
            n_workers=effective_workers,
            threads_per_worker=1,
            processes=True,
            dashboard_address=None,
            silence_logs=logging.ERROR,
        )
        client = Client(cluster)
        algo_out: Dict[str, Any] = {}

        try:
            emit(4.0, 0, 1, f"Dask Scheduler ready with {effective_workers} workers.")

            if config.algorithm == AlgorithmType.KMEANS:
                data: np.ndarray = dataset
                eff_chunk = choose_effective_chunk_size(
                    len(data), config.chunk_size, effective_workers, config.scheduling_strategy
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
                        emit(pct, total_completed, total_tasks_planned, f"Dask K-Means iter {it + 1}/{config.max_iterations}")

                    partials, c_ov, _, f_cnt = self._run_dask_tasks(
                        client, kmeans_chunk_task, tasks, effective_workers,
                        config.scheduling_strategy, fault_info,
                        config.simulate_worker_failure and it == 0,
                        config.failure_delay_tasks, on_done, on_fault, cancel_check, t_start,
                    )
                    total_create_overhead += c_ov
                    total_failed += f_cnt
                    if cancel_check and cancel_check() or not partials:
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
                    batches = [[s] for s in sources] if len(sources) >= effective_workers else [sources]
                    tasks = [
                        ScheduledTask(task_id=i, payload=(graph.adj, b, i), estimated_weight=float(len(b)))
                        for i, b in enumerate(batches)
                    ]
                    total_tasks_planned = len(tasks)

                    def on_done(d: int, tot: int, item: Dict[str, Any]) -> None:
                        nonlocal total_completed
                        total_completed += 1
                        record_worker(item)
                        emit(min(98.0, (d / max(1, tot)) * 95.0), total_completed, tot, f"Dask BFS task {d}/{tot}")

                    partials, c_ov, _, f_cnt = self._run_dask_tasks(
                        client, bfs_batch_task, tasks, effective_workers,
                        config.scheduling_strategy, fault_info,
                        config.simulate_worker_failure, config.failure_delay_tasks,
                        on_done, on_fault, cancel_check, t_start,
                    )
                    total_create_overhead += c_ov
                    total_failed += f_cnt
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
                    batches = [[p] for p in pairs] if len(pairs) >= effective_workers else [pairs]
                    tasks = [
                        ScheduledTask(task_id=i, payload=(graph.adj, b, weighted, i), estimated_weight=float(len(b)))
                        for i, b in enumerate(batches)
                    ]
                    total_tasks_planned = len(tasks)

                    def on_done(d: int, tot: int, item: Dict[str, Any]) -> None:
                        nonlocal total_completed
                        total_completed += 1
                        record_worker(item)
                        emit(min(98.0, (d / max(1, tot)) * 95.0), total_completed, tot, f"Dask Shortest Path {d}/{tot}")

                    partials, c_ov, _, f_cnt = self._run_dask_tasks(
                        client, shortest_path_batch_task, tasks, effective_workers,
                        config.scheduling_strategy, fault_info,
                        config.simulate_worker_failure, config.failure_delay_tasks,
                        on_done, on_fault, cancel_check, t_start,
                    )
                    total_create_overhead += c_ov
                    total_failed += f_cnt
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
                        n, config.chunk_size, effective_workers, config.scheduling_strategy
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
                            emit(pct, total_completed, total_tasks_planned, f"Dask PageRank iter {it + 1}/{config.max_iterations}")

                        partials, c_ov, _, f_cnt = self._run_dask_tasks(
                            client, pagerank_chunk_task, tasks, effective_workers,
                            config.scheduling_strategy, fault_info,
                            config.simulate_worker_failure and it == 0,
                            config.failure_delay_tasks, on_done, on_fault, cancel_check, t_start,
                        )
                        total_create_overhead += c_ov
                        total_failed += f_cnt
                        if cancel_check and cancel_check() or not partials:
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
                        n, config.chunk_size, effective_workers, config.scheduling_strategy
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
                        emit(min(98.0, (d / max(1, tot)) * 95.0), total_completed, tot, f"Dask Degree Centrality {d}/{tot}")

                    partials, c_ov, _, f_cnt = self._run_dask_tasks(
                        client, degree_centrality_chunk_task, tasks, effective_workers,
                        config.scheduling_strategy, fault_info,
                        config.simulate_worker_failure, config.failure_delay_tasks,
                        on_done, on_fault, cancel_check, t_start,
                    )
                    total_create_overhead += c_ov
                    total_failed += f_cnt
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
                    config.dataset_size, max(1_000, config.chunk_size), effective_workers, config.scheduling_strategy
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
                    emit(min(98.0, (d / max(1, tot)) * 95.0), total_completed, tot, f"Dask Monte Carlo {d}/{tot}")

                partials, c_ov, _, f_cnt = self._run_dask_tasks(
                    client, monte_carlo_chunk_task, tasks, effective_workers,
                    config.scheduling_strategy, fault_info,
                    config.simulate_worker_failure, config.failure_delay_tasks,
                    on_done, on_fault, cancel_check, t_start,
                )
                total_create_overhead += c_ov
                total_failed += f_cnt
                if partials:
                    algo_out = merge_monte_carlo_partials(
                        partials, config.initial_portfolio, config.confidence_level
                    )
                    algo_out["effective_chunk_size"] = eff_chunk

        finally:
            try:
                client.close(timeout=4)
            except Exception:
                pass
            try:
                cluster.close(timeout=5)
            except Exception:
                pass
            wall_time = time.perf_counter() - t_start
            monitor.stop()

        cpu_avg, cpu_peak, ram_avg, ram_peak = monitor.summary()
        stopped = bool(cancel_check and cancel_check())
        vis_payload = algo_out.pop("visualization_payload", {})

        for wm in worker_acc.values():
            wm.status = "Stopped" if stopped else "Finished"

        # If a worker was killed before finishing any task, reflect it clearly in WorkerMetrics
        if fault_info.failure_simulated and fault_info.failed_worker_name:
            worker_acc[-1] = WorkerMetric(
                worker_id=fault_info.failed_worker_name,
                pid=0,
                tasks_completed=0,
                tasks_failed=fault_info.affected_tasks,
                execution_time_sec=fault_info.failure_time_sec,
                items_processed=0,
                status="Failed / Crashed",
            )

        active_wms = [w for w in worker_acc.values() if w.status != "Failed / Crashed"]
        _, imbalance, avg_util = finalize_worker_metrics(active_wms, wall_time)
        if -1 in worker_acc:
            worker_acc[-1].utilization_pct = 0.0
            worker_acc[-1].idle_time_sec = max(0.0, wall_time - fault_info.failure_time_sec)

        total_worker_cpu_time = sum(w.execution_time_sec for w in active_wms)
        effective_parallel_compute = total_worker_cpu_time / max(1, len(active_wms))
        comm_overhead = max(0.0, wall_time - effective_parallel_compute - total_create_overhead)

        emit(100.0 if not stopped else 0.0, total_completed, max(1, total_tasks_planned), "Stopped" if stopped else "Completed", fault_evt=latest_fault_msg)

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
            worker_metrics=list(worker_acc.values()),
            fault_recovery=fault_info if fault_info.failure_simulated else None,
            algorithm_metrics=algo_out,
            visualization_payload=vis_payload,
            notes="Local Dask Distributed cluster on single machine (multi-process workers).",
        )
