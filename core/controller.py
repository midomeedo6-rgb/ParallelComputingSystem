"""Central ExperimentController connecting configuration, data, engines, metrics, and storage."""
from __future__ import annotations

import threading
from typing import Any, List, Optional

from core.models import (
    AlgorithmType,
    ExecutionMode,
    ExperimentConfig,
    ExperimentResult,
    ProgressSnapshot,
)
from data.dataset_generator import generate_graph_dataset, generate_kmeans_dataset
from data.dataset_loader import load_graph_dataset, load_kmeans_dataset
from engines.base_engine import CancelCheck, ProgressCallback
from engines.dask_engine import DaskEngine
from engines.multiprocessing_engine import MultiprocessingEngine
from engines.sequential_engine import SequentialEngine
from monitoring.performance_metrics import compute_efficiency, compute_speedup
from storage.experiment_repository import ExperimentRepository


class ExperimentController:
    """Validates configurations, prepares datasets, runs engines, computes speedup/efficiency, and persists results."""

    def __init__(self, repository: Optional[ExperimentRepository] = None) -> None:
        self.repository = repository or ExperimentRepository()
        self._cancel_event = threading.Event()
        self._active_dask_engine: Optional[DaskEngine] = None

    def request_stop(self) -> None:
        self._cancel_event.set()

    def reset_stop(self) -> None:
        self._cancel_event.clear()

    def is_stopped(self) -> bool:
        return self._cancel_event.is_set()

    def trigger_dask_worker_failure(self) -> bool:
        """If a Dask experiment is running, trigger an immediate worker crash simulation."""
        if self._active_dask_engine is not None:
            self._active_dask_engine.trigger_worker_failure()
            return True
        return False

    def prepare_dataset(self, config: ExperimentConfig) -> Any:
        """Load dataset from path if provided, or generate synthetic dataset cleanly."""
        if config.algorithm == AlgorithmType.KMEANS:
            if config.dataset_path:
                data = load_kmeans_dataset(config.dataset_path, min_rows=max(2, config.num_clusters))
                config.dataset_size = int(data.shape[0])
                config.num_features = int(data.shape[1])
                return data
            return generate_kmeans_dataset(
                n_samples=config.dataset_size,
                n_features=config.num_features,
                n_clusters=config.num_clusters,
                seed=config.random_seed,
            )

        if config.algorithm == AlgorithmType.GRAPH:
            if config.dataset_path:
                graph = load_graph_dataset(config.dataset_path, directed=config.graph_directed)
                config.dataset_size = graph.num_nodes
                config.graph_weighted = graph.weighted
                return graph
            return generate_graph_dataset(
                num_nodes=config.dataset_size,
                density_label=config.graph_density,
                directed=config.graph_directed,
                weighted=config.graph_weighted,
                seed=config.random_seed,
            )

        # Monte Carlo generates scenarios on-the-fly from seed streams
        return None

    def _create_engine(self, mode: ExecutionMode):
        if mode == ExecutionMode.SEQUENTIAL:
            self._active_dask_engine = None
            return SequentialEngine()
        if mode == ExecutionMode.MULTIPROCESSING:
            self._active_dask_engine = None
            return MultiprocessingEngine()
        engine = DaskEngine()
        self._active_dask_engine = engine
        return engine

    def run_experiment(
        self,
        config: ExperimentConfig,
        progress_cb: Optional[ProgressCallback] = None,
        dataset_override: Any = None,
        save_to_db: bool = True,
        sequential_baseline_sec: Optional[float] = None,
    ) -> ExperimentResult:
        """Execute an experiment (honoring repetitions) and persist the aggregated result."""
        self.reset_stop()
        dataset = dataset_override if dataset_override is not None else self.prepare_dataset(config)
        reps = max(1, config.repetitions)
        rep_results: List[ExperimentResult] = []

        for rep in range(reps):
            if self.is_stopped():
                break
            engine = self._create_engine(config.execution_mode)

            def rep_progress(snap: ProgressSnapshot, r_idx: int = rep) -> None:
                if not progress_cb:
                    return
                if reps > 1:
                    base = (r_idx / reps) * 100.0
                    snap.progress_pct = min(99.5, base + (snap.progress_pct / reps))
                    snap.status_message = f"[Rep {r_idx + 1}/{reps}] {snap.status_message}"
                progress_cb(snap)

            res = engine.run(
                config=config,
                dataset=dataset,
                progress_cb=rep_progress,
                cancel_check=self.is_stopped,
            )
            rep_results.append(res)

        self._active_dask_engine = None
        if not rep_results:
            return ExperimentResult(config=config, status="Stopped")

        final = rep_results[-1]
        rep_times = [r.execution_time_sec for r in rep_results]
        final.repetition_times = rep_times
        final.execution_time_sec = sum(rep_times) / len(rep_times)
        final.cpu_avg_pct = sum(r.cpu_avg_pct for r in rep_results) / len(rep_results)
        final.cpu_peak_pct = max(r.cpu_peak_pct for r in rep_results)
        final.ram_avg_mb = sum(r.ram_avg_mb for r in rep_results) / len(rep_results)
        final.ram_peak_mb = max(r.ram_peak_mb for r in rep_results)

        if config.algorithm == AlgorithmType.GRAPH and dataset is not None:
            final.algorithm_metrics["num_nodes"] = dataset.num_nodes
            final.algorithm_metrics["num_edges"] = dataset.num_edges
            final.algorithm_metrics["graph_density_label"] = dataset.density_label
            final.algorithm_metrics["graph_density_ratio"] = round(dataset.density_ratio, 6)

        # Compute Speedup & Efficiency against Sequential baseline
        if config.execution_mode == ExecutionMode.SEQUENTIAL:
            final.speedup = 1.0
            final.efficiency_pct = 100.0
        else:
            seq_time = sequential_baseline_sec
            if seq_time is None:
                seq_time = self.repository.find_matching_sequential_time(config)
            if seq_time is not None and final.execution_time_sec > 0:
                final.speedup = compute_speedup(seq_time, final.execution_time_sec)
                eff_workers = max(1, config.num_workers)
                final.efficiency_pct = compute_efficiency(final.speedup, eff_workers)

        if save_to_db:
            self.repository.save(final)

        return final

    def run_three_mode_comparison(
        self,
        base_config: ExperimentConfig,
        progress_cb: Optional[ProgressCallback] = None,
    ) -> List[ExperimentResult]:
        """Run Sequential, Multiprocessing, and Dask Distributed on identical data and parameters."""
        self.reset_stop()
        dataset = self.prepare_dataset(base_config)
        results: List[ExperimentResult] = []
        seq_time: Optional[float] = None
        modes = [ExecutionMode.SEQUENTIAL, ExecutionMode.MULTIPROCESSING, ExecutionMode.DASK]
        group_tag = f"CMP-{base_config.algorithm.name}-{base_config.dataset_size}"

        for m_idx, mode in enumerate(modes):
            if self.is_stopped():
                break
            cfg = ExperimentConfig.from_dict(base_config.to_dict())
            cfg.execution_mode = mode
            cfg.benchmark_group = group_tag
            if mode != ExecutionMode.DASK:
                cfg.simulate_worker_failure = False

            def mode_cb(snap: ProgressSnapshot, idx: int = m_idx, m: ExecutionMode = mode) -> None:
                if not progress_cb:
                    return
                overall = (idx / len(modes)) * 100.0 + (snap.progress_pct / len(modes))
                snap.progress_pct = min(99.5, overall)
                snap.status_message = f"[{m.value}] {snap.status_message}"
                progress_cb(snap)

            res = self.run_experiment(
                config=cfg,
                progress_cb=mode_cb,
                dataset_override=dataset,
                save_to_db=True,
                sequential_baseline_sec=seq_time,
            )
            if mode == ExecutionMode.SEQUENTIAL and res.status == "Completed":
                seq_time = res.execution_time_sec
            results.append(res)

        return results
