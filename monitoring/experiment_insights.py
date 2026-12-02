"""Rule-based Smart Experiment Insights engine for analyzing benchmark results."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from core.models import AlgorithmType, ExecutionMode, ExperimentResult
from monitoring.performance_metrics import compute_efficiency, compute_speedup


@dataclass
class ModePerformanceSummary:
    """Computed performance metrics for a single execution mode within a comparable group."""

    execution_mode: str
    experiment_id: str
    execution_time_sec: float
    num_workers: int
    chunk_size: int
    scheduling_strategy: str
    speedup: Optional[float] = None
    efficiency_pct: Optional[float] = None
    time_reduction_pct: Optional[float] = None
    overhead_sec: float = 0.0
    overhead_pct: float = 0.0
    imbalance_pct: float = 0.0
    ram_peak_mb: float = 0.0
    cpu_avg_pct: float = 0.0
    degraded: bool = False


@dataclass
class InsightRecommendation:
    """Actionable rule-based recommendation derived from benchmark measurements."""

    severity: str  # "success", "info", "warning", "critical"
    title: str
    detail: str


@dataclass
class ExperimentInsightsReport:
    """Complete Smart Experiment Insights report for a comparable group of experiments."""

    group_label: str
    algorithm: str
    sub_algorithm: str
    dataset_size: int
    total_runs_analyzed: int
    has_sequential_baseline: bool
    best_mode: Optional[str] = None
    best_time_sec: Optional[float] = None
    best_speedup: Optional[float] = None
    best_efficiency_pct: Optional[float] = None
    best_time_reduction_pct: Optional[float] = None
    sequential_time_sec: Optional[float] = None
    mode_summaries: List[ModePerformanceSummary] = field(default_factory=list)
    degradation_detected: bool = False
    overhead_detected: bool = False
    recommendations: List[InsightRecommendation] = field(default_factory=list)
    natural_language_summary: str = ""
    warnings: List[str] = field(default_factory=list)


def make_group_key(exp: ExperimentResult) -> Tuple[str, str, int]:
    """Return a canonical comparability key (algorithm, sub_algorithm, dataset_size)."""
    cfg = exp.config
    sub = cfg.graph_sub_algorithm.value if cfg.algorithm == AlgorithmType.GRAPH else ""
    return (cfg.algorithm.value, sub, int(cfg.dataset_size))


def format_group_label(key: Tuple[str, str, int], run_count: Optional[int] = None) -> str:
    """Format a human-readable label for a comparable experiment group."""
    algo, sub, size = key
    base = f"{algo} ({sub})" if sub else algo
    lbl = f"{base} — {size:,} items"
    if run_count is not None:
        lbl += f" ({run_count} run{'s' if run_count != 1 else ''})"
    return lbl


def group_comparable_experiments(
    experiments: List[ExperimentResult],
) -> Dict[Tuple[str, str, int], List[ExperimentResult]]:
    """
    Group valid, completed experiments by (algorithm, sub_algorithm, dataset_size).
    Invalid, stopped, failed, or zero-duration runs are excluded gracefully.
    """
    groups: Dict[Tuple[str, str, int], List[ExperimentResult]] = {}
    for exp in experiments:
        if exp is None or exp.config is None:
            continue
        if exp.status != "Completed":
            continue
        if exp.execution_time_sec is None or exp.execution_time_sec <= 0.0:
            continue
        key = make_group_key(exp)
        groups.setdefault(key, []).append(exp)
    return groups


def _compute_time_reduction_pct(sequential_time: Optional[float], parallel_time: float) -> Optional[float]:
    """Compute Execution Time Reduction (%) = ((T_seq - T_par) / T_seq) * 100."""
    if sequential_time is None or sequential_time <= 0.0 or parallel_time <= 0.0:
        return None
    return ((sequential_time - parallel_time) / sequential_time) * 100.0


def analyze_experiment_group(
    experiments: List[ExperimentResult],
    group_key: Optional[Tuple[str, str, int]] = None,
) -> ExperimentInsightsReport:
    """
    Analyze a list of comparable ExperimentResult objects and produce metrics,
    overhead/degradation detection, rule-based recommendations, and a summary.
    """
    valid = [
        e for e in experiments
        if e is not None
        and e.config is not None
        and e.status == "Completed"
        and e.execution_time_sec is not None
        and e.execution_time_sec > 0.0
    ]

    if not valid:
        return ExperimentInsightsReport(
            group_label="No Valid Experiments",
            algorithm="—",
            sub_algorithm="",
            dataset_size=0,
            total_runs_analyzed=0,
            has_sequential_baseline=False,
            natural_language_summary=(
                "No completed experiments with valid execution times are available for analysis. "
                "Run an experiment or a 3-mode comparison in Screen 3 to generate insights."
            ),
            warnings=["No valid completed runs found."],
        )

    key = group_key or make_group_key(valid[0])
    algo, sub_algo, dataset_size = key
    group_label = format_group_label(key, len(valid))

    # Pick latest valid run per execution mode (preserving order: Seq, MP, Dask)
    latest_by_mode: Dict[str, ExperimentResult] = {}
    for exp in valid:
        mode_name = exp.config.execution_mode.value
        if mode_name not in latest_by_mode:
            latest_by_mode[mode_name] = exp

    seq_exp = latest_by_mode.get(ExecutionMode.SEQUENTIAL.value)
    seq_time = float(seq_exp.execution_time_sec) if seq_exp is not None else None
    has_seq = seq_time is not None and seq_time > 0.0

    warnings: List[str] = []
    if not has_seq:
        warnings.append(
            "No Sequential baseline found for this algorithm and dataset size. "
            "Speedup, Efficiency, and Time Reduction (%) require a Sequential reference run."
        )

    ordered_modes = [
        ExecutionMode.SEQUENTIAL.value,
        ExecutionMode.MULTIPROCESSING.value,
        ExecutionMode.DASK.value,
    ]
    mode_summaries: List[ModePerformanceSummary] = []
    degradation_detected = False
    overhead_detected = False

    for mode_name in ordered_modes:
        exp = latest_by_mode.get(mode_name)
        if exp is None:
            continue

        t_exec = float(exp.execution_time_sec)
        workers = max(1, int(exp.config.num_workers)) if mode_name != ExecutionMode.SEQUENTIAL.value else 1
        comm_ov = max(0.0, float(exp.communication_overhead_sec or 0.0))
        create_ov = max(0.0, float(exp.task_creation_overhead_sec or 0.0))
        total_ov = comm_ov + create_ov
        ov_pct = min(100.0, (total_ov / t_exec) * 100.0) if t_exec > 0 else 0.0

        if mode_name == ExecutionMode.SEQUENTIAL.value:
            sp = 1.0 if has_seq else None
            eff = 100.0 if has_seq else None
            red = 0.0 if has_seq else None
            degraded = False
        else:
            sp = compute_speedup(seq_time, t_exec)
            eff = compute_efficiency(sp, workers)
            red = _compute_time_reduction_pct(seq_time, t_exec)
            degraded = sp is not None and sp < 1.0
            if degraded:
                degradation_detected = True
            if ov_pct >= 25.0 or degraded:
                overhead_detected = True

        mode_summaries.append(
            ModePerformanceSummary(
                execution_mode=mode_name,
                experiment_id=exp.experiment_id,
                execution_time_sec=t_exec,
                num_workers=workers,
                chunk_size=int(exp.config.chunk_size),
                scheduling_strategy=exp.config.scheduling_strategy.value,
                speedup=sp,
                efficiency_pct=eff,
                time_reduction_pct=red,
                overhead_sec=total_ov,
                overhead_pct=ov_pct,
                imbalance_pct=float(exp.imbalance_pct or 0.0),
                ram_peak_mb=float(exp.ram_peak_mb or 0.0),
                cpu_avg_pct=float(exp.cpu_avg_pct or 0.0),
                degraded=degraded,
            )
        )

    best_summary = min(mode_summaries, key=lambda m: m.execution_time_sec) if mode_summaries else None
    parallel_summaries = [
        m for m in mode_summaries if m.execution_mode != ExecutionMode.SEQUENTIAL.value
    ]

    best_speedup: Optional[float] = None
    best_eff: Optional[float] = None
    best_red: Optional[float] = None
    if parallel_summaries:
        sp_vals = [m.speedup for m in parallel_summaries if m.speedup is not None]
        eff_vals = [m.efficiency_pct for m in parallel_summaries if m.efficiency_pct is not None]
        red_vals = [m.time_reduction_pct for m in parallel_summaries if m.time_reduction_pct is not None]
        best_speedup = max(sp_vals) if sp_vals else None
        best_eff = max(eff_vals) if eff_vals else None
        best_red = max(red_vals) if red_vals else None
    elif best_summary is not None and has_seq:
        best_speedup = 1.0
        best_eff = 100.0
        best_red = 0.0

    recommendations = _build_recommendations(
        algo=algo,
        dataset_size=dataset_size,
        has_seq=has_seq,
        best_summary=best_summary,
        mode_summaries=mode_summaries,
        valid_experiments=list(latest_by_mode.values()),
    )

    summary_text = _build_natural_language_summary(
        algo=algo,
        sub_algo=sub_algo,
        dataset_size=dataset_size,
        has_seq=has_seq,
        seq_time=seq_time,
        best_summary=best_summary,
        mode_summaries=mode_summaries,
        degradation_detected=degradation_detected,
        overhead_detected=overhead_detected,
    )

    return ExperimentInsightsReport(
        group_label=group_label,
        algorithm=algo,
        sub_algorithm=sub_algo,
        dataset_size=dataset_size,
        total_runs_analyzed=len(valid),
        has_sequential_baseline=has_seq,
        best_mode=best_summary.execution_mode if best_summary else None,
        best_time_sec=best_summary.execution_time_sec if best_summary else None,
        best_speedup=best_speedup,
        best_efficiency_pct=best_eff,
        best_time_reduction_pct=best_red,
        sequential_time_sec=seq_time,
        mode_summaries=mode_summaries,
        degradation_detected=degradation_detected,
        overhead_detected=overhead_detected,
        recommendations=recommendations,
        natural_language_summary=summary_text,
        warnings=warnings,
    )


def _build_recommendations(
    algo: str,
    dataset_size: int,
    has_seq: bool,
    best_summary: Optional[ModePerformanceSummary],
    mode_summaries: List[ModePerformanceSummary],
    valid_experiments: List[ExperimentResult],
) -> List[InsightRecommendation]:
    recs: List[InsightRecommendation] = []
    parallel_modes = [m for m in mode_summaries if m.execution_mode != ExecutionMode.SEQUENTIAL.value]

    if not has_seq:
        recs.append(
            InsightRecommendation(
                severity="info",
                title="Missing Sequential Baseline",
                detail=(
                    "Run a Sequential experiment with the same algorithm and dataset size "
                    "(or use 'Compare All 3 Modes') to unlock Speedup, Efficiency, and Time Reduction metrics."
                ),
            )
        )

    for m in parallel_modes:
        if m.speedup is not None and m.speedup < 1.0:
            slowdown_pct = abs(m.time_reduction_pct or 0.0)
            recs.append(
                InsightRecommendation(
                    severity="critical",
                    title=f"Performance Degradation in {m.execution_mode}",
                    detail=(
                        f"{m.execution_mode} ran slower than Sequential ({m.speedup:.2f}x speedup, "
                        f"{slowdown_pct:.1f}% slower). Process spawning, serialization, and IPC overhead "
                        f"exceeded compute gains at {dataset_size:,} items. Increase dataset size or chunk size."
                    ),
                )
            )
        elif m.overhead_pct >= 25.0:
            recs.append(
                InsightRecommendation(
                    severity="warning",
                    title=f"High Parallelization Overhead in {m.execution_mode}",
                    detail=(
                        f"Task creation and communication overhead accounted for {m.overhead_pct:.1f}% "
                        f"({m.overhead_sec:.3f}s) of total wall time ({m.execution_time_sec:.3f}s). "
                        f"Try larger chunk sizes (currently {m.chunk_size:,}) to reduce scheduling overhead."
                    ),
                )
            )

        if m.efficiency_pct is not None and 0.0 < m.efficiency_pct < 50.0 and (m.speedup or 0.0) >= 1.0:
            recs.append(
                InsightRecommendation(
                    severity="warning",
                    title=f"Low Parallel Efficiency ({m.efficiency_pct:.1f}%) in {m.execution_mode}",
                    detail=(
                        f"Using {m.num_workers} workers yielded {m.speedup:.2f}x speedup. "
                        f"Consider reducing worker count or tuning chunk size to minimize Amdahl's Law "
                        f"synchronization barriers."
                    ),
                )
            )

        if m.imbalance_pct > 20.0:
            recs.append(
                InsightRecommendation(
                    severity="warning",
                    title=f"Workload Imbalance Detected ({m.imbalance_pct:.1f}%)",
                    detail=(
                        f"{m.execution_mode} experienced {m.imbalance_pct:.1f}% worker imbalance under "
                        f"{m.scheduling_strategy}. Switch to 'Load-Balanced (Work Stealing)' or smaller chunks."
                    ),
                )
            )

    if best_summary is not None and best_summary.execution_mode != ExecutionMode.SEQUENTIAL.value:
        if (best_summary.efficiency_pct or 0.0) >= 70.0 and (best_summary.speedup or 0.0) >= 1.5:
            recs.append(
                InsightRecommendation(
                    severity="success",
                    title=f"Strong Parallel Scaling with {best_summary.execution_mode}",
                    detail=(
                        f"{best_summary.execution_mode} achieved {best_summary.speedup:.2f}x speedup "
                        f"at {best_summary.efficiency_pct:.1f}% efficiency, cutting execution time by "
                        f"{best_summary.time_reduction_pct:.1f}%."
                    ),
                )
            )

    # Check memory spikes across modes
    if len(mode_summaries) >= 2:
        max_ram_mode = max(mode_summaries, key=lambda m: m.ram_peak_mb)
        min_ram_mode = min(mode_summaries, key=lambda m: m.ram_peak_mb)
        if min_ram_mode.ram_peak_mb > 0 and max_ram_mode.ram_peak_mb > min_ram_mode.ram_peak_mb * 2.0:
            recs.append(
                InsightRecommendation(
                    severity="info",
                    title="Elevated Parallel Memory Footprint",
                    detail=(
                        f"{max_ram_mode.execution_mode} peaked at {max_ram_mode.ram_peak_mb:.1f} MB vs "
                        f"{min_ram_mode.ram_peak_mb:.1f} MB for {min_ram_mode.execution_mode} due to "
                        f"multi-process worker memory duplication."
                    ),
                )
            )

    # Check fault recovery events
    for exp in valid_experiments:
        if exp.fault_recovery and exp.fault_recovery.failure_simulated:
            fr = exp.fault_recovery
            recs.append(
                InsightRecommendation(
                    severity="info",
                    title="Dask Fault Recovery Verified",
                    detail=(
                        f"Recovered {fr.recovered_tasks}/{fr.affected_tasks} tasks after "
                        f"{fr.failed_worker_name} crashed at {fr.failure_time_sec:.2f}s."
                    ),
                )
            )

    if not recs and best_summary is not None:
        recs.append(
            InsightRecommendation(
                severity="success",
                title="Balanced Execution Observed",
                detail=(
                    f"{best_summary.execution_mode} completed cleanly in {best_summary.execution_time_sec:.3f}s "
                    f"with {best_summary.imbalance_pct:.1f}% imbalance. Run additional execution modes to compare scaling."
                ),
            )
        )

    return recs


def _build_natural_language_summary(
    algo: str,
    sub_algo: str,
    dataset_size: int,
    has_seq: bool,
    seq_time: Optional[float],
    best_summary: Optional[ModePerformanceSummary],
    mode_summaries: List[ModePerformanceSummary],
    degradation_detected: bool,
    overhead_detected: bool,
) -> str:
    if best_summary is None:
        return "No valid benchmark runs available to summarize."

    algo_name = f"{algo} ({sub_algo})" if sub_algo else algo
    parts: List[str] = [
        f"Across {len(mode_summaries)} execution mode(s) evaluated for {algo_name} at {dataset_size:,} items, "
        f"{best_summary.execution_mode} was the fastest mode at {best_summary.execution_time_sec:.3f}s."
    ]

    if has_seq and seq_time is not None:
        if best_summary.execution_mode == ExecutionMode.SEQUENTIAL.value:
            parts.append(
                "Sequential execution outperformed parallel modes, indicating that parallelization overhead "
                "outweighed computational gains at this workload scale."
            )
        else:
            parts.append(
                f"Compared to the Sequential baseline ({seq_time:.3f}s), {best_summary.execution_mode} "
                f"achieved a {best_summary.speedup:.2f}x speedup, {best_summary.efficiency_pct:.1f}% parallel "
                f"efficiency across {best_summary.num_workers} workers, and reduced execution time by "
                f"{best_summary.time_reduction_pct:.1f}%."
            )
    else:
        parts.append(
            "A matching Sequential baseline is not yet recorded for this configuration, so relative Speedup "
            "and Time Reduction (%) are currently omitted."
        )

    if degradation_detected:
        parts.append(
            "Warning: At least one parallel mode experienced performance degradation (Speedup < 1.0x) due to "
            "worker startup, serialization, or synchronization overhead."
        )
    elif overhead_detected:
        parts.append(
            "Note: Measurable task scheduling or communication overhead was detected; tuning chunk size may "
            "further improve throughput."
        )

    return " ".join(parts)
