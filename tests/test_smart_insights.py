"""Unit and GUI tests for Smart Experiment Insights."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from core.models import (
    AlgorithmType,
    ExecutionMode,
    ExperimentConfig,
    ExperimentResult,
    GraphSubAlgorithm,
)
from monitoring.experiment_insights import (
    analyze_experiment_group,
    group_comparable_experiments,
)


def _make_result(
    algo: AlgorithmType,
    mode: ExecutionMode,
    time_sec: float,
    size: int = 100_000,
    workers: int = 4,
    comm_ov: float = 0.05,
    create_ov: float = 0.02,
    imbalance: float = 5.0,
    status: str = "Completed",
    sub_algo: GraphSubAlgorithm = GraphSubAlgorithm.PAGERANK,
) -> ExperimentResult:
    cfg = ExperimentConfig(
        algorithm=algo,
        execution_mode=mode,
        dataset_size=size,
        num_workers=1 if mode == ExecutionMode.SEQUENTIAL else workers,
        chunk_size=10_000,
        graph_sub_algorithm=sub_algo,
    )
    return ExperimentResult(
        config=cfg,
        status=status,
        execution_time_sec=time_sec,
        communication_overhead_sec=comm_ov,
        task_creation_overhead_sec=create_ov,
        imbalance_pct=imbalance,
        ram_peak_mb=120.0 if mode == ExecutionMode.SEQUENTIAL else 210.0,
    )


def test_insights_calculations_and_best_mode():
    seq = _make_result(AlgorithmType.MONTE_CARLO, ExecutionMode.SEQUENTIAL, 4.0, workers=1, comm_ov=0.0, create_ov=0.0)
    mp = _make_result(AlgorithmType.MONTE_CARLO, ExecutionMode.MULTIPROCESSING, 1.25, workers=4)
    dask = _make_result(AlgorithmType.MONTE_CARLO, ExecutionMode.DASK, 1.0, workers=4)

    report = analyze_experiment_group([seq, mp, dask])

    assert report.has_sequential_baseline is True
    assert report.best_mode == ExecutionMode.DASK.value
    assert abs(report.best_time_sec - 1.0) < 1e-6
    assert abs(report.best_speedup - 4.0) < 1e-6
    assert abs(report.best_efficiency_pct - 100.0) < 1e-6
    assert abs(report.best_time_reduction_pct - 75.0) < 1e-6
    assert report.degradation_detected is False
    assert "Dask Distributed" in report.natural_language_summary


def test_insights_detects_degradation_and_overhead():
    seq = _make_result(AlgorithmType.KMEANS, ExecutionMode.SEQUENTIAL, 0.5, size=10_000, workers=1, comm_ov=0.0, create_ov=0.0)
    dask = _make_result(
        AlgorithmType.KMEANS,
        ExecutionMode.DASK,
        1.0,
        size=10_000,
        workers=4,
        comm_ov=0.35,
        create_ov=0.10,
        imbalance=32.0,
    )

    report = analyze_experiment_group([seq, dask])

    assert report.best_mode == ExecutionMode.SEQUENTIAL.value
    assert report.degradation_detected is True
    assert report.overhead_detected is True
    titles = [r.title for r in report.recommendations]
    assert any("Degradation" in t for t in titles)
    assert any("Imbalance" in t for t in titles)


def test_insights_handles_missing_baseline_and_invalid_runs():
    stopped = _make_result(AlgorithmType.GRAPH, ExecutionMode.SEQUENTIAL, 2.0, status="Stopped")
    zero_t = _make_result(AlgorithmType.GRAPH, ExecutionMode.DASK, 0.0, status="Completed")
    mp_only = _make_result(AlgorithmType.GRAPH, ExecutionMode.MULTIPROCESSING, 1.5, size=5_000, workers=4)

    groups = group_comparable_experiments([stopped, zero_t, mp_only])
    assert len(groups) == 1

    report = analyze_experiment_group(next(iter(groups.values())))
    assert report.has_sequential_baseline is False
    assert report.best_mode == ExecutionMode.MULTIPROCESSING.value
    assert report.best_speedup is None
    assert report.best_efficiency_pct is None
    assert report.best_time_reduction_pct is None
    assert len(report.warnings) >= 1

    empty_report = analyze_experiment_group([])
    assert empty_report.total_runs_analyzed == 0
    assert empty_report.best_mode is None


def test_smart_insights_gui_and_mainwindow_navigation():
    from PySide6.QtWidgets import QApplication
    from gui.main_window import MainWindow
    from storage.user_session import UserProfile

    app = QApplication.instance() or QApplication(sys.argv)
    win = MainWindow(user_profile=UserProfile(email="test@pdcs.edu", display_name="Tester", remember_me=False))

    seq = _make_result(AlgorithmType.KMEANS, ExecutionMode.SEQUENTIAL, 2.0, size=10_000, workers=1, comm_ov=0.0, create_ov=0.0)
    mp = _make_result(AlgorithmType.KMEANS, ExecutionMode.MULTIPROCESSING, 0.8, size=10_000, workers=4)

    win.screen_insights.set_experiments([seq, mp], focus_exp=mp)
    win.navigate_to(6, animated=False)
    assert win.stack.currentIndex() == 6
    assert win.screen_insights.k_best_mode.lbl_value.text() == ExecutionMode.MULTIPROCESSING.value
    assert "2.50x" in win.screen_insights.k_speedup.lbl_value.text()

    win.apply_theme("light")
    win.apply_theme("dark")
    win.close()
    app.processEvents()
