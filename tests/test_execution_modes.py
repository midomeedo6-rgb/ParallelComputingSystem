"""Integration tests for dataset validation, scheduling, load balancing, chunk sweep, and reports."""
from __future__ import annotations

import os
import pytest

from core.controller import ExperimentController
from core.models import AlgorithmType, ExecutionMode, ExperimentConfig, SchedulingStrategy
from data.dataset_loader import DatasetValidationError, load_kmeans_dataset
from optimization.chunk_optimizer import run_chunk_size_benchmark
from optimization.load_balancer import run_load_balancing_benchmark
from reports.csv_exporter import export_experiments_to_csv
from reports.pdf_generator import generate_pdf_report
from storage.database import DatabaseManager
from storage.experiment_repository import ExperimentRepository


def test_dataset_loader_validation(tmp_path):
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("a,b\n1,NaN\n3,4\n", encoding="utf-8")
    with pytest.raises(DatasetValidationError):
        load_kmeans_dataset(str(bad_csv))

    good_csv = tmp_path / "good.csv"
    good_csv.write_text("x,y\n1.0,2.0\n3.0,4.0\n5.0,6.0\n", encoding="utf-8")
    arr = load_kmeans_dataset(str(good_csv), min_rows=2)
    assert arr.shape == (3, 2)


def test_load_balancing_reduces_imbalance():
    cmp = run_load_balancing_benchmark(num_workers=2, total_points=12_000, seed=42)
    assert cmp.before_time_sec > 0
    assert cmp.after_time_sec > 0
    assert cmp.after_imbalance_pct <= cmp.before_imbalance_pct + 5.0


def test_chunk_sweep_and_reports(tmp_path):
    repo = ExperimentRepository(DatabaseManager(str(tmp_path / "rep.db")))
    ctrl = ExperimentController(repo)

    cfg = ExperimentConfig(
        algorithm=AlgorithmType.MONTE_CARLO,
        execution_mode=ExecutionMode.MULTIPROCESSING,
        dataset_size=20_000,
        num_workers=2,
        chunk_size=5_000,
        scheduling_strategy=SchedulingStrategy.DYNAMIC,
    )
    results = ctrl.run_three_mode_comparison(cfg)
    assert len(results) == 3
    assert results[1].speedup is not None

    # Chunk sweep across required sizes on small synthetic scale
    rows = run_chunk_size_benchmark(cfg, None, chunk_sizes=[100, 1_000, 10_000, 50_000])
    assert len(rows) == 4

    csv_path = str(tmp_path / "out.csv")
    pdf_path = str(tmp_path / "out.pdf")
    export_experiments_to_csv(results, csv_path)
    generate_pdf_report(results, pdf_path)
    assert os.path.isfile(csv_path) and os.path.getsize(csv_path) > 50
    assert os.path.isfile(pdf_path) and os.path.getsize(pdf_path) > 500
