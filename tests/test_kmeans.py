"""Correctness and 3-mode equivalence tests for Manual K-Means vs scikit-learn."""
from __future__ import annotations

import math
from sklearn.cluster import KMeans as SklearnKMeans

from core.controller import ExperimentController
from core.models import AlgorithmType, ExecutionMode, ExperimentConfig
from data.dataset_generator import generate_kmeans_dataset
from storage.database import DatabaseManager
from storage.experiment_repository import ExperimentRepository


def test_manual_kmeans_matches_sklearn(tmp_path):
    data = generate_kmeans_dataset(n_samples=3_000, n_features=3, n_clusters=4, seed=123)
    repo = ExperimentRepository(DatabaseManager(str(tmp_path / "test.db")))
    ctrl = ExperimentController(repo)

    cfg = ExperimentConfig(
        algorithm=AlgorithmType.KMEANS,
        execution_mode=ExecutionMode.SEQUENTIAL,
        dataset_size=3_000,
        num_clusters=4,
        num_features=3,
        max_iterations=30,
        tolerance=1e-5,
        chunk_size=1_000,
        random_seed=123,
    )
    res = ctrl.run_experiment(cfg, dataset_override=data)
    assert res.status == "Completed"
    manual_wcss = res.algorithm_metrics["wcss"]

    sk = SklearnKMeans(n_clusters=4, n_init=5, max_iter=50, random_state=123)
    sk.fit(data)
    sk_wcss = float(sk.inertia_)

    # Manual WCSS should be within 5% of sklearn's k-means++ inertia on well-separated blobs
    rel_diff = abs(manual_wcss - sk_wcss) / max(1.0, sk_wcss)
    assert rel_diff < 0.05


def test_kmeans_three_modes_equivalence(tmp_path):
    data = generate_kmeans_dataset(n_samples=2_000, n_features=3, n_clusters=3, seed=42)
    repo = ExperimentRepository(DatabaseManager(str(tmp_path / "test.db")))
    ctrl = ExperimentController(repo)

    wcss_by_mode = {}
    for mode in [ExecutionMode.SEQUENTIAL, ExecutionMode.MULTIPROCESSING, ExecutionMode.DASK]:
        cfg = ExperimentConfig(
            algorithm=AlgorithmType.KMEANS,
            execution_mode=mode,
            dataset_size=2_000,
            num_workers=2,
            num_clusters=3,
            num_features=3,
            max_iterations=15,
            chunk_size=500,
            random_seed=42,
        )
        res = ctrl.run_experiment(cfg, dataset_override=data)
        assert res.status == "Completed"
        wcss_by_mode[mode] = res.algorithm_metrics["wcss"]

    assert math.isclose(wcss_by_mode[ExecutionMode.SEQUENTIAL], wcss_by_mode[ExecutionMode.MULTIPROCESSING], rel_tol=1e-6)
    assert math.isclose(wcss_by_mode[ExecutionMode.SEQUENTIAL], wcss_by_mode[ExecutionMode.DASK], rel_tol=1e-6)
