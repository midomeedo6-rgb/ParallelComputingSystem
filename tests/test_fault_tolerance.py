"""End-to-end Fault Tolerance test verifying Dask worker crash detection and task recovery."""
from __future__ import annotations

from core.controller import ExperimentController
from core.models import AlgorithmType, ExecutionMode, ExperimentConfig
from storage.database import DatabaseManager
from storage.experiment_repository import ExperimentRepository


def test_dask_worker_failure_and_recovery(tmp_path):
    repo = ExperimentRepository(DatabaseManager(str(tmp_path / "ft.db")))
    ctrl = ExperimentController(repo)

    cfg = ExperimentConfig(
        algorithm=AlgorithmType.MONTE_CARLO,
        execution_mode=ExecutionMode.DASK,
        dataset_size=300_000,
        num_workers=3,
        chunk_size=15_000,
        random_seed=42,
        simulate_worker_failure=True,
        failure_delay_tasks=2,
    )
    res = ctrl.run_experiment(cfg)
    assert res.status == "Completed"
    assert res.fault_recovery is not None
    assert res.fault_recovery.failure_simulated is True
    assert res.fault_recovery.failed_worker_name != ""
    assert res.fault_recovery.recovered_tasks > 0
    assert res.fault_recovery.computation_completed is True
    assert res.algorithm_metrics["total_simulations"] == 300_000
