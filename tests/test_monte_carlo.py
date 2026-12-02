"""Statistical accuracy and 3-mode equivalence tests for Monte Carlo Simulation."""
from __future__ import annotations

import math

from core.controller import ExperimentController
from core.models import AlgorithmType, ExecutionMode, ExperimentConfig
from storage.database import DatabaseManager
from storage.experiment_repository import ExperimentRepository


def test_monte_carlo_accuracy_and_three_modes(tmp_path):
    repo = ExperimentRepository(DatabaseManager(str(tmp_path / "mc.db")))
    ctrl = ExperimentController(repo)

    # Analytical Normal VaR_95%: -(mu - 1.64485 * sigma) * V0
    v0 = 100_000.0
    mu = 0.08
    sigma = 0.20
    analytical_var = -(mu - 1.6448536 * sigma) * v0

    results = {}
    for mode in [ExecutionMode.SEQUENTIAL, ExecutionMode.MULTIPROCESSING, ExecutionMode.DASK]:
        cfg = ExperimentConfig(
            algorithm=AlgorithmType.MONTE_CARLO,
            execution_mode=mode,
            dataset_size=200_000,
            num_workers=2,
            chunk_size=50_000,
            random_seed=42,
            initial_portfolio=v0,
            expected_return=mu,
            volatility=sigma,
            confidence_level=0.95,
        )
        res = ctrl.run_experiment(cfg)
        assert res.status == "Completed"
        results[mode] = res.algorithm_metrics

    # All 3 modes use the exact same SeedSequence(42) -> identical moments!
    assert math.isclose(
        results[ExecutionMode.SEQUENTIAL]["avg_portfolio_return_pct"],
        results[ExecutionMode.MULTIPROCESSING]["avg_portfolio_return_pct"],
        rel_tol=1e-9,
    )
    assert math.isclose(
        results[ExecutionMode.SEQUENTIAL]["avg_portfolio_return_pct"],
        results[ExecutionMode.DASK]["avg_portfolio_return_pct"],
        rel_tol=1e-9,
    )
    assert math.isclose(results[ExecutionMode.SEQUENTIAL]["avg_portfolio_return_pct"], mu * 100.0, abs_tol=0.3)
    assert math.isclose(results[ExecutionMode.SEQUENTIAL]["var_amount"], analytical_var, rel_tol=0.04)
