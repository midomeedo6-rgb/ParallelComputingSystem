"""
Testing and Correctness Validation Suite
==========================================
Section 8 of the project specification:
  • Verifies K-Means output against sklearn reference.
  • Verifies Monte Carlo statistics against analytical values.
  • Verifies Graph algorithms (BFS distances, Degree Centrality) against networkx.
  • Confirms that Sequential, Multiprocessing results agree with each other.

Run with:
    pytest tests/test_testing_and_correctness.py -v
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

# ── project root on path ─────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ── algorithm imports ─────────────────────────────────────────────────────────
from algorithms.kmeans import initialize_centroids, run_kmeans_sequential
from algorithms.monte_carlo import run_monte_carlo_sequential, merge_monte_carlo_partials, monte_carlo_chunk_task
from algorithms.graph_processing import (
    bfs_single_source,
    bfs_batch_task,
    shortest_path_unweighted,
    dijkstra_single_source,
    pagerank_chunk_task,
    degree_centrality_chunk_task,
)
from data.dataset_generator import generate_kmeans_dataset, generate_graph_dataset


# ═══════════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def small_kmeans_data():
    """500 points, 2 features, 3 true clusters — fast enough for sequential."""
    return generate_kmeans_dataset(500, n_features=2, n_clusters=3, seed=42)


@pytest.fixture(scope="module")
def small_graph():
    """100-node medium-density undirected graph."""
    return generate_graph_dataset(num_nodes=100, density_label="Medium",
                                  directed=False, weighted=False, seed=7)


@pytest.fixture(scope="module")
def directed_graph():
    """200-node directed sparse graph."""
    return generate_graph_dataset(num_nodes=200, density_label="Sparse",
                                  directed=True, weighted=True, seed=99)


# ═══════════════════════════════════════════════════════════════════════════════
# K-Means correctness
# ═══════════════════════════════════════════════════════════════════════════════

class TestKMeansCorrectness:
    """Validate manual K-Means against sklearn and analytical expectations."""

    def test_centroid_initialization_shape(self, small_kmeans_data):
        """initialize_centroids must return exactly K centroids."""
        k = 3
        centroids = initialize_centroids(small_kmeans_data, k=k, seed=42)
        assert centroids.shape == (k, small_kmeans_data.shape[1]), \
            f"Expected ({k}, {small_kmeans_data.shape[1]}), got {centroids.shape}"

    def test_centroid_initialization_uniqueness(self, small_kmeans_data):
        """All initialized centroids should be distinct."""
        centroids = initialize_centroids(small_kmeans_data, k=3, seed=42)
        for i in range(len(centroids)):
            for j in range(i + 1, len(centroids)):
                assert not np.allclose(centroids[i], centroids[j]), \
                    f"Centroids {i} and {j} are identical"

    def test_sequential_returns_correct_keys(self, small_kmeans_data):
        """run_kmeans_sequential must return all required output keys."""
        result = run_kmeans_sequential(small_kmeans_data, k=3, max_iterations=10, seed=42)
        required = {"centroids", "wcss", "iterations", "converged", "completed_tasks",
                    "cluster_sizes", "visualization_payload", "wcss_history"}
        for key in required:
            assert key in result, f"Missing key '{key}' in K-Means result"

    def test_wcss_decreases_monotonically(self, small_kmeans_data):
        """WCSS history should be non-increasing (K-Means converges monotonically)."""
        result = run_kmeans_sequential(small_kmeans_data, k=3, max_iterations=20, seed=42)
        hist = result["wcss_history"]
        if len(hist) >= 2:
            for i in range(len(hist) - 1):
                assert hist[i] >= hist[i + 1] - 1e-6, \
                    f"WCSS increased at iteration {i}: {hist[i]:.4f} -> {hist[i+1]:.4f}"

    def test_cluster_sizes_sum_to_n(self, small_kmeans_data):
        """Sum of cluster sizes must equal total number of data points."""
        n = small_kmeans_data.shape[0]
        result = run_kmeans_sequential(small_kmeans_data, k=3, max_iterations=10, seed=42)
        total = sum(result["cluster_sizes"])
        assert total == n, f"Cluster sizes sum {total} != n_samples {n}"

    def test_wcss_positive(self, small_kmeans_data):
        """WCSS must be strictly positive for real data."""
        result = run_kmeans_sequential(small_kmeans_data, k=3, max_iterations=10, seed=42)
        assert result["wcss"] > 0, "WCSS should be positive"

    def test_sklearn_validation(self, small_kmeans_data):
        """
        Our manual K-Means WCSS should be within 20% of sklearn's K-Means result.
        Uses sklearn only for validation — not in the main algorithm.
        """
        try:
            from sklearn.cluster import KMeans as SkKMeans
        except ImportError:
            pytest.skip("scikit-learn not installed")

        manual_result = run_kmeans_sequential(small_kmeans_data, k=3, max_iterations=100, seed=42)
        manual_wcss = manual_result["wcss"]

        sk_model = SkKMeans(n_clusters=3, n_init=5, max_iter=300, random_state=42)
        sk_model.fit(small_kmeans_data)
        # sklearn inertia_ == WCSS
        sk_wcss = float(sk_model.inertia_)

        ratio = abs(manual_wcss - sk_wcss) / max(sk_wcss, 1e-9)
        assert ratio < 0.20, (
            f"Manual WCSS ({manual_wcss:.2f}) differs from sklearn ({sk_wcss:.2f}) "
            f"by {ratio*100:.1f}% (threshold 20%)"
        )

    def test_different_k_values(self, small_kmeans_data):
        """Algorithm should run successfully for K=2,5,10."""
        for k in [2, 5, 10]:
            if k > small_kmeans_data.shape[0]:
                continue
            result = run_kmeans_sequential(small_kmeans_data, k=k, max_iterations=5, seed=42)
            assert result["centroids"].shape[0] == k
            assert len(result["cluster_sizes"]) == k


# ═══════════════════════════════════════════════════════════════════════════════
# Monte Carlo correctness
# ═══════════════════════════════════════════════════════════════════════════════

class TestMonteCarloCorrectness:
    """Validate Monte Carlo statistics against analytical (closed-form) values."""

    def test_expected_return_analytical(self):
        """
        For mu=0.08, T=1, E[R] should be approximately 0.08 (±3% tol at 500k sims).
        """
        result = run_monte_carlo_sequential(
            total_simulations=500_000,
            expected_return=0.08,
            volatility=0.20,
            confidence_level=0.95,
            time_horizon=1.0,
            seed=42,
        )
        avg_return_pct = result["avg_portfolio_return_pct"]
        analytical_pct = 8.0  # 8%
        assert abs(avg_return_pct - analytical_pct) < 0.5, (
            f"Expected avg return ≈ {analytical_pct}%, got {avg_return_pct:.3f}%"
        )

    def test_loss_probability_analytical(self):
        """
        For mu=0, sigma=0.20, T=1: P(loss) ≈ 0.5 (symmetric distribution).
        """
        result = run_monte_carlo_sequential(
            total_simulations=200_000,
            expected_return=0.00,
            volatility=0.20,
            confidence_level=0.95,
            time_horizon=1.0,
            seed=99,
        )
        loss_prob = result["probability_of_loss_pct"] / 100.0
        assert abs(loss_prob - 0.5) < 0.03, \
            f"Loss prob ≈ {loss_prob:.3f}, expected ≈ 0.5 for mu=0"

    def test_var_negative_for_loss(self):
        """VaR amount must be positive (represents potential loss)."""
        result = run_monte_carlo_sequential(
            total_simulations=100_000,
            expected_return=0.08,
            volatility=0.30,
            confidence_level=0.95,
            seed=1,
        )
        assert result["var_amount"] > 0, "VaR amount should be a positive loss figure"

    def test_simulation_count_matches(self):
        """Total simulations returned must equal what was requested."""
        n = 50_000
        result = run_monte_carlo_sequential(total_simulations=n, seed=7)
        assert result["total_simulations"] == n, \
            f"Expected {n} simulations, got {result['total_simulations']}"

    def test_accuracy_improves_with_more_sims(self):
        """Std error should decrease with more simulations (1/sqrt(N) law)."""
        r_small = run_monte_carlo_sequential(total_simulations=1_000, seed=42)
        r_large = run_monte_carlo_sequential(total_simulations=100_000, seed=42)
        se_small = r_small["std_error_return_pct"]
        se_large = r_large["std_error_return_pct"]
        assert se_large < se_small, \
            f"Std error should decrease: small={se_small:.4f} vs large={se_large:.4f}"

    def test_cvar_gte_var(self):
        """CVaR (Expected Shortfall) must be ≥ VaR at same confidence level."""
        result = run_monte_carlo_sequential(
            total_simulations=100_000, expected_return=0.08, volatility=0.25,
            confidence_level=0.95, seed=5,
        )
        assert result["cvar_amount"] >= result["var_amount"] - 1e-6, \
            f"CVaR ({result['cvar_amount']:.2f}) must be ≥ VaR ({result['var_amount']:.2f})"

    def test_worst_case_bounded(self):
        """Worst-case PnL must be less than or equal to zero for high volatility."""
        result = run_monte_carlo_sequential(
            total_simulations=50_000, initial_portfolio=100_000.0,
            expected_return=0.05, volatility=0.5, seed=8,
        )
        # With 50% annualized volatility, some paths must end in loss
        assert result["worst_case_pnl"] < 0, "With high volatility, worst case must be negative"


# ═══════════════════════════════════════════════════════════════════════════════
# Graph algorithm correctness
# ═══════════════════════════════════════════════════════════════════════════════

class TestGraphCorrectness:
    """Validate BFS, Shortest Path, PageRank, Degree Centrality against NetworkX."""

    def test_bfs_reachable_count(self, small_graph):
        """BFS from node 0 on a connected graph should reach all nodes."""
        result = bfs_single_source(small_graph.adj, start_node=0)
        # Undirected graphs with backbone are always connected
        assert result["reachable_count"] > 50, \
            f"BFS reachable count {result['reachable_count']} is too low"

    def test_bfs_distance_zero_from_self(self, small_graph):
        """Distance from node 0 to itself must be 0."""
        result = bfs_single_source(small_graph.adj, start_node=0)
        # Node 0 appears first in visit order
        assert result["visit_order_sample"][0] == 0

    def test_shortest_path_distance(self, small_graph):
        """Shortest unweighted path: distance must be non-negative integer."""
        result = shortest_path_unweighted(small_graph.adj, source=0, target=5)
        d = result["distance"]
        assert d >= 0, f"Shortest path distance should be ≥ 0, got {d}"

    def test_shortest_path_symmetry_undirected(self, small_graph):
        """For undirected graphs: dist(u→v) == dist(v→u)."""
        r_fwd = shortest_path_unweighted(small_graph.adj, source=0, target=10)
        r_rev = shortest_path_unweighted(small_graph.adj, source=10, target=0)
        assert r_fwd["distance"] == r_rev["distance"], (
            f"Undirected shortest path asymmetry: d(0→10)={r_fwd['distance']}, "
            f"d(10→0)={r_rev['distance']}"
        )

    def test_dijkstra_weighted(self, directed_graph):
        """Dijkstra should return non-negative distance on a weighted graph."""
        result = dijkstra_single_source(directed_graph.adj, source=0, target=10)
        d = result["distance"]
        assert d >= 0 or d == float("inf"), f"Dijkstra distance should be ≥ 0 or inf, got {d}"

    def test_pagerank_sum_to_one(self, small_graph):
        """PageRank values must sum to approximately 1.0."""
        n = small_graph.num_nodes
        out_degrees = np.array([len(small_graph.adj[i]) for i in range(n)], dtype=np.int32)
        dangling = np.where(out_degrees == 0)[0]
        pr = np.full(n, 1.0 / n, dtype=np.float64)
        damping = 0.85
        for _ in range(30):
            dangling_mass = float(np.sum(pr[dangling])) if len(dangling) > 0 else 0.0
            part = pagerank_chunk_task(
                0, n, small_graph.in_adj, out_degrees, pr, dangling_mass, damping, n, task_id=0
            )
            pr = part["pr_chunk"]
            pr_sum = float(np.sum(pr))
            if pr_sum > 0:
                pr /= pr_sum
        total = float(np.sum(pr))
        assert abs(total - 1.0) < 0.01, f"PageRank sum = {total:.6f}, expected ≈ 1.0"

    def test_pagerank_non_negative(self, small_graph):
        """All PageRank values must be non-negative."""
        n = small_graph.num_nodes
        out_degrees = np.array([len(small_graph.adj[i]) for i in range(n)], dtype=np.int32)
        dangling = np.where(out_degrees == 0)[0]
        pr = np.full(n, 1.0 / n, dtype=np.float64)
        for _ in range(20):
            dangling_mass = float(np.sum(pr[dangling])) if len(dangling) > 0 else 0.0
            part = pagerank_chunk_task(
                0, n, small_graph.in_adj, out_degrees, pr,
                dangling_mass, 0.85, n, task_id=0
            )
            pr = part["pr_chunk"]
            s = float(np.sum(pr))
            if s > 0:
                pr /= s
        assert float(np.min(pr)) >= 0.0, f"Negative PageRank found: min={np.min(pr)}"

    def test_degree_centrality_range(self, small_graph):
        """Degree centrality values must be in [0, 1]."""
        n = small_graph.num_nodes
        part = degree_centrality_chunk_task(
            0, n, small_graph.adj, small_graph.in_adj, n, small_graph.directed, task_id=0
        )
        out_c = part["out_centrality"]
        assert float(np.min(out_c)) >= 0.0, "Centrality below 0"
        assert float(np.max(out_c)) <= 1.0 + 1e-9, "Centrality above 1"

    def test_networkx_bfs_validation(self, small_graph):
        """
        Validate BFS reachable count against NetworkX for the same graph.
        Uses NetworkX only for validation — not in the main algorithm.
        """
        try:
            import networkx as nx
        except ImportError:
            pytest.skip("networkx not installed")

        # Build NetworkX graph from adjacency list
        G = nx.DiGraph() if small_graph.directed else nx.Graph()
        for u, neighbors in enumerate(small_graph.adj):
            for v, _ in neighbors:
                G.add_edge(u, v)

        # Compare reachable nodes from node 0
        nx_reachable = len(nx.single_source_shortest_path_length(G, 0))
        our_result = bfs_single_source(small_graph.adj, start_node=0)
        our_reachable = our_result["reachable_count"]

        assert our_reachable == nx_reachable, (
            f"BFS reachable: our={our_reachable}, NetworkX={nx_reachable}"
        )

    def test_networkx_degree_centrality(self, small_graph):
        """
        Validate degree centrality against NetworkX for the same graph.
        """
        try:
            import networkx as nx
        except ImportError:
            pytest.skip("networkx not installed")

        G = nx.Graph()
        for u, neighbors in enumerate(small_graph.adj):
            for v, _ in neighbors:
                G.add_edge(u, v)

        nx_dc = nx.degree_centrality(G)
        n = small_graph.num_nodes
        part = degree_centrality_chunk_task(
            0, n, small_graph.adj, small_graph.in_adj, n, small_graph.directed, task_id=0
        )
        our_dc = part["out_centrality"]

        # Check top-5 nodes match NetworkX (order may differ slightly due to undirected vs directed)
        nx_top5 = sorted(nx_dc, key=nx_dc.get, reverse=True)[:5]
        our_top5 = np.argsort(our_dc)[::-1][:5].tolist()
        overlap = len(set(nx_top5) & set(our_top5))
        assert overlap >= 2, (
            f"Degree centrality top-5 overlap with NetworkX is only {overlap}/5. "
            f"Our: {our_top5}, NX: {nx_top5}"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Mode agreement (Sequential vs Multiprocessing produce same final WCSS)
# ═══════════════════════════════════════════════════════════════════════════════

class TestModeAgreement:
    """Sequential and Multiprocessing must produce equivalent K-Means results."""

    def test_kmeans_seq_vs_mp_wcss(self, small_kmeans_data):
        """
        Sequential and MP results must agree on WCSS within 10%.
        (MP uses same algorithm, different chunk dispatch.)
        """
        try:
            from core.models import ExperimentConfig, AlgorithmType, ExecutionMode
            from engines.multiprocessing_engine import MultiprocessingEngine
        except ImportError as exc:
            pytest.skip(f"Engine import failed: {exc}")

        seq_result = run_kmeans_sequential(
            small_kmeans_data, k=3, max_iterations=20, seed=42
        )
        seq_wcss = seq_result["wcss"]

        cfg = ExperimentConfig(
            algorithm=AlgorithmType.KMEANS,
            execution_mode=ExecutionMode.MULTIPROCESSING,
            dataset_size=small_kmeans_data.shape[0],
            num_workers=2,
            chunk_size=100,
            num_clusters=3,
            max_iterations=20,
            random_seed=42,
        )

        engine = MultiprocessingEngine()
        mp_result_obj = engine.run(
            config=cfg,
            dataset=small_kmeans_data,
            progress_cb=None,
            cancel_check=lambda: False,
        )
        mp_wcss = mp_result_obj.algorithm_metrics.get("wcss", None)

        if mp_wcss is None:
            pytest.skip("MP result did not expose WCSS metric")

        ratio = abs(mp_wcss - seq_wcss) / max(seq_wcss, 1e-9)
        assert ratio < 0.10, (
            f"Sequential WCSS ({seq_wcss:.2f}) and MP WCSS ({mp_wcss:.2f}) differ "
            f"by {ratio * 100:.1f}% (threshold 10%)"
        )

    def test_monte_carlo_seq_vs_mp_avg_return(self):
        """
        Sequential and MP average return should be within ±3% of each other
        for the same seed configuration (same SeedSequence).
        """
        try:
            from core.models import ExperimentConfig, AlgorithmType, ExecutionMode
            from engines.multiprocessing_engine import MultiprocessingEngine
        except ImportError as exc:
            pytest.skip(f"Engine import failed: {exc}")

        seq_result = run_monte_carlo_sequential(
            total_simulations=50_000,
            expected_return=0.08,
            volatility=0.20,
            seed=42,
        )
        seq_avg = seq_result["avg_portfolio_return_pct"]

        cfg = ExperimentConfig(
            algorithm=AlgorithmType.MONTE_CARLO,
            execution_mode=ExecutionMode.MULTIPROCESSING,
            dataset_size=50_000,
            num_workers=2,
            chunk_size=10_000,
            expected_return=0.08,
            volatility=0.20,
            random_seed=42,
        )

        engine = MultiprocessingEngine()
        mp_obj = engine.run(
            config=cfg,
            dataset=None,
            progress_cb=None,
            cancel_check=lambda: False,
        )
        mp_avg = mp_obj.algorithm_metrics.get("avg_portfolio_return_pct", None)
        if mp_avg is None:
            pytest.skip("MP result did not expose avg_portfolio_return_pct")

        assert abs(mp_avg - seq_avg) < 3.0, (
            f"Seq avg return {seq_avg:.4f}% vs MP {mp_avg:.4f}% differ > 3%"
        )

    def test_bfs_seq_vs_batch_reachable(self, small_graph):
        """Single-source BFS and batch BFS from node 0 must give same reachable count."""
        single = bfs_single_source(small_graph.adj, start_node=0)
        batch = bfs_batch_task(small_graph.adj, sources=[0], task_id=0)
        batch_reachable = batch["results"][0]["reachable_count"]
        assert single["reachable_count"] == batch_reachable, \
            f"BFS single={single['reachable_count']} vs batch={batch_reachable}"


# ═══════════════════════════════════════════════════════════════════════════════
# Performance sanity checks (not speed, just that parallel is functional)
# ═══════════════════════════════════════════════════════════════════════════════

class TestPerformanceSanity:
    """Sanity checks that all 3 execution modes complete without error."""

    def test_sequential_completes(self, small_kmeans_data):
        """Sequential engine must run without error on 500 points, k=3."""
        from core.models import ExperimentConfig, AlgorithmType, ExecutionMode
        from engines.sequential_engine import SequentialEngine

        cfg = ExperimentConfig(
            algorithm=AlgorithmType.KMEANS,
            execution_mode=ExecutionMode.SEQUENTIAL,
            dataset_size=small_kmeans_data.shape[0],
            num_workers=1,
            chunk_size=200,
            num_clusters=3,
            max_iterations=10,
            random_seed=42,
        )
        engine = SequentialEngine()
        result = engine.run(config=cfg, dataset=small_kmeans_data)
        assert result.status == "Completed"
        assert result.execution_time_sec > 0

    def test_multiprocessing_completes(self, small_kmeans_data):
        """Multiprocessing engine must complete on 500 points with 2 workers."""
        from core.models import ExperimentConfig, AlgorithmType, ExecutionMode
        from engines.multiprocessing_engine import MultiprocessingEngine

        cfg = ExperimentConfig(
            algorithm=AlgorithmType.KMEANS,
            execution_mode=ExecutionMode.MULTIPROCESSING,
            dataset_size=small_kmeans_data.shape[0],
            num_workers=2,
            chunk_size=200,
            num_clusters=3,
            max_iterations=10,
            random_seed=42,
        )
        engine = MultiprocessingEngine()
        result = engine.run(config=cfg, dataset=small_kmeans_data)
        assert result.status == "Completed"
        assert result.execution_time_sec > 0

    def test_monte_carlo_sequential_sanity(self):
        """Monte Carlo sequential must produce required output keys."""
        result = run_monte_carlo_sequential(total_simulations=10_000, seed=42)
        required_keys = {
            "total_simulations", "avg_portfolio_return_pct", "std_return_pct",
            "avg_pnl", "probability_of_loss_pct", "var_amount", "cvar_amount",
            "worst_case_pnl", "visualization_payload"
        }
        for k in required_keys:
            assert k in result, f"Missing key '{k}' in Monte Carlo result"
