"""Correctness and 3-mode equivalence tests for Graph algorithms vs NetworkX."""
from __future__ import annotations

import math
import networkx as nx

from core.controller import ExperimentController
from core.models import AlgorithmType, ExecutionMode, ExperimentConfig, GraphSubAlgorithm
from data.dataset_generator import generate_graph_dataset
from storage.database import DatabaseManager
from storage.experiment_repository import ExperimentRepository


def _to_nx(graph_data):
    G = nx.DiGraph() if graph_data.directed else nx.Graph()
    G.add_nodes_from(range(graph_data.num_nodes))
    for idx in range(len(graph_data.edges)):
        u = int(graph_data.edges[idx, 0])
        v = int(graph_data.edges[idx, 1])
        w = float(graph_data.weights[idx])
        G.add_edge(u, v, weight=w)
    return G


def test_graph_algorithms_match_networkx(tmp_path):
    graph = generate_graph_dataset(num_nodes=80, density_label="Medium", directed=True, weighted=True, seed=99)
    G = _to_nx(graph)
    repo = ExperimentRepository(DatabaseManager(str(tmp_path / "g.db")))
    ctrl = ExperimentController(repo)

    # 1. BFS reachability
    cfg_bfs = ExperimentConfig(
        algorithm=AlgorithmType.GRAPH,
        graph_sub_algorithm=GraphSubAlgorithm.BFS,
        execution_mode=ExecutionMode.SEQUENTIAL,
        dataset_size=80,
        source_node=0,
        num_source_nodes=4,
    )
    res_bfs = ctrl.run_experiment(cfg_bfs, dataset_override=graph)
    nx_reach = len(nx.descendants(G, 0)) + 1
    assert res_bfs.algorithm_metrics["reachable_nodes"] == nx_reach

    # 2. Shortest Path (Weighted Dijkstra)
    cfg_sp = ExperimentConfig(
        algorithm=AlgorithmType.GRAPH,
        graph_sub_algorithm=GraphSubAlgorithm.SHORTEST_PATH_DIJKSTRA,
        execution_mode=ExecutionMode.SEQUENTIAL,
        dataset_size=80,
        source_node=0,
        target_node=15,
        graph_weighted=True,
        num_source_nodes=4,
    )
    res_sp = ctrl.run_experiment(cfg_sp, dataset_override=graph)
    nx_dist = nx.shortest_path_length(G, source=0, target=15, weight="weight")
    assert math.isclose(res_sp.algorithm_metrics["shortest_distance"], nx_dist, rel_tol=1e-6)

    # 3. PageRank
    cfg_pr = ExperimentConfig(
        algorithm=AlgorithmType.GRAPH,
        graph_sub_algorithm=GraphSubAlgorithm.PAGERANK,
        execution_mode=ExecutionMode.SEQUENTIAL,
        dataset_size=80,
        damping_factor=0.85,
        max_iterations=80,
        tolerance=1e-7,
    )
    res_pr = ctrl.run_experiment(cfg_pr, dataset_override=graph)
    assert math.isclose(res_pr.algorithm_metrics["pagerank_sum"], 1.0, abs_tol=1e-4)
    nx_pr = nx.pagerank(G, alpha=0.85, tol=1e-8)
    top_manual_node = res_pr.algorithm_metrics["top_nodes"][0][0]
    top_manual_val = res_pr.algorithm_metrics["top_nodes"][0][1]
    assert math.isclose(top_manual_val, nx_pr[top_manual_node], abs_tol=1e-3)

    # 4. Degree Centrality
    cfg_dc = ExperimentConfig(
        algorithm=AlgorithmType.GRAPH,
        graph_sub_algorithm=GraphSubAlgorithm.DEGREE_CENTRALITY,
        execution_mode=ExecutionMode.SEQUENTIAL,
        dataset_size=80,
    )
    res_dc = ctrl.run_experiment(cfg_dc, dataset_override=graph)
    nx_in = nx.in_degree_centrality(G)
    nx_out = nx.out_degree_centrality(G)
    assert math.isclose(res_dc.algorithm_metrics["max_in_centrality"], max(nx_in.values()), rel_tol=1e-5)
    assert math.isclose(res_dc.algorithm_metrics["max_out_centrality"], max(nx_out.values()), rel_tol=1e-5)


def test_graph_three_modes_equivalence(tmp_path):
    graph = generate_graph_dataset(num_nodes=120, density_label="Sparse", directed=True, weighted=False, seed=7)
    repo = ExperimentRepository(DatabaseManager(str(tmp_path / "g3.db")))
    ctrl = ExperimentController(repo)

    for sub in [
        GraphSubAlgorithm.BFS,
        GraphSubAlgorithm.SHORTEST_PATH_UNWEIGHTED,
        GraphSubAlgorithm.PAGERANK,
        GraphSubAlgorithm.DEGREE_CENTRALITY,
    ]:
        outputs = []
        for mode in [ExecutionMode.SEQUENTIAL, ExecutionMode.MULTIPROCESSING, ExecutionMode.DASK]:
            cfg = ExperimentConfig(
                algorithm=AlgorithmType.GRAPH,
                graph_sub_algorithm=sub,
                execution_mode=mode,
                dataset_size=120,
                num_workers=2,
                chunk_size=40,
                source_node=0,
                target_node=12,
                num_source_nodes=4,
                max_iterations=20,
            )
            res = ctrl.run_experiment(cfg, dataset_override=graph)
            assert res.status == "Completed"
            outputs.append(res.algorithm_metrics)

        if sub == GraphSubAlgorithm.BFS:
            assert outputs[0]["reachable_nodes"] == outputs[1]["reachable_nodes"] == outputs[2]["reachable_nodes"]
        elif sub == GraphSubAlgorithm.SHORTEST_PATH_UNWEIGHTED:
            assert outputs[0]["shortest_distance"] == outputs[1]["shortest_distance"] == outputs[2]["shortest_distance"]
        elif sub == GraphSubAlgorithm.PAGERANK:
            assert math.isclose(outputs[0]["max_pagerank"], outputs[1]["max_pagerank"], rel_tol=1e-4)
            assert math.isclose(outputs[0]["max_pagerank"], outputs[2]["max_pagerank"], rel_tol=1e-4)
        else:
            assert math.isclose(outputs[0]["mean_out_centrality"], outputs[1]["mean_out_centrality"], rel_tol=1e-6)
            assert math.isclose(outputs[0]["mean_out_centrality"], outputs[2]["mean_out_centrality"], rel_tol=1e-6)
