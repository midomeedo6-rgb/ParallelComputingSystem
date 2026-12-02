"""Synthetic dataset generators for K-Means Clustering and Graph Processing."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class GraphData:
    """Compact representation of a generated or loaded graph."""
    num_nodes: int
    directed: bool
    weighted: bool
    edges: np.ndarray          # shape (E, 2) int32
    weights: np.ndarray        # shape (E,) float64
    adj: List[List[Tuple[int, float]]]
    in_adj: List[List[Tuple[int, float]]]
    density_label: str = "Custom"

    @property
    def num_edges(self) -> int:
        return int(len(self.edges))

    @property
    def density_ratio(self) -> float:
        if self.num_nodes <= 1:
            return 0.0
        max_edges = self.num_nodes * (self.num_nodes - 1)
        if not self.directed:
            max_edges //= 2
        return float(self.num_edges / max_edges) if max_edges > 0 else 0.0


def generate_kmeans_dataset(
    n_samples: int,
    n_features: int = 4,
    n_clusters: int = 5,
    seed: int = 42,
    cluster_std: float = 1.25,
) -> np.ndarray:
    """Generate synthetic isotropic Gaussian blobs manually using NumPy."""
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    if n_features <= 0:
        raise ValueError("n_features must be positive.")
    if n_clusters <= 0:
        raise ValueError("n_clusters must be positive.")

    rng = np.random.default_rng(seed)
    centers = rng.uniform(-18.0, 18.0, size=(n_clusters, n_features))
    cluster_indices = rng.integers(0, n_clusters, size=n_samples)
    noise = rng.normal(0.0, cluster_std, size=(n_samples, n_features))
    data = centers[cluster_indices] + noise
    return np.ascontiguousarray(data, dtype=np.float64)


def density_to_probability(num_nodes: int, density_label: str) -> float:
    """Map Sparse / Medium / Dense labels to reasonable edge probabilities."""
    label = density_label.strip().lower()
    if num_nodes <= 1:
        return 0.0
    if label == "sparse":
        # Average degree ~ 4..8
        return min(0.15, max(4.0 / num_nodes, 0.002))
    if label == "medium":
        # Average degree ~ 15..35 or ~3% on smaller graphs
        return min(0.35, max(20.0 / num_nodes, 0.015))
    if label == "dense":
        # High connectivity while staying tractable in RAM for 5k-10k nodes
        if num_nodes <= 500:
            return 0.45
        if num_nodes <= 2000:
            return 0.15
        return min(0.08, max(80.0 / num_nodes, 0.03))
    return min(0.25, max(12.0 / num_nodes, 0.01))


def generate_graph_dataset(
    num_nodes: int,
    density_label: str = "Medium",
    directed: bool = True,
    weighted: bool = False,
    seed: int = 42,
    edge_probability: Optional[float] = None,
) -> GraphData:
    """Generate a synthetic random graph with a guaranteed spanning backbone + random edges."""
    if num_nodes < 2:
        raise ValueError("num_nodes must be at least 2.")

    rng = np.random.default_rng(seed)
    p = edge_probability if edge_probability is not None else density_to_probability(num_nodes, density_label)
    p = float(np.clip(p, 0.0005, 0.95))

    # Build a connected backbone chain so BFS/Shortest Path from node 0 are meaningful
    backbone_u = np.arange(0, num_nodes - 1, dtype=np.int32)
    backbone_v = np.arange(1, num_nodes, dtype=np.int32)

    # Sample target edge count using binomial approximation for speed on large graphs
    max_possible = num_nodes * (num_nodes - 1) if directed else (num_nodes * (num_nodes - 1)) // 2
    target_random_edges = int(rng.binomial(max_possible, p))
    # Cap at 400,000 edges so GUI & desktop memory remain fast and responsive
    target_random_edges = min(target_random_edges, 400_000)

    if target_random_edges > 0:
        u_rand = rng.integers(0, num_nodes, size=target_random_edges, dtype=np.int32)
        v_rand = rng.integers(0, num_nodes, size=target_random_edges, dtype=np.int32)
        mask = u_rand != v_rand
        u_rand = u_rand[mask]
        v_rand = v_rand[mask]
        if not directed:
            swap = u_rand > v_rand
            u_fixed = np.where(swap, v_rand, u_rand)
            v_fixed = np.where(swap, u_rand, v_rand)
            u_rand, v_rand = u_fixed, v_fixed
        all_u = np.concatenate([backbone_u, u_rand])
        all_v = np.concatenate([backbone_v, v_rand])
    else:
        all_u = backbone_u
        all_v = backbone_v

    # Deduplicate edges via encoded 64-bit key
    keys = all_u.astype(np.int64) * np.int64(num_nodes) + all_v.astype(np.int64)
    _, unique_idx = np.unique(keys, return_index=True)
    unique_idx.sort()
    edges = np.column_stack((all_u[unique_idx], all_v[unique_idx])).astype(np.int32)

    if weighted:
        weights = np.round(rng.uniform(1.0, 20.0, size=len(edges)), 3)
    else:
        weights = np.ones(len(edges), dtype=np.float64)

    adj: List[List[Tuple[int, float]]] = [[] for _ in range(num_nodes)]
    in_adj: List[List[Tuple[int, float]]] = [[] for _ in range(num_nodes)]

    for idx in range(len(edges)):
        u = int(edges[idx, 0])
        v = int(edges[idx, 1])
        w = float(weights[idx])
        adj[u].append((v, w))
        in_adj[v].append((u, w))
        if not directed:
            adj[v].append((u, w))
            in_adj[u].append((v, w))

    return GraphData(
        num_nodes=num_nodes,
        directed=directed,
        weighted=weighted,
        edges=edges,
        weights=weights,
        adj=adj,
        in_adj=in_adj,
        density_label=density_label,
    )
