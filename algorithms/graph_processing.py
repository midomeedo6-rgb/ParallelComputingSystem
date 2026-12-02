"""Manual Large-Scale Graph Processing algorithms (BFS, Shortest Path, PageRank, Degree Centrality)."""
from __future__ import annotations

from collections import deque
import heapq
import math
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

from data.dataset_generator import GraphData


def bfs_single_source(adj: List[List[Tuple[int, float]]], start_node: int, max_order_record: int = 200) -> Dict[str, Any]:
    """Standard queue-based Breadth-First Search from a single source node."""
    n = len(adj)
    if start_node < 0 or start_node >= n:
        start_node = 0

    visited = [False] * n
    distances = [-1] * n
    visited[start_node] = True
    distances[start_node] = 0
    queue: deque[int] = deque([start_node])
    visit_order: List[int] = []
    reachable = 0

    while queue:
        u = queue.popleft()
        reachable += 1
        if len(visit_order) < max_order_record:
            visit_order.append(u)
        dist_next = distances[u] + 1
        for v, _ in adj[u]:
            if not visited[v]:
                visited[v] = True
                distances[v] = dist_next
                queue.append(v)

    max_dist = max((d for d in distances if d >= 0), default=0)
    return {
        "source": start_node,
        "reachable_count": reachable,
        "max_distance": max_dist,
        "visit_order_sample": visit_order,
    }


def bfs_batch_task(
    adj: List[List[Tuple[int, float]]],
    sources: List[int],
    task_id: int = 0,
    simulate_skew_ms: float = 0.0,
) -> Dict[str, Any]:
    """Worker task: run independent BFS traversals for a batch of source nodes."""
    t0 = time.perf_counter()
    if simulate_skew_ms > 0:
        time.sleep(simulate_skew_ms / 1000.0)
    results = [bfs_single_source(adj, s) for s in sources]
    elapsed = time.perf_counter() - t0
    return {
        "task_id": task_id,
        "results": results,
        "num_items": len(sources),
        "worker_pid": os.getpid(),
        "exec_time": elapsed,
    }


def bfs_frontier_chunk_task(
    adj: List[List[Tuple[int, float]]],
    frontier_chunk: List[int],
    visited_snapshot: List[bool],
    task_id: int = 0,
) -> Dict[str, Any]:
    """Worker task for level-synchronous parallel BFS: expand a subset of frontier nodes."""
    t0 = time.perf_counter()
    next_nodes: List[int] = []
    seen_local = set()
    for u in frontier_chunk:
        for v, _ in adj[u]:
            if not visited_snapshot[v] and v not in seen_local:
                seen_local.add(v)
                next_nodes.append(v)
    elapsed = time.perf_counter() - t0
    return {
        "task_id": task_id,
        "next_nodes": next_nodes,
        "num_items": len(frontier_chunk),
        "worker_pid": os.getpid(),
        "exec_time": elapsed,
    }


def shortest_path_unweighted(
    adj: List[List[Tuple[int, float]]],
    source: int,
    target: Optional[int] = None,
) -> Dict[str, Any]:
    """Unweighted shortest path using BFS with parent reconstruction."""
    n = len(adj)
    source = max(0, min(source, n - 1))
    dist = [-1] * n
    parent = [-1] * n
    dist[source] = 0
    q: deque[int] = deque([source])

    while q:
        u = q.popleft()
        if target is not None and u == target:
            break
        d_next = dist[u] + 1
        for v, _ in adj[u]:
            if dist[v] == -1:
                dist[v] = d_next
                parent[v] = u
                q.append(v)

    path: List[int] = []
    target_dist = -1
    if target is not None and 0 <= target < n and dist[target] != -1:
        target_dist = dist[target]
        curr = target
        while curr != -1:
            path.append(curr)
            curr = parent[curr]
        path.reverse()

    reachable_dists = [d for d in dist if d >= 0]
    avg_dist = float(sum(reachable_dists) / len(reachable_dists)) if reachable_dists else 0.0
    return {
        "source": source,
        "target": target,
        "distance": target_dist,
        "path": path,
        "reachable_count": len(reachable_dists),
        "avg_distance": avg_dist,
    }


def dijkstra_single_source(
    adj: List[List[Tuple[int, float]]],
    source: int,
    target: Optional[int] = None,
) -> Dict[str, Any]:
    """Weighted shortest path using manual binary-heap Dijkstra's algorithm."""
    n = len(adj)
    source = max(0, min(source, n - 1))
    inf = float("inf")
    dist = [inf] * n
    parent = [-1] * n
    dist[source] = 0.0
    heap: List[Tuple[float, int]] = [(0.0, source)]

    while heap:
        d_u, u = heapq.heappop(heap)
        if d_u > dist[u]:
            continue
        if target is not None and u == target:
            break
        for v, w in adj[u]:
            nd = d_u + w
            if nd < dist[v]:
                dist[v] = nd
                parent[v] = u
                heapq.heappush(heap, (nd, v))

    path: List[int] = []
    target_dist = -1.0
    if target is not None and 0 <= target < n and math.isfinite(dist[target]):
        target_dist = float(dist[target])
        curr = target
        while curr != -1:
            path.append(curr)
            curr = parent[curr]
        path.reverse()

    reachable_dists = [d for d in dist if math.isfinite(d)]
    avg_dist = float(sum(reachable_dists) / len(reachable_dists)) if reachable_dists else 0.0
    return {
        "source": source,
        "target": target,
        "distance": target_dist,
        "path": path,
        "reachable_count": len(reachable_dists),
        "avg_distance": avg_dist,
    }


def shortest_path_batch_task(
    adj: List[List[Tuple[int, float]]],
    pairs: List[Tuple[int, int]],
    weighted: bool,
    task_id: int = 0,
    simulate_skew_ms: float = 0.0,
) -> Dict[str, Any]:
    """Worker task: compute shortest paths for a batch of (source, target) pairs."""
    t0 = time.perf_counter()
    if simulate_skew_ms > 0:
        time.sleep(simulate_skew_ms / 1000.0)
    results = []
    for src, tgt in pairs:
        if weighted:
            results.append(dijkstra_single_source(adj, src, tgt))
        else:
            results.append(shortest_path_unweighted(adj, src, tgt))
    elapsed = time.perf_counter() - t0
    return {
        "task_id": task_id,
        "results": results,
        "num_items": len(pairs),
        "worker_pid": os.getpid(),
        "exec_time": elapsed,
    }


def pagerank_chunk_task(
    node_start: int,
    node_end: int,
    in_adj_slice: List[List[Tuple[int, float]]],
    out_degrees: np.ndarray,
    pr_prev: np.ndarray,
    dangling_mass: float,
    damping: float,
    num_nodes: int,
    task_id: int = 0,
    simulate_skew_ms: float = 0.0,
) -> Dict[str, Any]:
    """
    Worker task: compute one PageRank iteration for nodes [node_start, node_end):
    PR(v) = (1 - d) / N + d * (sum_{u in In(v)} PR(u) / L(u) + dangling_mass / N)
    """
    t0 = time.perf_counter()
    if simulate_skew_ms > 0:
        time.sleep(simulate_skew_ms / 1000.0)

    count = node_end - node_start
    pr_chunk = np.empty(count, dtype=np.float64)
    base = (1.0 - damping) / num_nodes + damping * (dangling_mass / num_nodes)

    for idx, neighbors in enumerate(in_adj_slice):
        rank_sum = 0.0
        for u, _ in neighbors:
            deg = out_degrees[u]
            if deg > 0:
                rank_sum += pr_prev[u] / deg
        pr_chunk[idx] = base + damping * rank_sum

    local_diff = float(np.sum(np.abs(pr_chunk - pr_prev[node_start:node_end])))
    elapsed = time.perf_counter() - t0
    return {
        "task_id": task_id,
        "node_start": node_start,
        "node_end": node_end,
        "pr_chunk": pr_chunk,
        "local_diff": local_diff,
        "num_items": count,
        "worker_pid": os.getpid(),
        "exec_time": elapsed,
    }


def degree_centrality_chunk_task(
    node_start: int,
    node_end: int,
    adj_slice: List[List[Tuple[int, float]]],
    in_adj_slice: List[List[Tuple[int, float]]],
    num_nodes: int,
    directed: bool,
    task_id: int = 0,
    simulate_skew_ms: float = 0.0,
) -> Dict[str, Any]:
    """
    Worker task: compute Degree Centrality for nodes [node_start, node_end).
    C_in(v) = InDegree(v) / (N - 1), C_out(v) = OutDegree(v) / (N - 1)
    """
    t0 = time.perf_counter()
    if simulate_skew_ms > 0:
        time.sleep(simulate_skew_ms / 1000.0)

    denom = float(max(1, num_nodes - 1))
    count = node_end - node_start
    out_cent = np.empty(count, dtype=np.float64)
    in_cent = np.empty(count, dtype=np.float64)

    for idx in range(count):
        out_deg = len(adj_slice[idx])
        in_deg = len(in_adj_slice[idx]) if directed else out_deg
        out_cent[idx] = out_deg / denom
        in_cent[idx] = in_deg / denom

    elapsed = time.perf_counter() - t0
    return {
        "task_id": task_id,
        "node_start": node_start,
        "node_end": node_end,
        "out_centrality": out_cent,
        "in_centrality": in_cent,
        "num_items": count,
        "worker_pid": os.getpid(),
        "exec_time": elapsed,
    }


def build_graph_vis_payload(
    graph: GraphData,
    scores: Optional[np.ndarray] = None,
    highlight_path: Optional[List[int]] = None,
    metric_label: str = "Score",
    max_nodes: int = 70,
) -> Dict[str, Any]:
    """Create a compact subgraph sample for GUI graph visualization."""
    n_vis = min(graph.num_nodes, max_nodes)
    sample_edges = []
    for u in range(n_vis):
        for v, _ in graph.adj[u]:
            if v < n_vis and (graph.directed or u < v):
                sample_edges.append([u, v])
                if len(sample_edges) >= 260:
                    break
        if len(sample_edges) >= 260:
            break

    node_scores = (
        [float(scores[i]) for i in range(n_vis)]
        if scores is not None and len(scores) >= n_vis
        else [float(len(graph.adj[i])) for i in range(n_vis)]
    )
    return {
        "type": "graph",
        "num_nodes_vis": n_vis,
        "total_nodes": graph.num_nodes,
        "total_edges": graph.num_edges,
        "edges": sample_edges,
        "node_scores": node_scores,
        "highlight_path": highlight_path or [],
        "metric_label": metric_label,
    }


def run_graph_sequential(
    graph: GraphData,
    sub_algorithm: str,
    source_node: int = 0,
    target_node: int = 10,
    num_sources: int = 8,
    damping: float = 0.85,
    max_iterations: int = 40,
    tolerance: float = 1e-6,
    chunk_size: int = 1000,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Execute any of the 4 graph algorithms sequentially in a single process."""
    n = graph.num_nodes
    sub = sub_algorithm.lower()

    if "bfs" in sub and "shortest" not in sub:
        sources = [(source_node + i * max(1, n // max(1, num_sources))) % n for i in range(max(1, num_sources))]
        res = bfs_batch_task(graph.adj, sources, task_id=0)
        if progress_cb:
            progress_cb(1, 1)
        primary = res["results"][0]
        avg_reach = float(np.mean([r["reachable_count"] for r in res["results"]]))
        return {
            "sub_algorithm": sub_algorithm,
            "sources_tested": len(sources),
            "primary_source": primary["source"],
            "reachable_nodes": primary["reachable_count"],
            "avg_reachable_nodes": avg_reach,
            "max_bfs_depth": primary["max_distance"],
            "visit_order_sample": primary["visit_order_sample"][:15],
            "completed_tasks": 1,
            "visualization_payload": build_graph_vis_payload(graph, highlight_path=primary["visit_order_sample"][:12], metric_label="Out-Degree"),
        }

    if "shortest" in sub:
        weighted = "dijkstra" in sub or graph.weighted
        pairs = [
            ((source_node + i) % n, (target_node + i * 7) % n)
            for i in range(max(1, num_sources))
        ]
        # Ensure primary pair is exact (source_node, target_node)
        pairs[0] = (source_node % n, target_node % n)
        res = shortest_path_batch_task(graph.adj, pairs, weighted=weighted, task_id=0)
        if progress_cb:
            progress_cb(1, 1)
        primary = res["results"][0]
        valid_dists = [r["distance"] for r in res["results"] if r["distance"] >= 0]
        return {
            "sub_algorithm": sub_algorithm,
            "weighted": weighted,
            "pairs_tested": len(pairs),
            "primary_source": primary["source"],
            "primary_target": primary["target"],
            "shortest_distance": primary["distance"],
            "shortest_path": primary["path"][:20],
            "path_hops": max(0, len(primary["path"]) - 1),
            "avg_pair_distance": float(np.mean(valid_dists)) if valid_dists else -1.0,
            "completed_tasks": 1,
            "visualization_payload": build_graph_vis_payload(graph, highlight_path=primary["path"], metric_label="Out-Degree"),
        }

    if "pagerank" in sub:
        out_degrees = np.array([len(graph.adj[i]) for i in range(n)], dtype=np.int32)
        dangling_nodes = np.where(out_degrees == 0)[0]
        pr = np.full(n, 1.0 / n, dtype=np.float64)
        iterations_run = 0
        converged = False
        completed_tasks = 0

        for it in range(max_iterations):
            if cancel_check and cancel_check():
                break
            dangling_mass = float(np.sum(pr[dangling_nodes])) if len(dangling_nodes) > 0 else 0.0
            part = pagerank_chunk_task(
                0, n, graph.in_adj, out_degrees, pr, dangling_mass, damping, n, task_id=completed_tasks
            )
            completed_tasks += 1
            pr = part["pr_chunk"]
            # Normalize to guard against floating-point drift
            pr_sum = float(np.sum(pr))
            if pr_sum > 0:
                pr /= pr_sum
            iterations_run = it + 1
            if progress_cb:
                progress_cb(iterations_run, max_iterations)
            if part["local_diff"] <= tolerance:
                converged = True
                break

        top_idx = np.argsort(pr)[::-1][:10]
        return {
            "sub_algorithm": sub_algorithm,
            "iterations": iterations_run,
            "converged": converged,
            "pagerank_sum": float(np.sum(pr)),
            "max_pagerank": float(np.max(pr)),
            "min_pagerank": float(np.min(pr)),
            "top_nodes": [(int(i), round(float(pr[i]), 6)) for i in top_idx],
            "completed_tasks": completed_tasks,
            "visualization_payload": build_graph_vis_payload(graph, scores=pr, metric_label="PageRank"),
        }

    # Degree Centrality
    part = degree_centrality_chunk_task(
        0, n, graph.adj, graph.in_adj, n, graph.directed, task_id=0
    )
    if progress_cb:
        progress_cb(1, 1)
    in_c = part["in_centrality"]
    out_c = part["out_centrality"]
    combined = (in_c + out_c) / 2.0 if graph.directed else out_c
    top_idx = np.argsort(combined)[::-1][:10]
    return {
        "sub_algorithm": sub_algorithm,
        "directed": graph.directed,
        "mean_in_centrality": float(np.mean(in_c)),
        "mean_out_centrality": float(np.mean(out_c)),
        "max_in_centrality": float(np.max(in_c)),
        "max_out_centrality": float(np.max(out_c)),
        "top_nodes": [(int(i), round(float(combined[i]), 6)) for i in top_idx],
        "completed_tasks": 1,
        "visualization_payload": build_graph_vis_payload(graph, scores=combined, metric_label="Degree Centrality"),
    }
