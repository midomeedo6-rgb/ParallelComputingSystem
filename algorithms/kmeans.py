"""Manual Large-Scale K-Means Clustering implementation (no sklearn in main algorithm)."""
from __future__ import annotations

import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np


def initialize_centroids(data: np.ndarray, k: int, seed: int = 42) -> np.ndarray:
    """
    Manual K-Means++ initialization (deterministic via `seed`):
    Selects the first centroid uniformly, then picks each next centroid with
    probability proportional to squared Euclidean distance to nearest chosen centroid.
    Uses a deterministic subsample on huge datasets (>25k points) for O(1) startup speed.
    """
    n_samples = data.shape[0]
    if k <= 0 or k > n_samples:
        raise ValueError(f"Number of clusters K={k} must be between 1 and {n_samples}.")

    rng = np.random.default_rng(seed)
    pool = data
    if n_samples > 25_000:
        sub_idx = rng.choice(n_samples, size=25_000, replace=False)
        pool = data[sub_idx]

    m = pool.shape[0]
    centroids = np.empty((k, pool.shape[1]), dtype=np.float64)
    first_idx = int(rng.integers(0, m))
    centroids[0] = pool[first_idx]

    closest_sq = np.sum((pool - centroids[0]) ** 2, axis=1)
    for c_idx in range(1, k):
        total_sq = float(np.sum(closest_sq))
        if total_sq <= 0.0:
            next_idx = int(rng.integers(0, m))
        else:
            probs = closest_sq / total_sq
            next_idx = int(rng.choice(m, p=probs))
        centroids[c_idx] = pool[next_idx]
        dist_sq_new = np.sum((pool - centroids[c_idx]) ** 2, axis=1)
        closest_sq = np.minimum(closest_sq, dist_sq_new)

    return np.ascontiguousarray(centroids, dtype=np.float64)


def kmeans_chunk_task(
    chunk: np.ndarray,
    centroids: np.ndarray,
    task_id: int = 0,
    simulate_skew_ms: float = 0.0,
) -> Dict[str, Any]:
    """
    Worker task: compute Euclidean distance from every point in `chunk` to every
    centroid, assign nearest cluster, and return partial sums, counts, and WCSS.
    Uses micro-batching inside the worker to keep peak RAM bounded even for large chunks.
    """
    t0 = time.perf_counter()
    n_points, n_features = chunk.shape
    k = centroids.shape[0]

    partial_sums = np.zeros((k, n_features), dtype=np.float64)
    partial_counts = np.zeros(k, dtype=np.int64)
    partial_wcss = 0.0

    # Optional controlled workload skew for Load Balancing experiments
    if simulate_skew_ms > 0:
        time.sleep(simulate_skew_ms / 1000.0)

    micro_batch = 8192
    for start in range(0, n_points, micro_batch):
        sub = chunk[start : start + micro_batch]
        # Manual Euclidean distance: d(x, c) = sqrt(sum_j (x_j - c_j)^2)
        diff = sub[:, np.newaxis, :] - centroids[np.newaxis, :, :]
        sq_dists = np.sum(diff * diff, axis=2)
        dists = np.sqrt(sq_dists)
        labels = np.argmin(dists, axis=1)

        # Accumulate WCSS = sum ||x_i - mu_k||^2
        min_sq = sq_dists[np.arange(len(sub)), labels]
        partial_wcss += float(np.sum(min_sq))

        # Accumulate partial sums and counts per cluster
        counts_batch = np.bincount(labels, minlength=k)
        partial_counts += counts_batch
        for c_idx in range(k):
            mask = labels == c_idx
            if np.any(mask):
                partial_sums[c_idx] += np.sum(sub[mask], axis=0)

    elapsed = time.perf_counter() - t0
    return {
        "task_id": task_id,
        "partial_sums": partial_sums,
        "partial_counts": partial_counts,
        "partial_wcss": partial_wcss,
        "num_points": n_points,
        "worker_pid": os.getpid(),
        "exec_time": elapsed,
    }


def merge_kmeans_iterations(
    partials: List[Dict[str, Any]],
    old_centroids: np.ndarray,
    data: np.ndarray,
    seed: int,
    iteration_idx: int,
) -> Tuple[np.ndarray, float, float]:
    """
    Combine partial sums and counts from workers to compute new centroids:
    C_k = (1 / N_k) * sum(x_i), and return (new_centroids, total_wcss, max_shift).
    """
    k, n_features = old_centroids.shape
    total_sums = np.zeros((k, n_features), dtype=np.float64)
    total_counts = np.zeros(k, dtype=np.int64)
    total_wcss = 0.0

    for part in partials:
        total_sums += part["partial_sums"]
        total_counts += part["partial_counts"]
        total_wcss += float(part["partial_wcss"])

    new_centroids = np.empty_like(old_centroids)
    rng = np.random.default_rng(seed + iteration_idx + 1)
    for c_idx in range(k):
        if total_counts[c_idx] > 0:
            new_centroids[c_idx] = total_sums[c_idx] / float(total_counts[c_idx])
        else:
            # Re-initialize empty cluster from an existing point
            rand_idx = int(rng.integers(0, data.shape[0]))
            new_centroids[c_idx] = data[rand_idx]

    shift = float(np.max(np.linalg.norm(new_centroids - old_centroids, axis=1)))
    return new_centroids, total_wcss, shift


def assign_labels_sample(data: np.ndarray, centroids: np.ndarray, max_points: int = 2000) -> Dict[str, Any]:
    """Compute a small 2D projection sample with cluster assignments for GUI scatter plots."""
    n = data.shape[0]
    step = max(1, n // max_points)
    sample = data[::step][:max_points]
    diff = sample[:, np.newaxis, :] - centroids[np.newaxis, :, :]
    dists = np.sqrt(np.sum(diff * diff, axis=2))
    labels = np.argmin(dists, axis=1)
    return {
        "type": "kmeans",
        "points_x": sample[:, 0].tolist(),
        "points_y": (sample[:, 1] if sample.shape[1] > 1 else np.zeros(len(sample))).tolist(),
        "labels": labels.tolist(),
        "centroids_x": centroids[:, 0].tolist(),
        "centroids_y": (centroids[:, 1] if centroids.shape[1] > 1 else np.zeros(len(centroids))).tolist(),
    }


def run_kmeans_sequential(
    data: np.ndarray,
    k: int,
    max_iterations: int = 25,
    tolerance: float = 1e-4,
    seed: int = 42,
    chunk_size: int = 10_000,
    progress_cb: Optional[Callable[[int, int, float], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Execute manual K-Means sequentially in a single process."""
    centroids = initialize_centroids(data, k, seed)
    n_samples = data.shape[0]
    wcss_history: List[float] = []
    iterations_run = 0
    converged = False
    completed_tasks = 0

    for it in range(max_iterations):
        if cancel_check and cancel_check():
            break

        partials = []
        # Process data sequentially in slices without spawning any subprocesses
        num_slices = max(1, (n_samples + chunk_size - 1) // chunk_size)
        for s_idx in range(num_slices):
            if cancel_check and cancel_check():
                break
            start = s_idx * chunk_size
            end = min(n_samples, start + chunk_size)
            partials.append(kmeans_chunk_task(data[start:end], centroids, task_id=completed_tasks))
            completed_tasks += 1

        if not partials:
            break

        new_centroids, total_wcss, shift = merge_kmeans_iterations(
            partials, centroids, data, seed, it
        )
        wcss_history.append(total_wcss)
        centroids = new_centroids
        iterations_run = it + 1

        if progress_cb:
            progress_cb(iterations_run, max_iterations, total_wcss)

        if shift <= tolerance:
            converged = True
            break

    # Final WCSS evaluated on final centroids
    final_part = kmeans_chunk_task(data, centroids, task_id=completed_tasks)
    final_wcss = float(final_part["partial_wcss"])

    return {
        "centroids": centroids,
        "wcss": final_wcss,
        "wcss_history": wcss_history,
        "iterations": iterations_run,
        "converged": converged,
        "completed_tasks": completed_tasks,
        "cluster_sizes": final_part["partial_counts"].tolist(),
        "visualization_payload": assign_labels_sample(data, centroids),
    }
