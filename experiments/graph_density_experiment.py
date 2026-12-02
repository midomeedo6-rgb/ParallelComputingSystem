"""
Graph Density Experiment
=========================
Tests execution time of BFS / PageRank for graphs of varying density
(Sparse, Medium, Dense) and varying sizes (500, 2000, 5000 nodes).
Also activates the level-synchronous BFS frontier function.

Usage (run from project root):
    python experiments/graph_density_experiment.py
Outputs:
    reports/graph_density.png
    reports/graph_density_data.csv
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data.dataset_generator import generate_graph_dataset
from algorithms.graph_processing import (
    bfs_single_source,
    bfs_frontier_chunk_task,   # ← the previously-unused level-synchronous version
    run_graph_sequential,
)

NODE_COUNTS   = [500, 2_000, 5_000]
DENSITIES     = ["Sparse", "Medium", "Dense"]
OUTPUT_DIR    = ROOT / "reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SEED          = 42


def _run_bfs_level_sync(adj, start: int = 0) -> float:
    """Level-synchronous parallel BFS using bfs_frontier_chunk_task (single-process demo)."""
    n = len(adj)
    visited = [False] * n
    visited[start] = True
    frontier = [start]
    t0 = time.perf_counter()
    while frontier:
        # Simulate parallel chunks: split frontier into 2 chunks
        mid = max(1, len(frontier) // 2)
        chunks = [frontier[:mid], frontier[mid:]]
        next_frontier: list[int] = []
        for chunk in chunks:
            if not chunk:
                continue
            result = bfs_frontier_chunk_task(adj, chunk, visited, task_id=0)
            for v in result["next_nodes"]:
                if not visited[v]:
                    visited[v] = True
                    next_frontier.append(v)
        frontier = next_frontier
    return time.perf_counter() - t0


def run_density_sweep() -> None:
    rows: list[dict] = []

    for density in DENSITIES:
        for n_nodes in NODE_COUNTS:
            print(f"  → density={density}, nodes={n_nodes} …", end="", flush=True)

            graph_data = generate_graph_dataset(
                num_nodes=n_nodes,
                density_label=density,
                directed=False,
                weighted=False,
                seed=SEED,
            )
            adj = graph_data.adj
            n_edges = graph_data.num_edges

            # Standard BFS from node 0
            t0 = time.perf_counter()
            bfs_result = bfs_single_source(adj, 0)
            t_bfs_std = time.perf_counter() - t0

            # Level-synchronous BFS
            t_bfs_ls = _run_bfs_level_sync(adj, 0)

            # PageRank (10 iterations)
            t0 = time.perf_counter()
            run_graph_sequential(graph_data, sub_algorithm="PageRank", damping=0.85, max_iterations=10, tolerance=1e-6)
            t_pr = time.perf_counter() - t0

            row = {
                "density": density,
                "num_nodes": n_nodes,
                "num_edges": n_edges,
                "bfs_standard_sec": t_bfs_std,
                "bfs_level_sync_sec": t_bfs_ls,
                "pagerank_sec": t_pr,
                "reachable": bfs_result["reachable_count"],
            }
            rows.append(row)
            print(f" edges={n_edges:,}  BFS={t_bfs_std:.4f}s  BFS-LS={t_bfs_ls:.4f}s  PR={t_pr:.4f}s")

    # ── Save CSV ─────────────────────────────────────────────────────────────
    csv_path = OUTPUT_DIR / "graph_density_data.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[GraphDensity] CSV → {csv_path}")

    # ── Plot ─────────────────────────────────────────────────────────────────
    BG  = "#0B0D12"
    FG  = "#F3F4F6"
    ACC = "#A78BFA"
    CYA = "#67C5E8"
    GRN = "#34D399"
    WRN = "#FBBF24"

    DENSITY_COLORS = {"Sparse": GRN, "Medium": ACC, "Dense": CYA}

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor(BG)

    for ax in axes:
        ax.set_facecolor(BG)
        ax.tick_params(colors=FG, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#1E2533")
        ax.grid(True, linestyle="--", alpha=0.4, color="#1E2533")

    # BFS time vs nodes, by density
    for density in DENSITIES:
        sub = [r for r in rows if r["density"] == density]
        xs  = [r["num_nodes"] for r in sub]
        ys  = [r["bfs_standard_sec"] * 1000 for r in sub]  # ms
        axes[0].plot(xs, ys, marker="o", label=density,
                     color=DENSITY_COLORS[density], linewidth=2.0)

    axes[0].set_title("BFS Execution Time vs Graph Size & Density", color=FG, fontsize=10, fontweight="bold")
    axes[0].set_xlabel("Number of Nodes", color=FG, fontsize=9)
    axes[0].set_ylabel("BFS Time (milliseconds)", color=FG, fontsize=9)
    axes[0].legend(title="Density", title_fontsize=8, facecolor="#12161E",
                   edgecolor="#1E2533", labelcolor=FG, fontsize=8)

    # PageRank time vs nodes, by density
    for density in DENSITIES:
        sub = [r for r in rows if r["density"] == density]
        xs  = [r["num_nodes"] for r in sub]
        ys  = [r["pagerank_sec"] * 1000 for r in sub]  # ms
        axes[1].plot(xs, ys, marker="s", label=density,
                     color=DENSITY_COLORS[density], linewidth=2.0, linestyle="--")

    axes[1].set_title("PageRank Execution Time vs Graph Size & Density", color=FG, fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Number of Nodes", color=FG, fontsize=9)
    axes[1].set_ylabel("PageRank Time (milliseconds)", color=FG, fontsize=9)
    axes[1].legend(title="Density", title_fontsize=8, facecolor="#12161E",
                   edgecolor="#1E2533", labelcolor=FG, fontsize=8)

    fig.suptitle(
        "Graph Density & Size Analysis  |  Seed=42  |  PageRank: 10 iterations",
        color=FG, fontsize=11, fontweight="bold",
    )
    fig.tight_layout(pad=1.6)
    img_path = OUTPUT_DIR / "graph_density.png"
    fig.savefig(img_path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"[GraphDensity] Chart → {img_path}")


if __name__ == "__main__":
    run_density_sweep()
