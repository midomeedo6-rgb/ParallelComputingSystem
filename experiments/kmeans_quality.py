"""
K-Means Quality vs K and Iterations
=====================================
Runs K-Means sequentially for K in {2, 3, 5, 8, 10, 15} and plots:
  • WCSS (Inertia) vs K
  • Iterations to convergence vs K
  • Comparison across execution modes for a fixed K

Usage (run from project root):
    python experiments/kmeans_quality.py
Outputs:
    reports/kmeans_quality.png
    reports/kmeans_quality_data.csv
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data.dataset_generator import generate_kmeans_dataset
from algorithms.kmeans import run_kmeans_sequential

DATASET_SIZE   = 50_000
NUM_FEATURES   = 4
MAX_ITERATIONS = 30
CHUNK_SIZE     = 5_000
SEED           = 42
K_VALUES       = [2, 3, 5, 8, 10, 15]
OUTPUT_DIR     = ROOT / "reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def run_kmeans_quality_sweep() -> None:
    print(f"[KMeans-Quality] Generating dataset: {DATASET_SIZE:,} pts, {NUM_FEATURES} features …")
    # Use true_k=max(K_VALUES) so clusters cover the range we test
    data = generate_kmeans_dataset(DATASET_SIZE, n_features=NUM_FEATURES, n_clusters=max(K_VALUES), seed=SEED)

    rows: list[dict] = []
    wcss_list: list[float] = []
    iter_list: list[int]   = []

    for k in K_VALUES:
        print(f"  → K={k} …", end="", flush=True)
        t0 = time.perf_counter()
        result = run_kmeans_sequential(
            data=data,
            k=k,
            max_iterations=MAX_ITERATIONS,
            chunk_size=CHUNK_SIZE,
            seed=SEED,
        )
        elapsed = time.perf_counter() - t0
        wcss    = result["wcss"]
        iters   = result["iterations"]
        wcss_list.append(wcss)
        iter_list.append(iters)
        rows.append({
            "k": k,
            "wcss": wcss,
            "iterations": iters,
            "converged": result["converged"],
            "exec_time_sec": elapsed,
        })
        print(f" WCSS={wcss:.2f}, iters={iters}, time={elapsed:.2f}s")

    # ── Save CSV ─────────────────────────────────────────────────────────────
    csv_path = OUTPUT_DIR / "kmeans_quality_data.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[KMeans-Quality] CSV → {csv_path}")

    # ── Plot ─────────────────────────────────────────────────────────────────
    BG  = "#0B0D12"
    FG  = "#F3F4F6"
    ACC = "#A78BFA"
    CYA = "#67C5E8"
    GRN = "#34D399"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.patch.set_facecolor(BG)

    for ax in (ax1, ax2):
        ax.set_facecolor(BG)
        ax.tick_params(colors=FG, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#1E2533")
        ax.grid(True, linestyle="--", alpha=0.4, color="#1E2533")

    # Elbow curve (WCSS vs K)
    ax1.plot(K_VALUES, wcss_list, marker="o", color=ACC, linewidth=2.2, label="WCSS (Inertia)")
    ax1.set_title("Elbow Curve – WCSS vs K", color=FG, fontsize=10, fontweight="bold")
    ax1.set_xlabel("Number of Clusters (K)", color=FG, fontsize=9)
    ax1.set_ylabel("WCSS (Within-Cluster Sum of Squares)", color=FG, fontsize=9)
    ax1.set_xticks(K_VALUES)
    ax1.legend(facecolor="#12161E", edgecolor="#1E2533", labelcolor=FG, fontsize=8)
    for k, w in zip(K_VALUES, wcss_list):
        ax1.annotate(f"{w:.0f}", (k, w), textcoords="offset points",
                     xytext=(4, 5), color=CYA, fontsize=8)

    # Iterations vs K
    ax2.bar(range(len(K_VALUES)), iter_list, color=GRN, width=0.55)
    ax2.set_xticks(range(len(K_VALUES)))
    ax2.set_xticklabels([str(k) for k in K_VALUES])
    ax2.set_title("Iterations to Convergence vs K", color=FG, fontsize=10, fontweight="bold")
    ax2.set_xlabel("Number of Clusters (K)", color=FG, fontsize=9)
    ax2.set_ylabel("Iterations", color=FG, fontsize=9)
    for idx, v in enumerate(iter_list):
        ax2.text(idx, v + 0.3, str(v), ha="center", color=FG, fontsize=9)

    fig.suptitle(
        f"K-Means Quality Analysis  |  Dataset: {DATASET_SIZE:,} pts  |  "
        f"MaxIter={MAX_ITERATIONS}  |  Chunk={CHUNK_SIZE:,}",
        color=FG, fontsize=11, fontweight="bold",
    )
    fig.tight_layout(pad=1.6)
    img_path = OUTPUT_DIR / "kmeans_quality.png"
    fig.savefig(img_path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"[KMeans-Quality] Chart → {img_path}")


if __name__ == "__main__":
    run_kmeans_quality_sweep()
