"""
Scalability Sweep Experiment
============================
Tests execution time of K-Means (default) for varying numbers of workers
(1, 2, 4, 8) and plots Speedup and Efficiency curves.

Usage (run from project root):
    python experiments/scalability_experiments.py
Outputs:
    reports/scalability_speedup.png
    reports/scalability_data.csv
"""
from __future__ import annotations

import csv
import os
import sys
import time
import math
from pathlib import Path

# ── make sure project root is on sys.path ───────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data.dataset_generator import generate_kmeans_dataset
from core.models import ExperimentConfig, AlgorithmType, ExecutionMode, SchedulingStrategy
from engines.multiprocessing_engine import MultiprocessingEngine

# ── Parameters ───────────────────────────────────────────────────────────────
DATASET_SIZE   = 200_000      # 200 k points – large enough to show parallel gains
NUM_FEATURES   = 4
NUM_CLUSTERS   = 8
MAX_ITERATIONS = 15
CHUNK_SIZE     = 10_000
SEED           = 42
WORKER_COUNTS  = [1, 2, 4, 8]
OUTPUT_DIR     = ROOT / "reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _make_config(n_workers: int) -> ExperimentConfig:
    cfg = ExperimentConfig()
    cfg.algorithm          = AlgorithmType.KMEANS
    cfg.execution_mode     = ExecutionMode.MULTIPROCESSING
    cfg.dataset_size       = DATASET_SIZE
    cfg.num_workers        = n_workers
    cfg.chunk_size         = CHUNK_SIZE
    cfg.num_clusters       = NUM_CLUSTERS
    cfg.num_features       = NUM_FEATURES
    cfg.max_iterations     = MAX_ITERATIONS
    cfg.random_seed        = SEED
    cfg.scheduling_strategy = SchedulingStrategy.STATIC
    return cfg


def _run_one(data: np.ndarray, n_workers: int) -> float:
    """Return wall-clock execution time in seconds."""
    cfg = _make_config(n_workers)
    engine = MultiprocessingEngine()
    snaps = []
    t0 = time.perf_counter()
    result = engine.run(config=cfg, dataset=data,
                        progress_cb=lambda s: snaps.append(s),
                        cancel_check=lambda: False)
    t1 = time.perf_counter()
    return result.execution_time_sec if result.execution_time_sec > 0 else (t1 - t0)


def run_scalability_sweep() -> None:
    print(f"[Scalability] Generating dataset: {DATASET_SIZE:,} points, {NUM_FEATURES} features …")
    data = generate_kmeans_dataset(DATASET_SIZE, n_features=NUM_FEATURES, n_clusters=NUM_CLUSTERS, seed=SEED)

    times: list[float] = []
    for w in WORKER_COUNTS:
        print(f"  → workers={w} …", end="", flush=True)
        t = _run_one(data, w)
        times.append(t)
        print(f" {t:.3f}s")

    # ── Sequential baseline = single-worker multiprocessing ─────────────────
    t_seq = times[0]  # 1 worker ≈ sequential
    speedups    = [t_seq / t for t in times]
    efficiencies = [(s / w) * 100.0 for s, w in zip(speedups, WORKER_COUNTS)]

    # ── Save CSV ─────────────────────────────────────────────────────────────
    csv_path = OUTPUT_DIR / "scalability_data.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["workers", "exec_time_sec", "speedup", "efficiency_pct"])
        for w, t, s, e in zip(WORKER_COUNTS, times, speedups, efficiencies):
            writer.writerow([w, f"{t:.4f}", f"{s:.4f}", f"{e:.2f}"])
    print(f"[Scalability] CSV saved → {csv_path}")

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

    # Speedup
    ax1.plot(WORKER_COUNTS, speedups, marker="o", color=ACC, linewidth=2.2, label="Measured Speedup")
    ax1.plot(WORKER_COUNTS, WORKER_COUNTS, linestyle="--", color=GRN, linewidth=1.4, label="Ideal Linear Speedup")
    ax1.set_xlabel("Number of Workers", color=FG, fontsize=9)
    ax1.set_ylabel("Speedup  (T₁ / Tₚ)", color=FG, fontsize=9)
    ax1.set_title("Scalability – Speedup vs Workers", color=FG, fontsize=10, fontweight="bold")
    ax1.legend(facecolor="#12161E", edgecolor="#1E2533", labelcolor=FG, fontsize=8)
    ax1.set_xticks(WORKER_COUNTS)

    for w, s in zip(WORKER_COUNTS, speedups):
        ax1.annotate(f"{s:.2f}×", (w, s), textcoords="offset points",
                     xytext=(4, 6), color=CYA, fontsize=8)

    # Efficiency
    ax2.plot(WORKER_COUNTS, efficiencies, marker="s", color=CYA, linewidth=2.2, label="Parallel Efficiency")
    ax2.axhline(100.0, linestyle="--", color=GRN, linewidth=1.4, label="Ideal 100%")
    ax2.set_xlabel("Number of Workers", color=FG, fontsize=9)
    ax2.set_ylabel("Efficiency  (Speedup / Workers) × 100 %", color=FG, fontsize=9)
    ax2.set_title("Scalability – Efficiency vs Workers", color=FG, fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 115)
    ax2.legend(facecolor="#12161E", edgecolor="#1E2533", labelcolor=FG, fontsize=8)
    ax2.set_xticks(WORKER_COUNTS)

    for w, e in zip(WORKER_COUNTS, efficiencies):
        ax2.annotate(f"{e:.1f}%", (w, e), textcoords="offset points",
                     xytext=(4, 6), color=ACC, fontsize=8)

    fig.suptitle(
        f"K-Means Scalability  |  Dataset: {DATASET_SIZE:,} points  |  Chunk: {CHUNK_SIZE:,}",
        color=FG, fontsize=11, fontweight="bold", y=1.01,
    )
    fig.tight_layout(pad=1.6)
    img_path = OUTPUT_DIR / "scalability_speedup.png"
    fig.savefig(img_path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"[Scalability] Chart saved → {img_path}")


if __name__ == "__main__":
    run_scalability_sweep()
