"""
Monte Carlo Accuracy vs Number of Simulations
===============================================
Runs the simulation at 100k, 1M, and 10M levels (sequential) and compares:
  • Execution time
  • Standard error of return estimate (accuracy proxy)
  • VaR(95%) convergence

Usage (run from project root):
    python experiments/monte_carlo_accuracy.py
Outputs:
    reports/mc_accuracy.png
    reports/mc_accuracy_data.csv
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

from algorithms.monte_carlo import run_monte_carlo_sequential

SIM_COUNTS     = [100_000, 1_000_000, 10_000_000]
PORTFOLIO      = 100_000.0
EXP_RETURN     = 0.08
VOLATILITY     = 0.20
CONF_LEVEL     = 0.95
TIME_HORIZON   = 1.0
CHUNK_SIZE     = 50_000
SEED           = 42
OUTPUT_DIR     = ROOT / "reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def run_accuracy_sweep() -> None:
    rows: list[dict] = []

    for n in SIM_COUNTS:
        print(f"[MC-Accuracy] Running {n:,} simulations …", end="", flush=True)
        t0 = time.perf_counter()
        result = run_monte_carlo_sequential(
            total_simulations=n,
            initial_portfolio=PORTFOLIO,
            expected_return=EXP_RETURN,
            volatility=VOLATILITY,
            confidence_level=CONF_LEVEL,
            time_horizon=TIME_HORIZON,
            chunk_size=CHUNK_SIZE,
            seed=SEED,
        )
        elapsed = time.perf_counter() - t0

        row = {
            "simulations": n,
            "exec_time_sec": elapsed,
            "avg_return_pct": result.get("avg_portfolio_return_pct", 0.0),
            "std_error_pct": result.get("std_error_return_pct", 0.0),
            "var_amount": result.get("var_amount", 0.0),
            "prob_loss_pct": result.get("probability_of_loss_pct", 0.0),
        }
        rows.append(row)
        print(f" done in {elapsed:.2f}s  (std_error={row['std_error_pct']:.6f}%)")

    # ── Save CSV ─────────────────────────────────────────────────────────────
    csv_path = OUTPUT_DIR / "mc_accuracy_data.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[MC-Accuracy] CSV → {csv_path}")

    # ── Plot ─────────────────────────────────────────────────────────────────
    BG  = "#0B0D12"
    FG  = "#F3F4F6"
    ACC = "#A78BFA"
    CYA = "#67C5E8"
    WRN = "#FBBF24"
    ERR = "#F87171"

    xs_labels = [f"{n//1000}k" if n < 1_000_000 else f"{n//1_000_000}M" for n in SIM_COUNTS]
    std_errors = [r["std_error_pct"] for r in rows]
    var_amounts = [r["var_amount"] for r in rows]
    exec_times  = [r["exec_time_sec"] for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.patch.set_facecolor(BG)

    for ax in axes:
        ax.set_facecolor(BG)
        ax.tick_params(colors=FG, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#1E2533")
        ax.grid(True, linestyle="--", alpha=0.4, color="#1E2533")

    # Std Error vs Simulations
    axes[0].plot(xs_labels, std_errors, marker="o", color=ACC, linewidth=2.2)
    axes[0].set_title("Std Error of Return vs # Simulations", color=FG, fontsize=10, fontweight="bold")
    axes[0].set_xlabel("# Simulations", color=FG, fontsize=9)
    axes[0].set_ylabel("Std Error (%)", color=FG, fontsize=9)
    for x, y in zip(xs_labels, std_errors):
        axes[0].annotate(f"{y:.5f}%", (x, y), textcoords="offset points",
                         xytext=(4, 6), color=CYA, fontsize=8)

    # VaR convergence
    axes[1].plot(xs_labels, var_amounts, marker="s", color=WRN, linewidth=2.2)
    axes[1].set_title("VaR(95%) Convergence vs # Simulations", color=FG, fontsize=10, fontweight="bold")
    axes[1].set_xlabel("# Simulations", color=FG, fontsize=9)
    axes[1].set_ylabel("VaR Amount ($)", color=FG, fontsize=9)
    for x, y in zip(xs_labels, var_amounts):
        axes[1].annotate(f"${y:,.0f}", (x, y), textcoords="offset points",
                         xytext=(4, 6), color=WRN, fontsize=8)

    # Execution time
    axes[2].bar(xs_labels, exec_times, color=[ERR, ACC, CYA], width=0.5)
    axes[2].set_title("Execution Time vs # Simulations", color=FG, fontsize=10, fontweight="bold")
    axes[2].set_xlabel("# Simulations", color=FG, fontsize=9)
    axes[2].set_ylabel("Time (seconds)", color=FG, fontsize=9)
    for x, y in zip(xs_labels, exec_times):
        axes[2].annotate(f"{y:.2f}s", (x, y), textcoords="offset points",
                         xytext=(-12, 4), color=FG, fontsize=8)

    fig.suptitle(
        f"Monte Carlo Accuracy Analysis  |  Portfolio ${PORTFOLIO:,.0f}  |  "
        f"μ={EXP_RETURN*100:.0f}%  σ={VOLATILITY*100:.0f}%  T={TIME_HORIZON}yr",
        color=FG, fontsize=11, fontweight="bold",
    )
    fig.tight_layout(pad=1.6)
    img_path = OUTPUT_DIR / "mc_accuracy.png"
    fig.savefig(img_path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"[MC-Accuracy] Chart → {img_path}")


if __name__ == "__main__":
    run_accuracy_sweep()
