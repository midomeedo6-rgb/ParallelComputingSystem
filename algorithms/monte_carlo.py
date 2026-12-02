"""Large-Scale Financial Monte Carlo Simulation with independent per-task RNG streams."""
from __future__ import annotations

import math
import os
import time
from typing import Any, Callable, Dict, List, Optional
import numpy as np


def monte_carlo_chunk_task(
    n_sims: int,
    initial_portfolio: float,
    expected_return: float,
    volatility: float,
    time_horizon: float,
    seed_entropy: Any,
    task_id: int = 0,
    quantile_sample_size: int = 4096,
    simulate_skew_ms: float = 0.0,
) -> Dict[str, Any]:
    """
    Worker task: execute `n_sims` portfolio simulations using an isolated RNG stream.
    Model:
      R_i ~ Normal(mu * T, (sigma * sqrt(T))^2)
      V_i = V_0 * (1 + R_i)
      P_i = V_i - V_0
    Returns exact moments, loss count, min/max P&L, and a compact sorted quantile sketch.
    """
    t0 = time.perf_counter()
    if simulate_skew_ms > 0:
        time.sleep(simulate_skew_ms / 1000.0)

    rng = np.random.default_rng(seed_entropy)
    mu_t = expected_return * time_horizon
    sigma_t = volatility * math.sqrt(max(1e-9, time_horizon))

    # Process in memory-bounded sub-batches so 10M sims never exhausts RAM
    sub_batch = 250_000
    sum_returns = 0.0
    sum_sq_returns = 0.0
    sum_pnl = 0.0
    loss_count = 0
    min_pnl = float("inf")
    max_pnl = float("-inf")
    sample_chunks: List[np.ndarray] = []

    remaining = n_sims
    per_batch_sample = max(64, quantile_sample_size // max(1, (n_sims + sub_batch - 1) // sub_batch))

    while remaining > 0:
        cur = min(remaining, sub_batch)
        returns = rng.normal(loc=mu_t, scale=sigma_t, size=cur)
        pnl = initial_portfolio * returns

        sum_returns += float(np.sum(returns))
        sum_sq_returns += float(np.sum(returns * returns))
        sum_pnl += float(np.sum(pnl))
        loss_count += int(np.sum(pnl < 0.0))

        batch_min = float(np.min(pnl))
        batch_max = float(np.max(pnl))
        if batch_min < min_pnl:
            min_pnl = batch_min
        if batch_max > max_pnl:
            max_pnl = batch_max

        # Stratified quantile sample from this sub-batch
        if cur <= per_batch_sample:
            sample_chunks.append(pnl.astype(np.float32))
        else:
            step = cur // per_batch_sample
            sample_chunks.append(pnl[::step][:per_batch_sample].astype(np.float32))

        remaining -= cur

    merged_sample = np.concatenate(sample_chunks) if sample_chunks else np.array([], dtype=np.float32)
    merged_sample.sort()
    if len(merged_sample) > quantile_sample_size:
        idx = np.linspace(0, len(merged_sample) - 1, quantile_sample_size, dtype=np.int64)
        merged_sample = merged_sample[idx]

    elapsed = time.perf_counter() - t0
    return {
        "task_id": task_id,
        "n_sims": n_sims,
        "sum_returns": sum_returns,
        "sum_sq_returns": sum_sq_returns,
        "sum_pnl": sum_pnl,
        "loss_count": loss_count,
        "min_pnl": min_pnl,
        "max_pnl": max_pnl,
        "quantile_sample": merged_sample,
        "worker_pid": os.getpid(),
        "exec_time": elapsed,
    }


def merge_monte_carlo_partials(
    partials: List[Dict[str, Any]],
    initial_portfolio: float,
    confidence_level: float = 0.95,
) -> Dict[str, Any]:
    """Aggregate partial simulation statistics and compute VaR, CVaR, loss probability, and histogram."""
    total_sims = sum(int(p["n_sims"]) for p in partials)
    if total_sims == 0:
        raise ValueError("Total simulation count is zero.")

    sum_returns = sum(float(p["sum_returns"]) for p in partials)
    sum_sq_returns = sum(float(p["sum_sq_returns"]) for p in partials)
    sum_pnl = sum(float(p["sum_pnl"]) for p in partials)
    total_losses = sum(int(p["loss_count"]) for p in partials)
    worst_pnl = min(float(p["min_pnl"]) for p in partials)
    best_pnl = max(float(p["max_pnl"]) for p in partials)

    avg_return = sum_returns / total_sims
    var_return = max(0.0, (sum_sq_returns / total_sims) - (avg_return * avg_return))
    std_return = math.sqrt(var_return)
    avg_pnl = sum_pnl / total_sims
    avg_final_value = initial_portfolio + avg_pnl
    prob_loss = total_losses / total_sims

    # Combine stratified quantile samples weighted cleanly across chunks
    samples = [p["quantile_sample"] for p in partials if len(p["quantile_sample"]) > 0]
    combined_sample = np.concatenate(samples).astype(np.float64) if samples else np.array([avg_pnl])
    alpha = 1.0 - confidence_level
    q_alpha = float(np.quantile(combined_sample, alpha))
    # VaR_95% = -Q_0.05(P) (positive number denotes potential loss amount)
    var_amount = -q_alpha
    tail = combined_sample[combined_sample <= q_alpha]
    cvar_amount = float(-np.mean(tail)) if len(tail) > 0 else var_amount

    # Standard error of the mean estimate decreases with 1/sqrt(N)
    std_error_return = std_return / math.sqrt(total_sims)

    # Histogram payload for GUI plotting
    counts, bin_edges = np.histogram(combined_sample, bins=50)

    return {
        "total_simulations": total_sims,
        "initial_portfolio": initial_portfolio,
        "avg_portfolio_return_pct": avg_return * 100.0,
        "std_return_pct": std_return * 100.0,
        "std_error_return_pct": std_error_return * 100.0,
        "avg_pnl": avg_pnl,
        "avg_final_portfolio": avg_final_value,
        "probability_of_loss_pct": prob_loss * 100.0,
        "confidence_level_pct": confidence_level * 100.0,
        "var_amount": var_amount,
        "cvar_amount": cvar_amount,
        "worst_case_pnl": worst_pnl,
        "best_case_pnl": best_pnl,
        "worst_case_portfolio": initial_portfolio + worst_pnl,
        "visualization_payload": {
            "type": "monte_carlo",
            "hist_counts": counts.tolist(),
            "hist_edges": bin_edges.tolist(),
            "var_threshold_pnl": q_alpha,
            "avg_pnl": avg_pnl,
            "worst_pnl": worst_pnl,
        },
    }


def run_monte_carlo_sequential(
    total_simulations: int,
    initial_portfolio: float = 100_000.0,
    expected_return: float = 0.08,
    volatility: float = 0.20,
    confidence_level: float = 0.95,
    time_horizon: float = 1.0,
    chunk_size: int = 50_000,
    seed: int = 42,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Execute Monte Carlo simulations sequentially in chunks using independent SeedSequence streams."""
    effective_chunk = max(1_000, chunk_size)
    chunk_counts: List[int] = []
    remaining = total_simulations
    while remaining > 0:
        take = min(remaining, effective_chunk)
        chunk_counts.append(take)
        remaining -= take

    master_seq = np.random.SeedSequence(seed)
    child_seeds = master_seq.spawn(len(chunk_counts))

    partials: List[Dict[str, Any]] = []
    for idx, (cnt, child_seed) in enumerate(zip(chunk_counts, child_seeds)):
        if cancel_check and cancel_check():
            break
        part = monte_carlo_chunk_task(
            cnt, initial_portfolio, expected_return, volatility, time_horizon, child_seed, task_id=idx
        )
        partials.append(part)
        if progress_cb:
            progress_cb(idx + 1, len(chunk_counts))

    if not partials:
        return {"completed_tasks": 0}

    metrics = merge_monte_carlo_partials(partials, initial_portfolio, confidence_level)
    metrics["completed_tasks"] = len(partials)
    return metrics
