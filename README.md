# PDCS STELLAR — Parallel & Distributed Computing System

A full-featured Python Desktop Application built with **PySide6**, **multiprocessing**, **Dask Distributed**, **NumPy**, **psutil**, **Matplotlib**, **SQLite**, and **ReportLab**.

---

## Project Architecture

```
ParallelComputingSystem/
├── main.py                        # Desktop application entrypoint
├── run_dask_local.bat             # ★ One-click Dask cluster launcher (Windows)
├── requirements.txt               # Python dependencies
├── core/
│   ├── models.py                  # Config, Result, Telemetry & FaultRecovery dataclasses
│   └── controller.py              # ExperimentController & 3-mode comparison orchestrator
├── data/
│   ├── dataset_generator.py       # Synthetic K-Means blobs & Random Graph generators
│   └── dataset_loader.py          # Validated CSV/NPY/Edge-list/JSON loaders
├── algorithms/
│   ├── kmeans.py                  # Manual Euclidean K-Means + WCSS (no sklearn)
│   ├── graph_processing.py        # Manual BFS (std + level-sync), Shortest Path, PageRank, Degree Centrality
│   └── monte_carlo.py             # Financial Monte Carlo (SeedSequence, VaR 95%, CVaR, Loss Prob)
├── engines/
│   ├── sequential_engine.py       # Mode 1: Single-process execution
│   ├── multiprocessing_engine.py  # Mode 2: Multi-core Python multiprocessing
│   ├── dask_engine.py             # Mode 3: Dask Distributed + Fault Recovery
│   └── task_scheduler.py          # ★ Static, Dynamic & Load-Balanced (LPT); per-task timing
├── optimization/
│   ├── load_balancer.py           # Before/After workload imbalance benchmark
│   └── chunk_optimizer.py         # Chunk-size sweep (100, 1 000, 10 000, 50 000)
├── monitoring/
│   ├── system_monitor.py          # Real-time psutil CPU & process-tree RAM monitor
│   └── performance_metrics.py     # Speedup, Efficiency, Imbalance & Worker Utilization
├── visualization/
│   ├── performance_charts.py      # ★ 10+ interactive Matplotlib charts incl. Scalability-Workers,
│   │                              #   MC Accuracy, K-Means Elbow, Load-Balance, Chunk-Sweep
│   └── graph_visualization.py     # K-Means clusters, Graph paths/scores, Monte Carlo VaR histogram
├── experiments/                   # ★ NEW — standalone sweep scripts
│   ├── scalability_experiments.py # Worker scalability sweep (1,2,4,8) → Speedup & Efficiency plots
│   ├── monte_carlo_accuracy.py    # MC accuracy sweep (100k, 1M, 10M sims) → Std-Error & VaR plots
│   ├── kmeans_quality.py          # K-Means quality sweep (K=2…15) → Elbow & Iterations plots
│   └── graph_density_experiment.py# Graph density sweep (Sparse/Medium/Dense) + BFS level-sync demo
├── storage/
│   ├── database.py                # SQLite schema
│   └── experiment_repository.py   # Experiment persistence & baseline lookup
├── reports/
│   ├── csv_exporter.py            # CSV export
│   └── pdf_generator.py           # ReportLab PDF performance report generator
├── gui/
│   ├── styles.py                  # Dark slate theme & KPI widgets
│   ├── main_window.py             # 6-screen navigation shell & QThread workers
│   ├── dashboard.py               # Screen 1: Main Dashboard
│   ├── algorithm_selection.py     # Screen 2: Algorithm Selection
│   ├── experiment_config.py       # Screen 3: Experiment Configuration
│   ├── execution_monitor.py       # Screen 4: Execution Monitoring
│   ├── performance_comparison.py  # Screen 5: Performance Comparison (incl. sweep buttons)
│   └── experiment_history.py      # Screen 6: Experiment History
└── tests/
    ├── test_kmeans.py
    ├── test_graph.py
    ├── test_monte_carlo.py
    ├── test_execution_modes.py
    ├── test_fault_tolerance.py
    └── test_testing_and_correctness.py  # ★ Section 8 — full correctness suite
```

---

## Installation & Running

```bash
pip install -r requirements.txt
python main.py
```

---

## Running Automated Tests

```bash
pytest -v
```

> Cross-validation tests require `scikit-learn` and `networkx`:
> ```bash
> pip install scikit-learn networkx
> pytest tests/test_testing_and_correctness.py -v
> ```

---

## ★ Running a Local Dask Cluster (Distributed Mode)

Before selecting **"Dask Distributed"** execution mode in the GUI, you must have a Dask
scheduler and workers running.

### Option A — One-Click (Windows)

```bat
run_dask_local.bat
```

This opens 5 terminal windows: one Dask Scheduler and four Dask Workers.
Then, in a **separate** terminal:

```bash
python main.py
```

Select **Dask Distributed** mode in the GUI.

### Option B — Manual

```bash
# Terminal 1 — Scheduler
dask-scheduler --port 8786

# Terminal 2–5 — Workers (open one per CPU core you want to use)
dask-worker localhost:8786 --nthreads 1 --memory-limit 2GB
```

Dask dashboard (live task graph, worker status):
> http://localhost:8787/status

> **Note:** Dask Distributed uses `dask.distributed.LocalCluster` with multi-process workers,
> demonstrating real task distribution, IPC overhead, and worker crash recovery on a single machine.

---

## ★ Standalone Experiment Scripts

These scripts run headlessly (no GUI) and produce PNG charts + CSV data in `reports/`.

| Script | What it does |
|--------|-------------|
| `python experiments/scalability_experiments.py` | Tests K-Means with 1 / 2 / 4 / 8 workers; plots Speedup & Efficiency curves |
| `python experiments/monte_carlo_accuracy.py` | Runs 100k / 1M / 10M simulations; plots Std-Error & VaR convergence |
| `python experiments/kmeans_quality.py` | Sweeps K = 2…15; plots Elbow (WCSS) & Iterations-to-Convergence |
| `python experiments/graph_density_experiment.py` | Tests Sparse / Medium / Dense graphs; demonstrates level-synchronous BFS |

Run all sweeps at once:

```bash
python experiments/scalability_experiments.py && ^
python experiments/monte_carlo_accuracy.py    && ^
python experiments/kmeans_quality.py          && ^
python experiments/graph_density_experiment.py
```

---

## Performance Notes

| Metric | Method | Note |
|--------|--------|------|
| Speedup | T_seq / T_p | Sequential baseline stored per algorithm+dataset+seed |
| Parallel Efficiency | Speedup / Workers × 100% | — |
| Communication Overhead | Wall time − compute − task-creation overhead | **Estimated** (indirect measurement): difference of wall-clock time minus worker compute time minus pool setup overhead. Not measured via network instrumentation. See Section 7 of the report. |
| Task Execution Time | Stored per task via `exec_time` field in every task result dict | Available in `task_scheduler.TaskTimingRecord` |

---

## Recommended Dataset Sizes for Meaningful Parallel Gains

| Algorithm | Recommended Minimum | Reason |
|-----------|---------------------|--------|
| K-Means | 500,000 points | Parallelism overhead dominates below ~100k |
| Monte Carlo | 2,000,000 simulations | Python process startup cost is ~0.3s |
| Graph BFS/PageRank | ≥ 5,000 nodes, Dense | Python per-task overhead dominates small graphs |

---

## Fault Tolerance — What Happens When a Worker Fails

When **"Simulate Worker Failure"** is enabled in Experiment Config and Dask Distributed mode is used:

1. The first worker to exceed `failure_delay_tasks` completed tasks is terminated via `worker.close()`.
2. Dask's scheduler detects the lost heartbeat (within ~5 s).
3. Pure-function tasks whose futures have not yet been collected are **automatically rescheduled** on the remaining workers.
4. Tasks that have already been retrieved (collected futures) are considered **completed and safe**.
5. Tasks that were in-flight (submitted but not yet returned) and whose intermediate data was held only by the failed worker may be **lost**; the client must re-submit them.
6. The GUI displays the failure event, failed worker name, affected tasks, recovered tasks, and lost tasks in the Execution Monitor screen.

> **Recovery limitation:** Stateful in-worker mutations or un-replicated intermediate objects
> require client re-submission. Dask does **not** checkpoint intermediate results to disk by default.
