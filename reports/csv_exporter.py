"""CSV export utility for experiment metrics and per-worker telemetry."""
from __future__ import annotations

import json
from typing import List
import pandas as pd

from core.models import ExperimentResult


def export_experiments_to_csv(experiments: List[ExperimentResult], output_path: str) -> str:
    """Export a list of ExperimentResult records into a structured CSV file."""
    rows = []
    for exp in experiments:
        cfg = exp.config
        rows.append(
            {
                "experiment_id": exp.experiment_id,
                "timestamp": exp.timestamp,
                "experiment_name": cfg.experiment_name,
                "algorithm": cfg.algorithm.value,
                "sub_algorithm": cfg.graph_sub_algorithm.value if cfg.algorithm.name == "GRAPH" else "",
                "execution_mode": cfg.execution_mode.value,
                "scheduling_strategy": cfg.scheduling_strategy.value,
                "dataset_size": cfg.dataset_size,
                "num_workers": cfg.num_workers,
                "chunk_size": cfg.chunk_size,
                "repetitions": cfg.repetitions,
                "random_seed": cfg.random_seed,
                "status": exp.status,
                "execution_time_sec": round(exp.execution_time_sec, 6),
                "speedup": round(exp.speedup, 4) if exp.speedup is not None else "",
                "efficiency_pct": round(exp.efficiency_pct, 2) if exp.efficiency_pct is not None else "",
                "cpu_avg_pct": round(exp.cpu_avg_pct, 2),
                "cpu_peak_pct": round(exp.cpu_peak_pct, 2),
                "ram_avg_mb": round(exp.ram_avg_mb, 2),
                "ram_peak_mb": round(exp.ram_peak_mb, 2),
                "completed_tasks": exp.completed_tasks,
                "failed_tasks": exp.failed_tasks,
                "total_tasks": exp.total_tasks,
                "communication_overhead_sec": round(exp.communication_overhead_sec, 6),
                "task_creation_overhead_sec": round(exp.task_creation_overhead_sec, 6),
                "imbalance_pct": round(exp.imbalance_pct, 2),
                "avg_worker_utilization_pct": round(exp.avg_worker_utilization_pct, 2),
                "fault_simulated": bool(exp.fault_recovery and exp.fault_recovery.failure_simulated),
                "algorithm_metrics": json.dumps(exp.algorithm_metrics),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path
