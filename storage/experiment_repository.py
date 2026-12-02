"""Repository layer for saving, querying, comparing, and deleting experiments."""
from __future__ import annotations

import json
from typing import List, Optional

from core.models import (
    AlgorithmType,
    ExecutionMode,
    ExperimentConfig,
    ExperimentResult,
    FaultRecoveryInfo,
    WorkerMetric,
)
from storage.database import DatabaseManager


class ExperimentRepository:
    """SQLite CRUD repository for ExperimentResult objects."""

    def __init__(self, db_manager: Optional[DatabaseManager] = None) -> None:
        self.db = db_manager or DatabaseManager()

    def save(self, result: ExperimentResult) -> None:
        cfg = result.config
        sub_algo = cfg.graph_sub_algorithm.value if cfg.algorithm == AlgorithmType.GRAPH else ""
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO experiments (
                    experiment_id, timestamp, experiment_name, algorithm, sub_algorithm,
                    execution_mode, scheduling_strategy, dataset_size, num_workers, chunk_size,
                    repetitions, random_seed, status, execution_time_sec, cpu_avg_pct, cpu_peak_pct,
                    ram_avg_mb, ram_peak_mb, completed_tasks, failed_tasks, total_tasks,
                    communication_overhead_sec, task_creation_overhead_sec, speedup, efficiency_pct,
                    imbalance_pct, avg_worker_utilization_pct, config_json, worker_metrics_json,
                    fault_recovery_json, algorithm_metrics_json, visualization_json,
                    repetition_times_json, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.experiment_id,
                    result.timestamp,
                    cfg.experiment_name or f"{cfg.algorithm.value} ({cfg.execution_mode.value})",
                    cfg.algorithm.value,
                    sub_algo,
                    cfg.execution_mode.value,
                    cfg.scheduling_strategy.value,
                    cfg.dataset_size,
                    cfg.num_workers,
                    cfg.chunk_size,
                    cfg.repetitions,
                    cfg.random_seed,
                    result.status,
                    result.execution_time_sec,
                    result.cpu_avg_pct,
                    result.cpu_peak_pct,
                    result.ram_avg_mb,
                    result.ram_peak_mb,
                    result.completed_tasks,
                    result.failed_tasks,
                    result.total_tasks,
                    result.communication_overhead_sec,
                    result.task_creation_overhead_sec,
                    result.speedup,
                    result.efficiency_pct,
                    result.imbalance_pct,
                    result.avg_worker_utilization_pct,
                    json.dumps(cfg.to_dict()),
                    json.dumps([w.to_dict() for w in result.worker_metrics]),
                    json.dumps(result.fault_recovery.to_dict()) if result.fault_recovery else None,
                    json.dumps(result.algorithm_metrics),
                    json.dumps(result.visualization_payload),
                    json.dumps(result.repetition_times),
                    result.notes,
                ),
            )
            conn.commit()

    def list_all(self, limit: int = 200) -> List[ExperimentResult]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM experiments ORDER BY timestamp DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_result(r) for r in rows]

    def get_by_id(self, experiment_id: str) -> Optional[ExperimentResult]:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM experiments WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchone()
        return self._row_to_result(row) if row else None

    def find_matching_sequential_time(self, config: ExperimentConfig) -> Optional[float]:
        """Find the latest completed Sequential run matching algorithm, sub-algorithm, and dataset_size."""
        sub = config.graph_sub_algorithm.value if config.algorithm == AlgorithmType.GRAPH else ""
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT execution_time_sec FROM experiments
                WHERE algorithm = ? AND sub_algorithm = ? AND execution_mode = ?
                  AND dataset_size = ? AND status = 'Completed'
                ORDER BY timestamp DESC, rowid DESC LIMIT 1
                """,
                (config.algorithm.value, sub, ExecutionMode.SEQUENTIAL.value, config.dataset_size),
            ).fetchone()
        return float(row["execution_time_sec"]) if row else None

    def delete(self, experiment_id: str) -> None:
        with self.db.connect() as conn:
            conn.execute("DELETE FROM experiments WHERE experiment_id = ?", (experiment_id,))
            conn.commit()

    def clear_all(self) -> None:
        with self.db.connect() as conn:
            conn.execute("DELETE FROM experiments")
            conn.commit()

    @staticmethod
    def _row_to_result(row) -> ExperimentResult:
        cfg = ExperimentConfig.from_dict(json.loads(row["config_json"]))
        wms = [WorkerMetric(**w) for w in json.loads(row["worker_metrics_json"] or "[]")]
        fr_raw = row["fault_recovery_json"]
        fr = FaultRecoveryInfo(**json.loads(fr_raw)) if fr_raw else None
        algo_m = json.loads(row["algorithm_metrics_json"] or "{}")
        vis_p = json.loads(row["visualization_json"] or "{}")
        rep_t = json.loads(row["repetition_times_json"] or "[]")
        return ExperimentResult(
            experiment_id=row["experiment_id"],
            timestamp=row["timestamp"],
            config=cfg,
            status=row["status"],
            execution_time_sec=float(row["execution_time_sec"]),
            repetition_times=rep_t,
            cpu_avg_pct=float(row["cpu_avg_pct"]),
            cpu_peak_pct=float(row["cpu_peak_pct"]),
            ram_avg_mb=float(row["ram_avg_mb"]),
            ram_peak_mb=float(row["ram_peak_mb"]),
            completed_tasks=int(row["completed_tasks"]),
            failed_tasks=int(row["failed_tasks"]),
            total_tasks=int(row["total_tasks"]),
            communication_overhead_sec=float(row["communication_overhead_sec"]),
            task_creation_overhead_sec=float(row["task_creation_overhead_sec"]),
            speedup=row["speedup"],
            efficiency_pct=row["efficiency_pct"],
            imbalance_pct=float(row["imbalance_pct"]),
            avg_worker_utilization_pct=float(row["avg_worker_utilization_pct"]),
            worker_metrics=wms,
            fault_recovery=fr,
            algorithm_metrics=algo_m,
            visualization_payload=vis_p,
            notes=row["notes"] or "",
        )
