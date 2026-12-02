"""SQLite database initialization and connection manager for experiment persistence."""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path


DEFAULT_DB_PATH = str(Path(__file__).resolve().parent / "experiments.db")


class DatabaseManager:
    """Manages SQLite schema creation and connections."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        self._init_schema()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    experiment_name TEXT,
                    algorithm TEXT NOT NULL,
                    sub_algorithm TEXT,
                    execution_mode TEXT NOT NULL,
                    scheduling_strategy TEXT NOT NULL,
                    dataset_size INTEGER NOT NULL,
                    num_workers INTEGER NOT NULL,
                    chunk_size INTEGER NOT NULL,
                    repetitions INTEGER NOT NULL,
                    random_seed INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    execution_time_sec REAL NOT NULL,
                    cpu_avg_pct REAL NOT NULL,
                    cpu_peak_pct REAL NOT NULL,
                    ram_avg_mb REAL NOT NULL,
                    ram_peak_mb REAL NOT NULL,
                    completed_tasks INTEGER NOT NULL,
                    failed_tasks INTEGER NOT NULL,
                    total_tasks INTEGER NOT NULL,
                    communication_overhead_sec REAL NOT NULL,
                    task_creation_overhead_sec REAL NOT NULL,
                    speedup REAL,
                    efficiency_pct REAL,
                    imbalance_pct REAL NOT NULL,
                    avg_worker_utilization_pct REAL NOT NULL,
                    config_json TEXT NOT NULL,
                    worker_metrics_json TEXT NOT NULL,
                    fault_recovery_json TEXT,
                    algorithm_metrics_json TEXT NOT NULL,
                    visualization_json TEXT,
                    repetition_times_json TEXT,
                    notes TEXT
                )
                """
            )
            conn.commit()
