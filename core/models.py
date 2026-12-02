"""Core domain models and configuration schemas for the Parallel & Distributed Computing System."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
import uuid


class AlgorithmType(str, Enum):
    KMEANS = "K-Means Clustering"
    GRAPH = "Graph Processing"
    MONTE_CARLO = "Monte Carlo Simulation"


class GraphSubAlgorithm(str, Enum):
    BFS = "Breadth-First Search (BFS)"
    SHORTEST_PATH_UNWEIGHTED = "Shortest Path (Unweighted BFS)"
    SHORTEST_PATH_DIJKSTRA = "Shortest Path (Weighted Dijkstra)"
    PAGERANK = "PageRank"
    DEGREE_CENTRALITY = "Degree Centrality"


class ExecutionMode(str, Enum):
    SEQUENTIAL = "Sequential"
    MULTIPROCESSING = "Multiprocessing"
    DASK = "Dask Distributed"


class SchedulingStrategy(str, Enum):
    STATIC = "Static Scheduling"
    DYNAMIC = "Dynamic Scheduling"
    LOAD_BALANCED = "Load-Balanced (Work Stealing)"


@dataclass
class ExperimentConfig:
    """Configuration for a single computational experiment run."""
    algorithm: AlgorithmType = AlgorithmType.KMEANS
    execution_mode: ExecutionMode = ExecutionMode.SEQUENTIAL
    dataset_size: int = 10_000
    num_workers: int = 4
    chunk_size: int = 1_000
    repetitions: int = 1
    random_seed: int = 42
    scheduling_strategy: SchedulingStrategy = SchedulingStrategy.STATIC
    simulate_worker_failure: bool = False
    failure_delay_tasks: int = 2
    dataset_path: Optional[str] = None
    experiment_name: str = ""

    # K-Means parameters
    num_clusters: int = 5
    num_features: int = 4
    max_iterations: int = 25
    tolerance: float = 1e-4

    # Graph parameters
    graph_sub_algorithm: GraphSubAlgorithm = GraphSubAlgorithm.PAGERANK
    graph_density: str = "Medium"  # Sparse, Medium, Dense
    graph_directed: bool = True
    graph_weighted: bool = False
    source_node: int = 0
    target_node: int = 10
    num_source_nodes: int = 8
    damping_factor: float = 0.85

    # Monte Carlo parameters
    initial_portfolio: float = 100_000.0
    expected_return: float = 0.08
    volatility: float = 0.20
    confidence_level: float = 0.95
    time_horizon_years: float = 1.0

    # Extra tag for benchmark grouping
    benchmark_group: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.algorithm, AlgorithmType):
            self.algorithm = AlgorithmType(self.algorithm)
        if not isinstance(self.execution_mode, ExecutionMode):
            self.execution_mode = ExecutionMode(self.execution_mode)
        if not isinstance(self.scheduling_strategy, SchedulingStrategy):
            self.scheduling_strategy = SchedulingStrategy(self.scheduling_strategy)
        if not isinstance(self.graph_sub_algorithm, GraphSubAlgorithm):
            self.graph_sub_algorithm = GraphSubAlgorithm(self.graph_sub_algorithm)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["algorithm"] = self.algorithm.value
        d["execution_mode"] = self.execution_mode.value
        d["scheduling_strategy"] = self.scheduling_strategy.value
        d["graph_sub_algorithm"] = self.graph_sub_algorithm.value
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentConfig":
        d = dict(data)
        if isinstance(d.get("algorithm"), str):
            d["algorithm"] = AlgorithmType(d["algorithm"])
        if isinstance(d.get("execution_mode"), str):
            d["execution_mode"] = ExecutionMode(d["execution_mode"])
        if isinstance(d.get("scheduling_strategy"), str):
            d["scheduling_strategy"] = SchedulingStrategy(d["scheduling_strategy"])
        if isinstance(d.get("graph_sub_algorithm"), str):
            d["graph_sub_algorithm"] = GraphSubAlgorithm(d["graph_sub_algorithm"])
        return cls(**d)


@dataclass
class WorkerMetric:
    """Performance and execution statistics for an individual worker."""
    worker_id: str
    pid: int = 0
    tasks_completed: int = 0
    tasks_failed: int = 0
    execution_time_sec: float = 0.0
    idle_time_sec: float = 0.0
    utilization_pct: float = 0.0
    items_processed: int = 0
    status: str = "Finished"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FaultRecoveryInfo:
    """Details of simulated or real worker failure and recovery during Dask execution."""
    failure_simulated: bool = False
    failed_worker_name: str = ""
    failure_time_sec: float = 0.0
    failure_timestamp: str = ""
    affected_tasks: int = 0
    recovered_tasks: int = 0
    lost_tasks: int = 0
    computation_completed: bool = True
    recovery_notes: str = ""
    recovery_limitations: str = (
        "Dask automatically reschedules pure tasks whose input data/futures remain "
        "accessible on surviving workers or the client; stateful in-worker mutations "
        "or lost un-replicated intermediate objects require client re-submission."
    )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ProgressSnapshot:
    """Live telemetry snapshot emitted to the GUI during execution."""
    progress_pct: float = 0.0
    execution_mode: str = ""
    active_workers: int = 0
    completed_tasks: int = 0
    failed_tasks: int = 0
    total_tasks: int = 0
    cpu_usage_pct: float = 0.0
    ram_usage_mb: float = 0.0
    ram_usage_pct: float = 0.0
    elapsed_time_sec: float = 0.0
    status_message: str = "Idle"
    worker_metrics: List[WorkerMetric] = field(default_factory=list)
    fault_event: Optional[str] = None


@dataclass
class ExperimentResult:
    """Complete result record for a finished experiment."""
    experiment_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    config: ExperimentConfig = field(default_factory=ExperimentConfig)
    status: str = "Completed"  # Completed, Stopped, Failed
    execution_time_sec: float = 0.0
    repetition_times: List[float] = field(default_factory=list)
    cpu_avg_pct: float = 0.0
    cpu_peak_pct: float = 0.0
    ram_avg_mb: float = 0.0
    ram_peak_mb: float = 0.0
    completed_tasks: int = 0
    failed_tasks: int = 0
    total_tasks: int = 0
    communication_overhead_sec: float = 0.0
    task_creation_overhead_sec: float = 0.0
    speedup: Optional[float] = None
    efficiency_pct: Optional[float] = None
    imbalance_pct: float = 0.0
    avg_worker_utilization_pct: float = 0.0
    worker_metrics: List[WorkerMetric] = field(default_factory=list)
    fault_recovery: Optional[FaultRecoveryInfo] = None
    algorithm_metrics: Dict[str, Any] = field(default_factory=dict)
    visualization_payload: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "timestamp": self.timestamp,
            "config": self.config.to_dict(),
            "status": self.status,
            "execution_time_sec": self.execution_time_sec,
            "repetition_times": self.repetition_times,
            "cpu_avg_pct": self.cpu_avg_pct,
            "cpu_peak_pct": self.cpu_peak_pct,
            "ram_avg_mb": self.ram_avg_mb,
            "ram_peak_mb": self.ram_peak_mb,
            "completed_tasks": self.completed_tasks,
            "failed_tasks": self.failed_tasks,
            "total_tasks": self.total_tasks,
            "communication_overhead_sec": self.communication_overhead_sec,
            "task_creation_overhead_sec": self.task_creation_overhead_sec,
            "speedup": self.speedup,
            "efficiency_pct": self.efficiency_pct,
            "imbalance_pct": self.imbalance_pct,
            "avg_worker_utilization_pct": self.avg_worker_utilization_pct,
            "worker_metrics": [w.to_dict() for w in self.worker_metrics],
            "fault_recovery": self.fault_recovery.to_dict() if self.fault_recovery else None,
            "algorithm_metrics": self.algorithm_metrics,
            "notes": self.notes,
        }
