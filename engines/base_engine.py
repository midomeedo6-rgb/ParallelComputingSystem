"""Abstract base engine interface and shared task-building helpers."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

from core.models import ExperimentConfig, ExperimentResult, ProgressSnapshot
from data.dataset_generator import GraphData


ProgressCallback = Callable[[ProgressSnapshot], None]
CancelCheck = Callable[[], bool]


class BaseExecutionEngine(ABC):
    """Common interface implemented by Sequential, Multiprocessing, and Dask engines."""

    @abstractmethod
    def run(
        self,
        config: ExperimentConfig,
        dataset: Any,
        progress_cb: Optional[ProgressCallback] = None,
        cancel_check: Optional[CancelCheck] = None,
    ) -> ExperimentResult:
        """Execute the configured algorithm and return a full ExperimentResult."""


def split_array_chunks(arr: np.ndarray, chunk_size: int) -> List[np.ndarray]:
    """Split a NumPy array into contiguous views of size at most `chunk_size`."""
    n = arr.shape[0]
    c = max(1, chunk_size)
    return [arr[i : min(n, i + c)] for i in range(0, n, c)]


def split_counts(total: int, chunk_size: int) -> List[int]:
    """Split an integer count `total` into chunk counts of at most `chunk_size`."""
    c = max(1, chunk_size)
    counts: List[int] = []
    rem = total
    while rem > 0:
        take = min(rem, c)
        counts.append(take)
        rem -= take
    return counts


def split_node_ranges(num_nodes: int, chunk_size: int) -> List[Tuple[int, int]]:
    """Split node indices [0, num_nodes) into (start, end) ranges."""
    c = max(1, chunk_size)
    return [(i, min(num_nodes, i + c)) for i in range(0, num_nodes, c)]


def build_graph_sources(graph: GraphData, config: ExperimentConfig) -> List[int]:
    n = graph.num_nodes
    cnt = max(1, config.num_source_nodes)
    step = max(1, n // cnt)
    return [(config.source_node + i * step) % n for i in range(cnt)]


def build_graph_pairs(graph: GraphData, config: ExperimentConfig) -> List[Tuple[int, int]]:
    n = graph.num_nodes
    cnt = max(1, config.num_source_nodes)
    pairs = [((config.source_node + i) % n, (config.target_node + i * 7) % n) for i in range(cnt)]
    pairs[0] = (config.source_node % n, config.target_node % n)
    return pairs
