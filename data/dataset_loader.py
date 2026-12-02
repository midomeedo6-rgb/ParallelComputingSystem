"""Dataset loading and strict validation for K-Means and Graph files."""
from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from data.dataset_generator import GraphData


class DatasetValidationError(ValueError):
    """Raised when an uploaded dataset fails structural or content validation."""


def load_kmeans_dataset(file_path: str, min_rows: int = 2) -> np.ndarray:
    """Load and validate a numeric dataset (.csv or .npy) for K-Means clustering."""
    if not file_path or not os.path.isfile(file_path):
        raise DatasetValidationError(f"Dataset file does not exist: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()
    try:
        if ext == ".npy":
            arr = np.load(file_path)
            if arr.ndim != 2:
                raise DatasetValidationError("NumPy dataset must be a 2D array (rows x features).")
        elif ext in (".csv", ".txt"):
            df = pd.read_csv(file_path)
            if df.empty:
                raise DatasetValidationError("CSV dataset is empty.")
            numeric_df = df.select_dtypes(include=[np.number])
            if numeric_df.shape[1] == 0:
                raise DatasetValidationError("CSV dataset contains no numeric feature columns.")
            if numeric_df.isna().any().any():
                raise DatasetValidationError("Dataset contains NaN or missing numeric values.")
            arr = numeric_df.to_numpy(dtype=np.float64)
        else:
            raise DatasetValidationError(f"Unsupported K-Means dataset format '{ext}'. Use .csv or .npy.")
    except DatasetValidationError:
        raise
    except Exception as exc:
        raise DatasetValidationError(f"Failed to parse K-Means dataset: {exc}") from exc

    if not np.isfinite(arr).all():
        raise DatasetValidationError("Dataset contains non-finite values (Inf or NaN).")
    if arr.shape[0] < min_rows:
        raise DatasetValidationError(f"Dataset must have at least {min_rows} rows (got {arr.shape[0]}).")
    if arr.shape[1] < 1:
        raise DatasetValidationError("Dataset must have at least 1 numeric feature column.")

    return np.ascontiguousarray(arr, dtype=np.float64)


def load_graph_dataset(file_path: str, directed: bool = True) -> GraphData:
    """Load and validate a graph edge list (.csv, .txt, .edgelist, or .json)."""
    if not file_path or not os.path.isfile(file_path):
        raise DatasetValidationError(f"Graph file does not exist: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()
    edges_raw: List[Tuple[int, int, float]] = []
    weighted = False

    try:
        if ext == ".json":
            with open(file_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            if not isinstance(payload, dict) or "edges" not in payload:
                raise DatasetValidationError("JSON graph must be an object containing an 'edges' list.")
            for item in payload["edges"]:
                if isinstance(item, dict):
                    u = item["source"]
                    v = item["target"]
                    w = float(item.get("weight", 1.0))
                    if "weight" in item:
                        weighted = True
                elif isinstance(item, (list, tuple)) and len(item) >= 2:
                    u, v = item[0], item[1]
                    w = float(item[2]) if len(item) >= 3 else 1.0
                    if len(item) >= 3:
                        weighted = True
                else:
                    raise DatasetValidationError("Invalid edge entry in JSON graph.")
                edges_raw.append((int(u), int(v), w))
        elif ext in (".csv", ".txt", ".edgelist"):
            if ext == ".csv":
                df = pd.read_csv(file_path)
            else:
                df = pd.read_csv(file_path, sep=r"[\s,]+", header=None, comment="#", engine="python")
            if df.empty or df.shape[1] < 2:
                raise DatasetValidationError("Graph edge list must have at least 2 columns (source, target).")
            cols = df.iloc[:, :3] if df.shape[1] >= 3 else df.iloc[:, :2]
            if cols.isna().any().any():
                raise DatasetValidationError("Graph edge list contains missing values.")
            if df.shape[1] >= 3:
                weighted = True
            for row in cols.itertuples(index=False, name=None):
                u = int(row[0])
                v = int(row[1])
                w = float(row[2]) if len(row) >= 3 else 1.0
                if w <= 0:
                    raise DatasetValidationError("Edge weights must be strictly positive.")
                edges_raw.append((u, v, w))
        else:
            raise DatasetValidationError(f"Unsupported graph format '{ext}'. Use .csv, .txt, .edgelist, or .json.")
    except DatasetValidationError:
        raise
    except Exception as exc:
        raise DatasetValidationError(f"Failed to parse graph file: {exc}") from exc

    if not edges_raw:
        raise DatasetValidationError("Graph dataset has 0 edges.")

    # Remap node IDs cleanly if non-contiguous, or preserve 0..max_id if contiguous
    unique_nodes = sorted({u for u, _, _ in edges_raw} | {v for _, v, _ in edges_raw})
    node_map: Dict[int, int] = {nid: idx for idx, nid in enumerate(unique_nodes)}
    num_nodes = len(unique_nodes)
    if num_nodes < 2:
        raise DatasetValidationError("Graph must contain at least 2 distinct nodes.")

    edges_arr = np.array([(node_map[u], node_map[v]) for u, v, _ in edges_raw], dtype=np.int32)
    weights_arr = np.array([w for _, _, w in edges_raw], dtype=np.float64)

    adj: List[List[Tuple[int, float]]] = [[] for _ in range(num_nodes)]
    in_adj: List[List[Tuple[int, float]]] = [[] for _ in range(num_nodes)]

    for i in range(len(edges_arr)):
        u = int(edges_arr[i, 0])
        v = int(edges_arr[i, 1])
        w = float(weights_arr[i])
        adj[u].append((v, w))
        in_adj[v].append((u, w))
        if not directed:
            adj[v].append((u, w))
            in_adj[u].append((v, w))

    return GraphData(
        num_nodes=num_nodes,
        directed=directed,
        weighted=weighted,
        edges=edges_arr,
        weights=weights_arr,
        adj=adj,
        in_adj=in_adj,
        density_label="Loaded",
    )
