"""Matplotlib canvas for algorithm-specific result visualization (K-Means, Graph, Monte Carlo)."""
from __future__ import annotations

import math
from typing import Any, Dict, List
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure


BG_CARD = "#111827"
BG_AXES = "#0f172a"
TEXT_PRIMARY = "#f8fafc"
TEXT_MUTED = "#94a3b8"


class AlgorithmOutputCanvas(FigureCanvasQTAgg):
    """Renders domain visualizations for K-Means clusters, Graph topologies/paths, and Monte Carlo P&L."""

    def __init__(self, width: float = 5.8, height: float = 4.0, dpi: int = 100) -> None:
        self._is_dark = True
        self.fig = Figure(figsize=(width, height), dpi=dpi, facecolor=BG_CARD)
        super().__init__(self.fig)
        self.render_empty("Execute an experiment to visualize its algorithm output.")

    def set_theme(self, is_dark: bool) -> None:
        self._is_dark = is_dark
        self.fig.set_facecolor("#12141b" if is_dark else "#ffffff")
        self.draw_idle()

    def render_empty(self, msg: str) -> None:
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.set_facecolor(BG_AXES)
        ax.text(0.5, 0.5, msg, color=TEXT_MUTED, ha="center", va="center", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#334155")
        self.draw_idle()

    def render_payload(self, payload: Dict[str, Any], extra_metrics: Dict[str, Any] | None = None) -> None:
        if not payload:
            self.render_empty("No visualization payload recorded for this experiment.")
            return
        ptype = payload.get("type", "")
        if ptype == "kmeans":
            self._render_kmeans(payload, extra_metrics or {})
        elif ptype == "graph":
            self._render_graph(payload)
        elif ptype == "monte_carlo":
            self._render_monte_carlo(payload)
        else:
            self.render_empty("Unsupported visualization payload.")

    def _render_kmeans(self, p: Dict[str, Any], metrics: Dict[str, Any]) -> None:
        self.fig.clear()
        wcss_hist = metrics.get("wcss_history", [])
        if wcss_hist:
            ax1 = self.fig.add_subplot(121)
            ax2 = self.fig.add_subplot(122)
        else:
            ax1 = self.fig.add_subplot(111)
            ax2 = None

        ax1.set_facecolor(BG_AXES)
        xs = np.array(p.get("points_x", []))
        ys = np.array(p.get("points_y", []))
        labels = np.array(p.get("labels", []))
        cx = np.array(p.get("centroids_x", []))
        cy = np.array(p.get("centroids_y", []))

        if len(xs) > 0:
            ax1.scatter(xs, ys, c=labels, cmap="tab10", s=10, alpha=0.65)
            ax1.scatter(cx, cy, c="#ffffff", marker="*", s=160, edgecolor="#0f172a", linewidth=1.0, label="Centroids")
        ax1.set_title("K-Means Cluster Assignments (2D Sample)", color=TEXT_PRIMARY, fontsize=10, fontweight="bold")
        ax1.tick_params(colors=TEXT_MUTED, labelsize=8)
        for s in ax1.spines.values():
            s.set_color("#334155")
        ax1.legend(facecolor=BG_CARD, edgecolor="#334155", labelcolor=TEXT_PRIMARY, fontsize=8)

        if ax2 is not None:
            ax2.set_facecolor(BG_AXES)
            ax2.plot(range(1, len(wcss_hist) + 1), wcss_hist, marker="o", color="#10b981", linewidth=2.0)
            ax2.set_title("WCSS Convergence Curve", color=TEXT_PRIMARY, fontsize=10, fontweight="bold")
            ax2.set_xlabel("Iteration", color=TEXT_MUTED, fontsize=8.5)
            ax2.set_ylabel("WCSS", color=TEXT_MUTED, fontsize=8.5)
            ax2.tick_params(colors=TEXT_MUTED, labelsize=8)
            ax2.grid(True, linestyle="--", alpha=0.35, color="#475569")
            for s in ax2.spines.values():
                s.set_color("#334155")

        self.fig.tight_layout()
        self.draw_idle()

    def _render_graph(self, p: Dict[str, Any]) -> None:
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.set_facecolor(BG_AXES)

        n = max(2, int(p.get("num_nodes_vis", 30)))
        edges: List[List[int]] = p.get("edges", [])
        scores: List[float] = p.get("node_scores", [1.0] * n)
        highlight: List[int] = p.get("highlight_path", [])
        highlight_edges = set(zip(highlight[:-1], highlight[1:])) | set(zip(highlight[1:], highlight[:-1]))

        # Deterministic multi-ring layout for clean visual readability
        angles = np.linspace(0, 2 * math.pi, n, endpoint=False)
        radii = 0.65 + 0.35 * ((np.arange(n) % 3) / 2.0)
        pos_x = radii * np.cos(angles)
        pos_y = radii * np.sin(angles)

        for u, v in edges:
            if u < n and v < n:
                is_hi = (u, v) in highlight_edges
                ax.plot(
                    [pos_x[u], pos_x[v]],
                    [pos_y[u], pos_y[v]],
                    color="#f59e0b" if is_hi else "#334155",
                    linewidth=1.9 if is_hi else 0.55,
                    alpha=0.95 if is_hi else 0.45,
                    zorder=2 if is_hi else 1,
                )

        sc_arr = np.array(scores[:n], dtype=np.float64)
        max_sc = float(np.max(sc_arr)) if len(sc_arr) > 0 and np.max(sc_arr) > 0 else 1.0
        sizes = 35.0 + 180.0 * (sc_arr / max_sc)
        hi_set = {x for x in highlight if x < n}
        node_colors = ["#f59e0b" if i in hi_set else sc_arr[i] / max_sc for i in range(n)]

        # Plot regular nodes and highlighted nodes cleanly
        reg_idx = [i for i in range(n) if i not in hi_set]
        if reg_idx:
            ax.scatter(
                pos_x[reg_idx],
                pos_y[reg_idx],
                s=sizes[reg_idx],
                c=sc_arr[reg_idx],
                cmap="cool",
                edgecolors="#0f172a",
                linewidths=0.6,
                zorder=3,
            )
        if hi_set:
            hi_idx = sorted(hi_set)
            ax.scatter(
                pos_x[hi_idx],
                pos_y[hi_idx],
                s=sizes[hi_idx] * 1.25,
                c="#f59e0b",
                edgecolors="#ffffff",
                linewidths=1.0,
                zorder=4,
                label="Traversed / Highlighted Path",
            )
            ax.legend(facecolor=BG_CARD, edgecolor="#334155", labelcolor=TEXT_PRIMARY, fontsize=8)

        ax.set_title(
            f"Graph Sample ({n} of {p.get('total_nodes', n):,} nodes) | {p.get('metric_label', 'Score')}",
            color=TEXT_PRIMARY,
            fontsize=10,
            fontweight="bold",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#334155")
        self.fig.tight_layout()
        self.draw_idle()

    def _render_monte_carlo(self, p: Dict[str, Any]) -> None:
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.set_facecolor(BG_AXES)

        counts = np.array(p.get("hist_counts", []), dtype=np.float64)
        edges = np.array(p.get("hist_edges", []), dtype=np.float64)
        var_thresh = float(p.get("var_threshold_pnl", 0.0))
        avg_pnl = float(p.get("avg_pnl", 0.0))

        if len(counts) > 0 and len(edges) == len(counts) + 1:
            centers = 0.5 * (edges[:-1] + edges[1:])
            widths = np.diff(edges)
            bar_colors = ["#ef4444" if c <= var_thresh else ("#f97316" if c < 0 else "#10b981") for c in centers]
            ax.bar(centers, counts, width=widths * 0.92, color=bar_colors, alpha=0.85)
            ax.axvline(var_thresh, color="#f43f5e", linestyle="--", linewidth=1.8, label=f"VaR Threshold: {var_thresh:,.0f}")
            ax.axvline(avg_pnl, color="#38bdf8", linestyle="-", linewidth=1.8, label=f"Mean P&L: {avg_pnl:,.0f}")
            ax.axvline(0.0, color="#94a3b8", linestyle=":", linewidth=1.2)

        ax.set_title("Monte Carlo Portfolio P&L Distribution & VaR Tail", color=TEXT_PRIMARY, fontsize=10, fontweight="bold")
        ax.set_xlabel("Portfolio Profit / Loss ($)", color=TEXT_MUTED, fontsize=8.5)
        ax.set_ylabel("Sample Density", color=TEXT_MUTED, fontsize=8.5)
        ax.tick_params(colors=TEXT_MUTED, labelsize=8)
        ax.grid(True, linestyle="--", alpha=0.35, color="#475569")
        for s in ax.spines.values():
            s.set_color("#334155")
        ax.legend(facecolor=BG_CARD, edgecolor="#334155", labelcolor=TEXT_PRIMARY, fontsize=8)
        self.fig.tight_layout()
        self.draw_idle()
