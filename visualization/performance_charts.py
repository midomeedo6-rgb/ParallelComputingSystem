"""Matplotlib-based interactive chart widgets — updated with:
  • plot_scalability_workers()  — Speedup & Efficiency vs worker count
  • plot_monte_carlo_accuracy() — Std Error & VaR convergence vs sim count
  • plot_kmeans_quality()       — WCSS Elbow & Iterations vs K
  • All existing charts retained unchanged.
Non-overlapping labels, legends, and hover tooltips on all charts.
"""
from __future__ import annotations

from typing import Any, List, Optional, Tuple
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from core.models import ExecutionMode, ExperimentResult
from optimization.chunk_optimizer import ChunkBenchmarkRow
from optimization.load_balancer import LoadBalanceComparison


BG_CARD = "#12161E"
BG_AXES = "#080808"
TEXT_PRIMARY = "#F3F4F6"
TEXT_MUTED = "#9CA3AF"
GRID_COLOR = "#1E2533"

MODE_SHORT = {
    ExecutionMode.SEQUENTIAL.value: "Seq",
    ExecutionMode.MULTIPROCESSING.value: "MP",
    ExecutionMode.DASK.value: "Dask",
}

MODE_COLORS = {
    ExecutionMode.SEQUENTIAL.value: "#9CA3AF",
    ExecutionMode.MULTIPROCESSING.value: "#A855F7",
    ExecutionMode.DASK.value: "#00F2FF",
}


class PerformanceChartCanvas(FigureCanvasQTAgg):
    """Dual-theme Matplotlib canvas with clean spacing, zero label clipping, and interactive hover tooltips."""

    def __init__(self, width: float = 6.2, height: float = 4.0, dpi: int = 100) -> None:
        self._is_dark = True
        self.fig = Figure(figsize=(width, height), dpi=dpi, facecolor=BG_CARD)
        super().__init__(self.fig)
        self.setMinimumHeight(290)
        self._hover_targets: List[Tuple[Any, Any, str]] = []
        self._tooltip_ann: Optional[Any] = None
        self.fig.canvas.mpl_connect("motion_notify_event", self._on_hover)
        self._style_empty("Run or select experiments to render performance charts.")

    def set_theme(self, is_dark: bool) -> None:
        self._is_dark = is_dark
        self.fig.set_facecolor("#12161E" if is_dark else "#FFFFFF")
        self.draw_idle()

    def _palette(self):
        if self._is_dark:
            return "#12161E", "#080808", "#F3F4F6", "#9CA3AF", "#1E2533"
        return "#FFFFFF", "#F8FAFC", "#111827", "#6B7280", "#E5E7EB"

    def _reset_hover(self) -> None:
        self._hover_targets.clear()
        self._tooltip_ann = None

    def _style_ax(self, ax, title: str, xlabel: str = "", ylabel: str = "", title_pad: int = 14) -> None:
        bg_card, bg_axes, txt_p, txt_m, grid_c = self._palette()
        self.fig.set_facecolor(bg_card)
        ax.set_facecolor(bg_axes)
        ax.set_title(title, color=txt_p, fontsize=10, fontweight="bold", pad=title_pad)
        if xlabel:
            ax.set_xlabel(xlabel, color=txt_m, fontsize=8.5, labelpad=6)
        if ylabel:
            ax.set_ylabel(ylabel, color=txt_m, fontsize=8.5, labelpad=6)
        ax.tick_params(colors=txt_m, labelsize=8)
        for spine in ax.spines.values():
            spine.set_color(grid_c)
        ax.grid(True, linestyle="--", alpha=0.45, color=grid_c)

    def _style_empty(self, msg: str) -> None:
        self._reset_hover()
        bg_card, bg_axes, _txt_p, txt_m, grid_c = self._palette()
        self.fig.set_facecolor(bg_card)
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.set_facecolor(bg_axes)
        ax.text(0.5, 0.5, msg, color=txt_m, ha="center", va="center", fontsize=9.5, wrap=True)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(grid_c)
        self.draw_idle()

    @staticmethod
    def _short_label(e: ExperimentResult) -> str:
        m = MODE_SHORT.get(e.config.execution_mode.value, e.config.execution_mode.value[:4])
        return f"{m}\n#{e.experiment_id[:4]}"

    @staticmethod
    def _exp_tooltip(e: ExperimentResult, metric_line: str) -> str:
        c = e.config
        return (
            f"Run #{e.experiment_id} • {c.execution_mode.value}\n"
            f"Algo: {c.algorithm.value}\n"
            f"Size: {c.dataset_size:,} | Workers: {c.num_workers} | Chunk: {c.chunk_size:,}\n"
            f"{metric_line}"
        )

    def _on_hover(self, event) -> None:
        if event.inaxes is None or not self._hover_targets:
            if self._tooltip_ann is not None and self._tooltip_ann.get_visible():
                self._tooltip_ann.set_visible(False)
                self.draw_idle()
            return

        hit_text = None
        hit_xy = None
        hit_ax = None

        for ax, target, text in self._hover_targets:
            if ax != event.inaxes:
                continue
            if hasattr(target, "contains"):
                contains, _ = target.contains(event)
                if contains:
                    hit_ax = ax
                    hit_text = text
                    if hasattr(target, "get_x") and hasattr(target, "get_width"):
                        hit_xy = (target.get_x() + target.get_width() / 2.0, target.get_height())
                    else:
                        hit_xy = (event.xdata, event.ydata)
                    break

        if hit_text and hit_ax is not None and hit_xy is not None:
            if self._tooltip_ann is None or self._tooltip_ann.axes != hit_ax:
                if self._tooltip_ann is not None:
                    self._tooltip_ann.set_visible(False)
                bg = "#181D27" if self._is_dark else "#FFFFFF"
                fg = "#F3F4F6" if self._is_dark else "#111827"
                ec = "#00F2FF" if self._is_dark else "#0284C7"
                self._tooltip_ann = hit_ax.annotate(
                    hit_text,
                    xy=hit_xy,
                    xytext=(12, 12),
                    textcoords="offset points",
                    fontsize=7.8,
                    color=fg,
                    bbox=dict(boxstyle="round,pad=0.45", facecolor=bg, edgecolor=ec, lw=1.0, alpha=0.96),
                    zorder=20,
                )
            else:
                self._tooltip_ann.xy = hit_xy
                self._tooltip_ann.set_text(hit_text)
                self._tooltip_ann.set_visible(True)
            self.draw_idle()
        elif self._tooltip_ann is not None and self._tooltip_ann.get_visible():
            self._tooltip_ann.set_visible(False)
            self.draw_idle()

    # ─────────────────────────── Existing Charts ────────────────────────────

    def plot_execution_times(self, experiments: List[ExperimentResult]) -> None:
        if not experiments:
            self._style_empty("No experiments available for Execution Time comparison.")
            return
        self._reset_hover()
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        labels = [self._short_label(e) for e in experiments]
        vals = [e.execution_time_sec for e in experiments]
        colors = [MODE_COLORS.get(e.config.execution_mode.value, "#67C5E8") for e in experiments]

        bars = ax.bar(range(len(labels)), vals, color=colors, width=0.52)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels)
        vmax = max(vals) if vals else 1.0
        ax.set_ylim(0, vmax * 1.22 if vmax > 0 else 1.0)
        self._style_ax(ax, "Execution Time Comparison", ylabel="Time (seconds)")
        txt_c = "#F3F4F6" if self._is_dark else "#111827"
        for bar, v, e in zip(bars, vals, experiments):
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.3f}s", ha="center", va="bottom", color=txt_c, fontsize=8)
            self._hover_targets.append((ax, bar, self._exp_tooltip(e, f"Execution Time: {v:.4f} s")))
        self.fig.tight_layout(pad=1.3)
        self.draw_idle()

    def plot_speedup(self, experiments: List[ExperimentResult]) -> None:
        valid = [e for e in experiments if e.speedup is not None]
        if not valid:
            self._style_empty("Run a Sequential baseline first to compute Speedup (Ts / Tp).")
            return
        self._reset_hover()
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        labels = [self._short_label(e) for e in valid]
        vals = [float(e.speedup) for e in valid]
        colors = [MODE_COLORS.get(e.config.execution_mode.value, "#67C5E8") for e in valid]

        bars = ax.bar(range(len(labels)), vals, color=colors, width=0.52)
        ax.axhline(1.0, color="#F59E0B", linestyle="--", linewidth=1.2, label="Sequential Baseline (1.0x)")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels)
        vmax = max(max(vals), 1.0)
        ax.set_ylim(0, vmax * 1.28)
        self._style_ax(ax, "Parallel Speedup (Ts / Tp)", ylabel="Speedup (x)", title_pad=24)
        bg_card, _, txt_p, _, grid_c = self._palette()
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1, frameon=True,
                  facecolor=bg_card, edgecolor=grid_c, labelcolor=txt_p, fontsize=7.8)
        for bar, v, e in zip(bars, vals, valid):
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.2f}x", ha="center", va="bottom", color=txt_p, fontsize=8)
            self._hover_targets.append((ax, bar, self._exp_tooltip(e, f"Speedup: {v:.2f}x")))
        self.fig.tight_layout(pad=1.3)
        self.draw_idle()

    def plot_efficiency(self, experiments: List[ExperimentResult]) -> None:
        valid = [e for e in experiments if e.efficiency_pct is not None]
        if not valid:
            self._style_empty("Run a Sequential baseline first to compute Parallel Efficiency (S / P).")
            return
        self._reset_hover()
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        labels = [self._short_label(e) for e in valid]
        vals = [float(e.efficiency_pct) for e in valid]
        colors = [MODE_COLORS.get(e.config.execution_mode.value, "#67C5E8") for e in valid]

        bars = ax.bar(range(len(labels)), vals, color=colors, width=0.52)
        ax.axhline(100.0, color="#10B981", linestyle="--", linewidth=1.2, label="Ideal 100% Efficiency")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels)
        vmax = max(max(vals), 100.0)
        ax.set_ylim(0, vmax * 1.18)
        self._style_ax(ax, "Parallel Efficiency (Speedup / Workers)", ylabel="Efficiency (%)", title_pad=24)
        bg_card, _, txt_p, _, grid_c = self._palette()
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1, frameon=True,
                  facecolor=bg_card, edgecolor=grid_c, labelcolor=txt_p, fontsize=7.8)
        for bar, v, e in zip(bars, vals, valid):
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.1f}%", ha="center", va="bottom", color=txt_p, fontsize=8)
            self._hover_targets.append((ax, bar, self._exp_tooltip(e, f"Efficiency: {v:.1f}%")))
        self.fig.tight_layout(pad=1.3)
        self.draw_idle()

    def plot_memory(self, experiments: List[ExperimentResult]) -> None:
        if not experiments:
            self._style_empty("No experiments available for Memory Consumption chart.")
            return
        self._reset_hover()
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        x = np.arange(len(experiments))
        w = 0.36
        avg_ram = [e.ram_avg_mb for e in experiments]
        peak_ram = [e.ram_peak_mb for e in experiments]
        labels = [self._short_label(e) for e in experiments]

        b1 = ax.bar(x - w / 2, avg_ram, w, label="Avg RAM (MB)", color="#A855F7")
        b2 = ax.bar(x + w / 2, peak_ram, w, label="Peak RAM (MB)", color="#00F2FF")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        vmax = max(peak_ram) if peak_ram else 100.0
        ax.set_ylim(0, vmax * 1.24)
        self._style_ax(ax, "Memory Consumption Comparison", ylabel="RAM (MB)", title_pad=24)
        bg_card, _, txt_p, _, grid_c = self._palette()
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True,
                  facecolor=bg_card, edgecolor=grid_c, labelcolor=txt_p, fontsize=7.8)
        for bar, v, e in zip(b2, peak_ram, experiments):
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom", color=txt_p, fontsize=8)
            self._hover_targets.append((ax, bar, self._exp_tooltip(e, f"Peak RAM: {v:.1f} MB | Avg: {e.ram_avg_mb:.1f} MB")))
        for bar, v, e in zip(b1, avg_ram, experiments):
            self._hover_targets.append((ax, bar, self._exp_tooltip(e, f"Avg RAM: {v:.1f} MB | Peak: {e.ram_peak_mb:.1f} MB")))
        self.fig.tight_layout(pad=1.3)
        self.draw_idle()

    def plot_scalability(self, experiments: List[ExperimentResult]) -> None:
        """Dataset Size vs Execution Time (original scalability chart)."""
        if not experiments:
            self._style_empty("Run experiments with multiple dataset sizes to view Scalability.")
            return
        self._reset_hover()
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        by_mode = {}
        for e in experiments:
            by_mode.setdefault(e.config.execution_mode.value, []).append(
                (e.config.dataset_size, e.execution_time_sec)
            )

        for mode, pts in by_mode.items():
            pts_sorted = sorted(pts, key=lambda p: p[0])
            xs = [p[0] for p in pts_sorted]
            ys = [p[1] for p in pts_sorted]
            ax.plot(xs, ys, marker="o", linewidth=2.0, label=mode,
                    color=MODE_COLORS.get(mode, "#F59E0B"))

        self._style_ax(ax, "Scalability Analysis (Dataset Size vs Execution Time)",
                       xlabel="Dataset Size", ylabel="Execution Time (s)", title_pad=24)
        bg_card, _, txt_p, _, grid_c = self._palette()
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True,
                  facecolor=bg_card, edgecolor=grid_c, labelcolor=txt_p, fontsize=7.8)
        self.fig.tight_layout(pad=1.3)
        self.draw_idle()

    # ─────────────────── NEW: Scalability vs Workers ────────────────────────

    def plot_scalability_workers(
        self,
        worker_counts: List[int],
        speedups: List[float],
        efficiencies: List[float],
        dataset_size: int = 0,
    ) -> None:
        """
        Plot Speedup and Efficiency vs number of workers.
        Call after running experiments/scalability_experiments.py or the
        'Worker Scalability Sweep' button in Performance Comparison.
        """
        if not worker_counts or not speedups:
            self._style_empty("Run the Worker Scalability Sweep (1, 2, 4, 8 workers) first.")
            return
        self._reset_hover()
        self.fig.clear()
        ax1 = self.fig.add_subplot(121)
        ax2 = self.fig.add_subplot(122)
        bg_card, _, txt_p, _, grid_c = self._palette()

        # Speedup
        ax1.plot(worker_counts, speedups, marker="o", color="#A855F7",
                 linewidth=2.2, label="Measured Speedup")
        ax1.plot(worker_counts, worker_counts, linestyle="--", color="#34D399",
                 linewidth=1.4, label="Ideal Linear")
        ax1.set_xticks(worker_counts)
        self._style_ax(ax1, "Speedup vs Workers", xlabel="Workers", ylabel="Speedup (T₁/Tₚ)", title_pad=22)
        ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1, frameon=True,
                   facecolor=bg_card, edgecolor=grid_c, labelcolor=txt_p, fontsize=7.5)
        for w, s in zip(worker_counts, speedups):
            ax1.annotate(f"{s:.2f}×", (w, s), textcoords="offset points",
                         xytext=(4, 6), color="#67C5E8", fontsize=8)

        # Efficiency
        ax2.plot(worker_counts, efficiencies, marker="s", color="#67C5E8",
                 linewidth=2.2, label="Parallel Efficiency")
        ax2.axhline(100.0, linestyle="--", color="#34D399", linewidth=1.4, label="Ideal 100%")
        ax2.set_ylim(0, 115)
        ax2.set_xticks(worker_counts)
        self._style_ax(ax2, "Efficiency vs Workers", xlabel="Workers", ylabel="Efficiency (%)", title_pad=22)
        ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1, frameon=True,
                   facecolor=bg_card, edgecolor=grid_c, labelcolor=txt_p, fontsize=7.5)
        for w, e in zip(worker_counts, efficiencies):
            ax2.annotate(f"{e:.1f}%", (w, e), textcoords="offset points",
                         xytext=(4, 6), color="#A855F7", fontsize=8)

        size_str = f"  |  Dataset: {dataset_size:,} pts" if dataset_size > 0 else ""
        self.fig.suptitle(f"Worker Scalability Sweep{size_str}", color=txt_p,
                          fontsize=10, fontweight="bold", y=1.01)
        self.fig.tight_layout(pad=1.3)
        self.draw_idle()

    # ─────────────────── NEW: Monte Carlo Accuracy ──────────────────────────

    def plot_monte_carlo_accuracy(
        self,
        sim_counts: List[int],
        std_errors: List[float],
        var_amounts: List[float],
        exec_times: List[float],
    ) -> None:
        """
        Plot Std Error & VaR convergence as number of simulations grows.
        Call after running experiments/monte_carlo_accuracy.py or the
        'MC Accuracy Sweep' button in Performance Comparison.
        """
        if not sim_counts:
            self._style_empty("Run the Monte Carlo Accuracy Sweep (100k, 1M, 10M) first.")
            return
        self._reset_hover()
        self.fig.clear()
        bg_card, _, txt_p, _, grid_c = self._palette()

        ax1 = self.fig.add_subplot(131)
        ax2 = self.fig.add_subplot(132)
        ax3 = self.fig.add_subplot(133)

        labels = []
        for n in sim_counts:
            if n < 1_000_000:
                labels.append(f"{n//1000}k")
            else:
                labels.append(f"{n//1_000_000}M")

        # Std Error
        ax1.plot(labels, std_errors, marker="o", color="#A855F7", linewidth=2.2)
        self._style_ax(ax1, "Std Error vs Simulations",
                       xlabel="# Simulations", ylabel="Std Error (%)", title_pad=14)
        for x, y in zip(labels, std_errors):
            ax1.annotate(f"{y:.5f}", (x, y), textcoords="offset points",
                         xytext=(4, 5), color="#67C5E8", fontsize=7.5)

        # VaR convergence
        ax2.plot(labels, var_amounts, marker="s", color="#FBBF24", linewidth=2.2)
        self._style_ax(ax2, "VaR(95%) vs Simulations",
                       xlabel="# Simulations", ylabel="VaR Amount ($)", title_pad=14)
        for x, y in zip(labels, var_amounts):
            ax2.annotate(f"${y:,.0f}", (x, y), textcoords="offset points",
                         xytext=(4, 5), color="#FBBF24", fontsize=7.5)

        # Execution time
        colors_ = ["#F87171", "#A855F7", "#67C5E8"][:len(labels)]
        bars = ax3.bar(labels, exec_times, color=colors_, width=0.5)
        self._style_ax(ax3, "Exec Time vs Simulations",
                       xlabel="# Simulations", ylabel="Time (s)", title_pad=14)
        for bar, v in zip(bars, exec_times):
            ax3.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.2f}s",
                     ha="center", va="bottom", color=txt_p, fontsize=8)

        self.fig.suptitle("Monte Carlo Accuracy vs Simulation Count",
                          color=txt_p, fontsize=10, fontweight="bold", y=1.02)
        self.fig.tight_layout(pad=1.3)
        self.draw_idle()

    # ─────────────────── NEW: K-Means Quality ───────────────────────────────

    def plot_kmeans_quality(
        self,
        k_values: List[int],
        wcss_list: List[float],
        iterations_list: List[int],
    ) -> None:
        """
        Plot Elbow Curve (WCSS vs K) and Iterations vs K.
        Call after running experiments/kmeans_quality.py or the
        'K-Means Quality Sweep' button in Performance Comparison.
        """
        if not k_values:
            self._style_empty("Run the K-Means Quality Sweep first.")
            return
        self._reset_hover()
        self.fig.clear()
        bg_card, _, txt_p, _, grid_c = self._palette()

        ax1 = self.fig.add_subplot(121)
        ax2 = self.fig.add_subplot(122)

        # Elbow (WCSS vs K)
        ax1.plot(k_values, wcss_list, marker="o", color="#A855F7", linewidth=2.2, label="WCSS")
        self._style_ax(ax1, "Elbow Curve – WCSS vs K",
                       xlabel="Number of Clusters (K)", ylabel="WCSS (Inertia)", title_pad=22)
        ax1.set_xticks(k_values)
        ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1, frameon=True,
                   facecolor=bg_card, edgecolor=grid_c, labelcolor=txt_p, fontsize=7.5)
        for k, w in zip(k_values, wcss_list):
            ax1.annotate(f"{w:.0f}", (k, w), textcoords="offset points",
                         xytext=(4, 5), color="#67C5E8", fontsize=7.5)

        # Iterations vs K
        ax2.bar(range(len(k_values)), iterations_list, color="#34D399", width=0.55)
        ax2.set_xticks(range(len(k_values)))
        ax2.set_xticklabels([str(k) for k in k_values])
        self._style_ax(ax2, "Iterations to Convergence vs K",
                       xlabel="Number of Clusters (K)", ylabel="Iterations", title_pad=22)
        for idx, v in enumerate(iterations_list):
            ax2.text(idx, v + 0.2, str(v), ha="center", color=txt_p, fontsize=9)

        self.fig.suptitle("K-Means Clustering Quality Analysis",
                          color=txt_p, fontsize=10, fontweight="bold", y=1.02)
        self.fig.tight_layout(pad=1.3)
        self.draw_idle()

    # ─────────────────── Existing Charts (unchanged) ────────────────────────

    def plot_worker_utilization(self, experiment: Optional[ExperimentResult]) -> None:
        if not experiment or not experiment.worker_metrics:
            self._style_empty("Select a completed experiment to inspect per-worker utilization.")
            return
        self._reset_hover()
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        wms = experiment.worker_metrics
        names = [w.worker_id.replace("MP-Worker-", "MP-W").replace("Dask-Worker-", "Dask-W") for w in wms]
        exec_t = [w.execution_time_sec for w in wms]
        idle_t = [w.idle_time_sec for w in wms]
        x = np.arange(len(names))

        b_act = ax.bar(x, exec_t, label="Active Compute (s)", color="#10B981", width=0.52)
        b_idl = ax.bar(x, idle_t, bottom=exec_t, label="Idle / Wait (s)", color="#4B5563", width=0.52)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=12, ha="right")
        vmax = max((e + i for e, i in zip(exec_t, idle_t)), default=1.0)
        ax.set_ylim(0, vmax * 1.24 if vmax > 0 else 1.0)
        self._style_ax(
            ax,
            f"Worker Utilization ({MODE_SHORT.get(experiment.config.execution_mode.value, 'Run')} | "
            f"Imbalance: {experiment.imbalance_pct:.1f}%)",
            ylabel="Time (seconds)", title_pad=24,
        )
        bg_card, _, txt_p, _, grid_c = self._palette()
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True,
                  facecolor=bg_card, edgecolor=grid_c, labelcolor=txt_p, fontsize=7.8)
        for idx, (bar, w) in enumerate(zip(b_act, wms)):
            ax.text(idx, exec_t[idx] + idle_t[idx], f"{w.utilization_pct:.0f}%",
                    ha="center", va="bottom", color=txt_p, fontsize=8)
            self._hover_targets.append(
                (ax, bar, f"{w.worker_id} (PID {w.pid})\nCompute: {w.execution_time_sec:.3f}s | "
                          f"Util: {w.utilization_pct:.1f}%")
            )
        self.fig.tight_layout(pad=1.3)
        self.draw_idle()

    def plot_task_distribution_and_overhead(self, experiments: List[ExperimentResult]) -> None:
        if not experiments:
            self._style_empty("Run experiments to inspect Task & Communication Overhead.")
            return
        self._reset_hover()
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        labels = [f"{MODE_SHORT.get(e.config.execution_mode.value, 'Run')}\n(C={e.config.chunk_size:,})"
                  for e in experiments]
        create_ov = [e.task_creation_overhead_sec for e in experiments]
        comm_ov   = [e.communication_overhead_sec for e in experiments]
        compute_t = [max(0.0, e.execution_time_sec - e.task_creation_overhead_sec - e.communication_overhead_sec)
                     for e in experiments]
        x = np.arange(len(labels))

        ax.bar(x, compute_t, label="Parallel Compute (s)", color="#00F2FF", width=0.5)
        ax.bar(x, create_ov, bottom=compute_t, label="Task Creation (s)", color="#F59E0B", width=0.5)
        bottom2 = [c + cr for c, cr in zip(compute_t, create_ov)]
        ax.bar(x, comm_ov, bottom=bottom2, label="Comm / Sync Overhead (s) [estimated]", color="#A855F7", width=0.5)

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        self._style_ax(ax, "Task Execution & Communication Overhead Breakdown\n"
                           "(Note: Comm overhead = wall_time − compute − creation; estimated)",
                       ylabel="Time (seconds)", title_pad=24)
        bg_card, _, txt_p, _, grid_c = self._palette()
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True,
                  facecolor=bg_card, edgecolor=grid_c, labelcolor=txt_p, fontsize=7.8)
        self.fig.tight_layout(pad=1.3)
        self.draw_idle()

    def plot_load_balancing_comparison(self, cmp: Optional[LoadBalanceComparison]) -> None:
        if cmp is None:
            self._style_empty("Run the Load Balancing Before/After benchmark to see optimization results.")
            return
        self._reset_hover()
        self.fig.clear()
        ax1 = self.fig.add_subplot(121)
        ax2 = self.fig.add_subplot(122)
        bg_card, _, txt_p, _, grid_c = self._palette()

        b_times = [w.execution_time_sec for w in cmp.before_workers]
        a_times = [w.execution_time_sec for w in cmp.after_workers]
        n = max(len(b_times), len(a_times))
        b_pad = b_times + [0.0] * (n - len(b_times))
        a_pad = a_times + [0.0] * (n - len(a_times))
        x = np.arange(n)
        w = 0.36
        ax1.bar(x - w / 2, b_pad, w, label="Before (Static)", color="#EF4444")
        ax1.bar(x + w / 2, a_pad, w, label="After (Balanced)", color="#10B981")
        ax1.set_xticks(x)
        ax1.set_xticklabels([f"W{i + 1}" for i in range(n)])
        self._style_ax(ax1, "Per-Worker Time (Before vs After)", ylabel="Worker Time (s)", title_pad=22)
        ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True,
                   facecolor=bg_card, edgecolor=grid_c, labelcolor=txt_p, fontsize=7.5)

        metrics_lbl = ["Imbalance (%)", "Wall Time (s x10)", "Avg Util (%)"]
        before_vals = [cmp.before_imbalance_pct, cmp.before_time_sec * 10.0, cmp.before_utilization_pct]
        after_vals  = [cmp.after_imbalance_pct,  cmp.after_time_sec  * 10.0, cmp.after_utilization_pct]
        x2 = np.arange(len(metrics_lbl))
        ax2.bar(x2 - w / 2, before_vals, w, label="Before", color="#F59E0B")
        ax2.bar(x2 + w / 2, after_vals,  w, label="After",  color="#00F2FF")
        ax2.set_xticks(x2)
        ax2.set_xticklabels(metrics_lbl)
        self._style_ax(ax2, f"Optimization Impact ({cmp.improvement_pct:.1f}%)", title_pad=22)
        ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True,
                   facecolor=bg_card, edgecolor=grid_c, labelcolor=txt_p, fontsize=7.5)

        self.fig.tight_layout(pad=1.3)
        self.draw_idle()

    def plot_chunk_optimization(self, rows: List[ChunkBenchmarkRow]) -> None:
        if not rows:
            self._style_empty("Run the Chunk-Size Sweep (100, 1000, 10000, 50000) to plot results.")
            return
        self._reset_hover()
        self.fig.clear()
        ax1 = self.fig.add_subplot(121)
        ax2 = self.fig.add_subplot(122)
        bg_card, _, txt_p, _, grid_c = self._palette()

        labels    = [f"{r.chunk_size:,}" for r in rows]
        x         = np.arange(len(labels))
        times     = [r.execution_time_sec for r in rows]
        create_ov = [r.task_creation_overhead_sec for r in rows]
        comm_ov   = [r.communication_overhead_sec for r in rows]
        util      = [r.worker_utilization_pct for r in rows]

        ax1.plot(x, times,     marker="o", color="#00F2FF", linewidth=2.2, label="Total Time (s)")
        ax1.plot(x, create_ov, marker="s", color="#F59E0B", linewidth=1.6, label="Creation (s)")
        ax1.plot(x, comm_ov,   marker="^", color="#A855F7", linewidth=1.6, label="Comm (s)")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels)
        self._style_ax(ax1, "Chunk Size vs Time & Overhead", xlabel="Chunk Size", ylabel="Seconds", title_pad=22)
        ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True,
                   facecolor=bg_card, edgecolor=grid_c, labelcolor=txt_p, fontsize=7.2)

        ax2.bar(x, util, color="#10B981", width=0.5)
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels)
        ax2.set_ylim(0, 115)
        self._style_ax(ax2, "Chunk Size vs Worker Utilization",
                       xlabel="Chunk Size", ylabel="Utilization (%)")
        for idx, v in enumerate(util):
            ax2.text(idx, v, f"{v:.1f}%", ha="center", va="bottom", color=txt_p, fontsize=8)

        self.fig.tight_layout(pad=1.3)
        self.draw_idle()
