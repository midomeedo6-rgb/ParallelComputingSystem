"""Screen 7: Smart Experiment Insights — automated benchmark analysis, overhead detection, and recommendations."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.models import ExecutionMode, ExperimentResult
from gui.styles import StatCard
from gui.widgets import EmptyStateWidget
from monitoring.experiment_insights import (
    ExperimentInsightsReport,
    analyze_experiment_group,
    format_group_label,
    group_comparable_experiments,
    make_group_key,
)


MODE_COLORS = {
    ExecutionMode.SEQUENTIAL.value: "#9CA3AF",
    ExecutionMode.MULTIPROCESSING.value: "#A78BFA",
    ExecutionMode.DASK.value: "#67C5E8",
}

MODE_SHORT = {
    ExecutionMode.SEQUENTIAL.value: "Sequential",
    ExecutionMode.MULTIPROCESSING.value: "Multiprocessing",
    ExecutionMode.DASK.value: "Dask",
}


class InsightsChartCanvas(FigureCanvasQTAgg):
    """Compact dual-panel performance visualization for Smart Experiment Insights."""

    def __init__(self, width: float = 7.5, height: float = 3.1, dpi: int = 100) -> None:
        self._is_dark = True
        self.fig = Figure(figsize=(width, height), dpi=dpi, facecolor="#12161E")
        super().__init__(self.fig)
        self.setMinimumHeight(255)
        self._last_report: Optional[ExperimentInsightsReport] = None
        self._draw_empty("Select or run an experiment to view insights.")

    def set_theme(self, is_dark: bool) -> None:
        self._is_dark = is_dark
        if self._last_report is not None:
            self.render_report(self._last_report)
        else:
            self._draw_empty("Select or run an experiment to view insights.")

    def _palette(self):
        if self._is_dark:
            return "#12161E", "#0B0D12", "#F3F4F6", "#9CA3AF", "#1E2533"
        return "#FFFFFF", "#F8FAFC", "#111827", "#6B7280", "#E5E7EB"

    def _draw_empty(self, msg: str) -> None:
        bg_card, bg_ax, _, txt_m, grid_c = self._palette()
        self.fig.set_facecolor(bg_card)
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.set_facecolor(bg_ax)
        ax.text(0.5, 0.5, msg, color=txt_m, ha="center", va="center", fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(grid_c)
        self.draw_idle()

    def render_report(self, report: Optional[ExperimentInsightsReport]) -> None:
        self._last_report = report
        if report is None or not report.mode_summaries:
            self._draw_empty("No valid completed experiments in this group.")
            return

        bg_card, bg_ax, txt_p, txt_m, grid_c = self._palette()
        self.fig.set_facecolor(bg_card)
        self.fig.clear()

        summaries = report.mode_summaries
        labels = [MODE_SHORT.get(m.execution_mode, m.execution_mode) for m in summaries]
        times = [m.execution_time_sec for m in summaries]
        colors = [
            "#34D399" if m.execution_mode == report.best_mode else MODE_COLORS.get(m.execution_mode, "#67C5E8")
            for m in summaries
        ]

        ax1 = self.fig.add_subplot(121)
        ax2 = self.fig.add_subplot(122)
        for ax in (ax1, ax2):
            ax.set_facecolor(bg_ax)
            ax.tick_params(colors=txt_m, labelsize=8)
            for s in ax.spines.values():
                s.set_color(grid_c)
            ax.grid(True, axis="y", linestyle="--", alpha=0.4, color=grid_c)

        # Left Panel: Execution Time (s)
        x = np.arange(len(labels))
        bars = ax1.bar(x, times, color=colors, width=0.5)
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels)
        ax1.set_title("Execution Time by Mode (s)", color=txt_p, fontsize=9.5, fontweight="bold", pad=10)
        ax1.set_ylabel("Seconds", color=txt_m, fontsize=8)
        for bar, val in zip(bars, times):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                val,
                f"{val:.3f}s",
                ha="center",
                va="bottom",
                color=txt_p,
                fontsize=8,
            )

        # Right Panel: Speedup & Time Reduction (%) if Sequential baseline exists, else Overhead %
        if report.has_sequential_baseline:
            speedups = [m.speedup if m.speedup is not None else 0.0 for m in summaries]
            bar_cols = [
                "#F87171" if m.degraded else ("#34D399" if (m.speedup or 0.0) >= 1.2 else "#A78BFA")
                for m in summaries
            ]
            bars2 = ax2.bar(x, speedups, color=bar_cols, width=0.5)
            ax2.axhline(1.0, color="#FBBF24", linestyle="--", linewidth=1.2, label="1.0x Baseline")
            ax2.set_xticks(x)
            ax2.set_xticklabels(labels)
            ax2.set_title("Speedup vs Sequential (x)", color=txt_p, fontsize=9.5, fontweight="bold", pad=10)
            ax2.set_ylabel("Speedup (Ts / Tp)", color=txt_m, fontsize=8)
            ax2.legend(loc="upper right", frameon=True, facecolor=bg_card, edgecolor=grid_c, labelcolor=txt_p, fontsize=7.5)
            for bar, m in zip(bars2, summaries):
                sp_v = m.speedup or 0.0
                red_txt = f" ({m.time_reduction_pct:+.0f}%)" if m.time_reduction_pct is not None and m.execution_mode != ExecutionMode.SEQUENTIAL.value else ""
                ax2.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    sp_v,
                    f"{sp_v:.2f}x{red_txt}",
                    ha="center",
                    va="bottom",
                    color=txt_p,
                    fontsize=7.8,
                )
        else:
            overheads = [m.overhead_pct for m in summaries]
            bars2 = ax2.bar(x, overheads, color="#FBBF24", width=0.5)
            ax2.set_xticks(x)
            ax2.set_xticklabels(labels)
            ax2.set_ylim(0, 105)
            ax2.set_title("Measured Overhead Share (%)", color=txt_p, fontsize=9.5, fontweight="bold", pad=10)
            ax2.set_ylabel("Overhead (%)", color=txt_m, fontsize=8)
            for bar, ov in zip(bars2, overheads):
                ax2.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    ov,
                    f"{ov:.1f}%",
                    ha="center",
                    va="bottom",
                    color=txt_p,
                    fontsize=8,
                )

        self.fig.tight_layout(pad=1.2)
        self.draw_idle()


class SmartInsightsScreen(QWidget):
    """Dashboard transforming raw benchmark runs into performance insights and recommendations."""

    def __init__(self) -> None:
        super().__init__()
        self._experiments: List[ExperimentResult] = []
        self._groups: Dict[Tuple[str, str, int], List[ExperimentResult]] = {}
        self._is_dark = True
        self._init_ui()

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(12)

        # Header + Group Selector
        hdr_row = QHBoxLayout()
        title_col = QVBoxLayout()
        lbl_t = QLabel("Smart Experiment Insights")
        lbl_t.setProperty("class", "PageTitle")
        lbl_s = QLabel(
            "Automated analysis of Speedup, Efficiency, Time Reduction, parallelization overhead, "
            "and rule-based optimization guidance."
        )
        lbl_s.setProperty("class", "Muted")
        title_col.addWidget(lbl_t)
        title_col.addWidget(lbl_s)

        self.cmb_group = QComboBox()
        self.cmb_group.setMinimumWidth(290)
        self.cmb_group.currentIndexChanged.connect(self._on_group_selected)

        btn_refresh = QPushButton("Refresh")
        btn_refresh.setCursor(Qt.PointingHandCursor)
        btn_refresh.clicked.connect(self._on_group_selected)

        hdr_row.addLayout(title_col, stretch=1)
        hdr_row.addWidget(QLabel("Experiment Group:"))
        hdr_row.addWidget(self.cmb_group)
        hdr_row.addWidget(btn_refresh)
        root.addLayout(hdr_row)

        # Main Stack: EmptyState (0) vs Insights Dashboard (1)
        self.content_stack = QStackedWidget()
        self.empty_widget = EmptyStateWidget(
            "No Completed Experiments Available",
            "Run an experiment or a 3-mode comparison in Experiment Config to unlock automated insights.",
            icon_text="✦",
        )
        self.content_stack.addWidget(self.empty_widget)

        # Scrollable Dashboard Body
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        b_lay = QVBoxLayout(body)
        b_lay.setContentsMargins(0, 0, 6, 0)
        b_lay.setSpacing(12)

        # Row 1: 4 Comparison KPI Cards
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(10)
        self.k_best_mode = StatCard("Best Execution Mode", "—", "No comparable runs", "#34D399")
        self.k_speedup = StatCard("Peak Speedup", "—", "Sequential baseline needed", "#A78BFA")
        self.k_efficiency = StatCard("Parallel Efficiency", "—", "Speedup / Workers", "#67C5E8")
        self.k_reduction = StatCard("Time Reduction", "—", "vs Sequential baseline", "#FBBF24")
        for card in (self.k_best_mode, self.k_speedup, self.k_efficiency, self.k_reduction):
            kpi_row.addWidget(card, 1)
        b_lay.addLayout(kpi_row)

        # Row 2: Compact Performance Chart (left) + Summary & Mode Table (right)
        mid_row = QHBoxLayout()
        mid_row.setSpacing(12)

        chart_card = QFrame()
        chart_card.setProperty("class", "Card")
        c_lay = QVBoxLayout(chart_card)
        c_lay.setContentsMargins(12, 10, 12, 10)
        c_lay.setSpacing(6)
        lbl_c = QLabel("Compact Performance Comparison")
        lbl_c.setProperty("class", "SectionTitle")
        self.chart = InsightsChartCanvas()
        c_lay.addWidget(lbl_c)
        c_lay.addWidget(self.chart)

        summary_card = QFrame()
        summary_card.setProperty("class", "Card")
        s_lay = QVBoxLayout(summary_card)
        s_lay.setContentsMargins(14, 12, 14, 12)
        s_lay.setSpacing(8)
        lbl_sum = QLabel("Executive Summary")
        lbl_sum.setProperty("class", "SectionTitle")
        self.lbl_summary = QLabel("—")
        self.lbl_summary.setWordWrap(True)
        self.lbl_summary.setStyleSheet("font-size: 12.5px; line-height: 1.45;")

        self.lbl_status_pill = QLabel("Status: —")
        self.lbl_status_pill.setStyleSheet("font-weight: 700; font-size: 11.5px;")

        self.mode_table = QTableWidget(0, 6)
        self.mode_table.setHorizontalHeaderLabels([
            "Mode", "Time (s)", "Speedup", "Eff (%)", "Time Red.", "Overhead"
        ])
        self.mode_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.mode_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.mode_table.setSelectionMode(QTableWidget.NoSelection)
        self.mode_table.setAlternatingRowColors(True)
        self.mode_table.setMinimumHeight(135)

        s_lay.addWidget(lbl_sum)
        s_lay.addWidget(self.lbl_status_pill)
        s_lay.addWidget(self.lbl_summary)
        s_lay.addWidget(self.mode_table, stretch=1)

        mid_row.addWidget(chart_card, 5)
        mid_row.addWidget(summary_card, 4)
        b_lay.addLayout(mid_row)

        # Row 3: Rule-Based Recommendations & Overhead Alerts
        rec_card = QFrame()
        rec_card.setProperty("class", "Card")
        r_lay = QVBoxLayout(rec_card)
        r_lay.setContentsMargins(16, 12, 16, 14)
        r_lay.setSpacing(8)
        lbl_rec = QLabel("Rule-Based Recommendations & Overhead Detection")
        lbl_rec.setProperty("class", "SectionTitle")
        r_lay.addWidget(lbl_rec)

        self.rec_container = QVBoxLayout()
        self.rec_container.setSpacing(8)
        r_lay.addLayout(self.rec_container)
        b_lay.addWidget(rec_card)
        b_lay.addStretch()

        scroll.setWidget(body)
        self.content_stack.addWidget(scroll)
        root.addWidget(self.content_stack, stretch=1)

    def set_theme(self, is_dark: bool) -> None:
        self._is_dark = is_dark
        self.chart.set_theme(is_dark)

    def set_experiments(
        self,
        experiments: List[ExperimentResult],
        focus_exp: Optional[ExperimentResult] = None,
    ) -> None:
        self._experiments = list(experiments)
        self._groups = group_comparable_experiments(self._experiments)

        self.cmb_group.blockSignals(True)
        self.cmb_group.clear()
        for key, group_exps in self._groups.items():
            self.cmb_group.addItem(format_group_label(key, len(group_exps)), key)
        self.cmb_group.blockSignals(False)

        if not self._groups:
            self.content_stack.setCurrentIndex(0)
            return

        self.content_stack.setCurrentIndex(1)
        if focus_exp is not None and focus_exp.status == "Completed":
            target_key = make_group_key(focus_exp)
            for idx in range(self.cmb_group.count()):
                if self.cmb_group.itemData(idx) == target_key:
                    self.cmb_group.setCurrentIndex(idx)
                    break

        self._on_group_selected()

    def _on_group_selected(self) -> None:
        if not self._groups:
            self.content_stack.setCurrentIndex(0)
            return
        key = self.cmb_group.currentData()
        group_exps = self._groups.get(key)
        if not group_exps:
            first_key = next(iter(self._groups))
            group_exps = self._groups[first_key]
            key = first_key

        report = analyze_experiment_group(group_exps, group_key=key)
        self._render_report(report)

    def _render_report(self, report: ExperimentInsightsReport) -> None:
        # 1) Comparison KPI Cards
        if report.best_mode:
            self.k_best_mode.set_data(
                report.best_mode,
                f"Fastest: {report.best_time_sec:.3f} s ({report.total_runs_analyzed} run{'s' if report.total_runs_analyzed != 1 else ''})",
            )
        else:
            self.k_best_mode.set_data("—", "No completed runs")

        if report.best_speedup is not None:
            self.k_speedup.set_data(
                f"{report.best_speedup:.2f}x",
                f"vs Sequential ({report.sequential_time_sec:.3f} s)",
            )
        else:
            self.k_speedup.set_data("—", "Sequential baseline needed")

        if report.best_efficiency_pct is not None:
            self.k_efficiency.set_data(
                f"{report.best_efficiency_pct:.1f}%",
                "Speedup / Workers × 100",
            )
        else:
            self.k_efficiency.set_data("—", "Sequential baseline needed")

        if report.best_time_reduction_pct is not None:
            sign = "+" if report.best_time_reduction_pct >= 0 else ""
            sub = "Faster than Sequential" if report.best_time_reduction_pct >= 0 else "Performance Degradation"
            self.k_reduction.set_data(f"{sign}{report.best_time_reduction_pct:.1f}%", sub)
        else:
            self.k_reduction.set_data("—", "Sequential baseline needed")

        # 2) Executive Summary & Status Pill
        if report.degradation_detected:
            self.lbl_status_pill.setText("● Alert: Performance Degradation Detected (Speedup < 1.0x)")
            self.lbl_status_pill.setStyleSheet("color: #F87171; font-weight: 700; font-size: 11.5px;")
        elif report.overhead_detected:
            self.lbl_status_pill.setText("● Notice: Elevated Parallelization Overhead")
            self.lbl_status_pill.setStyleSheet("color: #FBBF24; font-weight: 700; font-size: 11.5px;")
        elif report.has_sequential_baseline:
            self.lbl_status_pill.setText("● Optimal: Healthy Parallel Scaling")
            self.lbl_status_pill.setStyleSheet("color: #34D399; font-weight: 700; font-size: 11.5px;")
        else:
            self.lbl_status_pill.setText("● Partial Data: Sequential Baseline Missing")
            self.lbl_status_pill.setStyleSheet("color: #67C5E8; font-weight: 700; font-size: 11.5px;")

        self.lbl_summary.setText(report.natural_language_summary)

        # 3) Mode Comparison Table
        self.mode_table.setRowCount(len(report.mode_summaries))
        for r, m in enumerate(report.mode_summaries):
            sp_txt = f"{m.speedup:.2f}x" if m.speedup is not None else "—"
            eff_txt = f"{m.efficiency_pct:.1f}%" if m.efficiency_pct is not None else "—"
            red_txt = f"{m.time_reduction_pct:+.1f}%" if m.time_reduction_pct is not None else "—"
            ov_txt = f"{m.overhead_pct:.1f}% ({m.overhead_sec:.3f}s)"
            vals = [
                MODE_SHORT.get(m.execution_mode, m.execution_mode),
                f"{m.execution_time_sec:.3f}",
                sp_txt,
                eff_txt,
                red_txt,
                ov_txt,
            ]
            for c, v in enumerate(vals):
                item = QTableWidgetItem(v)
                item.setTextAlignment(Qt.AlignCenter)
                self.mode_table.setItem(r, c, item)

        # 4) Chart
        self.chart.render_report(report)

        # 5) Recommendations
        while self.rec_container.count():
            child = self.rec_container.takeAt(0)
            if child.widget() is not None:
                child.widget().deleteLater()

        sev_colors = {
            "success": "#34D399",
            "info": "#67C5E8",
            "warning": "#FBBF24",
            "critical": "#F87171",
        }
        for rec in report.recommendations:
            row_frame = QFrame()
            row_frame.setProperty("class", "Card")
            rf_lay = QVBoxLayout(row_frame)
            rf_lay.setContentsMargins(12, 9, 12, 9)
            rf_lay.setSpacing(3)
            color = sev_colors.get(rec.severity, "#67C5E8")
            lbl_title = QLabel(f"<span style='color:{color};'>●</span>  <b>{rec.title}</b>")
            lbl_title.setTextFormat(Qt.RichText)
            lbl_detail = QLabel(rec.detail)
            lbl_detail.setProperty("class", "Muted")
            lbl_detail.setWordWrap(True)
            rf_lay.addWidget(lbl_title)
            rf_lay.addWidget(lbl_detail)
            self.rec_container.addWidget(row_frame)
