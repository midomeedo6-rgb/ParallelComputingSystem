"""Screen 5: Performance Comparison & Analytics (all 7 required charts + optimization & algorithm views)."""
from __future__ import annotations

from typing import List, Optional
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.models import ExecutionMode, ExperimentResult
from gui.styles import StatCard
from optimization.chunk_optimizer import ChunkBenchmarkRow
from optimization.load_balancer import LoadBalanceComparison
from visualization.graph_visualization import AlgorithmOutputCanvas
from visualization.performance_charts import PerformanceChartCanvas


class PerformanceComparisonScreen(QWidget):
    """Screen 5: Interactive charts comparing Sequential, Multiprocessing, and Dask performance."""

    def __init__(self) -> None:
        super().__init__()
        self._experiments: List[ExperimentResult] = []
        self._chunk_rows: List[ChunkBenchmarkRow] = []
        self._lb_cmp: Optional[LoadBalanceComparison] = None
        self._init_ui()

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(12)

        # Header + Filter
        hdr_row = QHBoxLayout()
        title_col = QVBoxLayout()
        lbl_t = QLabel("Performance Comparison & Analytics")
        lbl_t.setProperty("class", "PageTitle")
        lbl_s = QLabel("Inspect Execution Time, Speedup, Efficiency, Memory, Scalability, Worker Utilization, and Optimization Benchmarks.")
        lbl_s.setProperty("class", "Muted")
        title_col.addWidget(lbl_t)
        title_col.addWidget(lbl_s)

        self.cmb_filter = QComboBox()
        self.cmb_filter.addItem("All Loaded Runs", "ALL")
        self.cmb_filter.addItem("K-Means Clustering", "K-Means Clustering")
        self.cmb_filter.addItem("Graph Processing", "Graph Processing")
        self.cmb_filter.addItem("Monte Carlo Simulation", "Monte Carlo Simulation")
        self.cmb_filter.currentIndexChanged.connect(self._refresh_charts)

        self.cmb_worker_exp = QComboBox()
        self.cmb_worker_exp.currentIndexChanged.connect(self._refresh_worker_and_algo)

        hdr_row.addLayout(title_col, stretch=1)
        hdr_row.addWidget(QLabel("Filter Suite:"))
        hdr_row.addWidget(self.cmb_filter)
        hdr_row.addWidget(QLabel("Inspect Run:"))
        hdr_row.addWidget(self.cmb_worker_exp)
        root.addLayout(hdr_row)

        # Comparison Summary KPI Row (populated strictly from actual experiment records)
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(10)
        self.k_best_time = StatCard("Best Execution Time", "—", "No runs recorded", "#34D399")
        self.k_best_speedup = StatCard("Highest Speedup", "—", "Sequential baseline needed", "#A78BFA")
        self.k_best_eff = StatCard("Peak Efficiency", "—", "Speedup / Workers", "#67C5E8")
        self.k_lowest_ram = StatCard("Lowest Peak RAM", "—", "Process-tree memory", "#9CA3AF")
        for c in (self.k_best_time, self.k_best_speedup, self.k_best_eff, self.k_lowest_ram):
            kpi_row.addWidget(c, 1)
        root.addLayout(kpi_row)

        # Tabs covering all required charts + optimization + domain output
        self.tabs = QTabWidget()

        # Tab 1: Core 4-Up Comparison (inside ScrollArea so titles/labels never squish)
        tab_core_scroll = QScrollArea()
        tab_core_scroll.setWidgetResizable(True)
        tab_core = QWidget()
        grid1 = QGridLayout(tab_core)
        grid1.setContentsMargins(10, 10, 10, 10)
        grid1.setSpacing(12)
        self.chart_time = PerformanceChartCanvas(5.4, 3.4)
        self.chart_speedup = PerformanceChartCanvas(5.4, 3.4)
        self.chart_eff = PerformanceChartCanvas(5.4, 3.4)
        self.chart_mem = PerformanceChartCanvas(5.4, 3.4)
        grid1.addWidget(self._wrap_chart(self.chart_time), 0, 0)
        grid1.addWidget(self._wrap_chart(self.chart_speedup), 0, 1)
        grid1.addWidget(self._wrap_chart(self.chart_eff), 1, 0)
        grid1.addWidget(self._wrap_chart(self.chart_mem), 1, 1)
        tab_core_scroll.setWidget(tab_core)
        self.tabs.addTab(tab_core_scroll, "1. Execution Time, Speedup, Efficiency & RAM")

        # Tab 2: Scalability, Worker Utilization & Task/Comm Overhead
        tab_scale = QWidget()
        grid2 = QGridLayout(tab_scale)
        grid2.setSpacing(10)
        self.chart_scale = PerformanceChartCanvas(5.2, 3.3)
        self.chart_worker = PerformanceChartCanvas(5.2, 3.3)
        self.chart_overhead = PerformanceChartCanvas(10.5, 3.0)
        grid2.addWidget(self._wrap_chart(self.chart_scale), 0, 0)
        grid2.addWidget(self._wrap_chart(self.chart_worker), 0, 1)
        grid2.addWidget(self._wrap_chart(self.chart_overhead), 1, 0, 1, 2)
        self.tabs.addTab(tab_scale, "2. Scalability, Worker Utilization & Overheads")

        # Tab 3: Optimization Lab (Chunk Sweep + Load Balancing Before/After)
        tab_opt = QWidget()
        opt_lay = QVBoxLayout(tab_opt)
        opt_lay.setSpacing(10)
        self.chart_lb = PerformanceChartCanvas(10.0, 3.2)
        self.chart_chunk = PerformanceChartCanvas(10.0, 3.2)
        opt_lay.addWidget(self._wrap_chart(self.chart_lb))
        opt_lay.addWidget(self._wrap_chart(self.chart_chunk))
        self.tabs.addTab(tab_opt, "3. Load Balancing & Chunk-Size Optimization")

        # Tab 4: Algorithm Output Visualization + Automated Diagnostic Interpretation
        tab_algo = QWidget()
        algo_lay = QHBoxLayout(tab_algo)
        algo_lay.setSpacing(12)
        self.algo_canvas = AlgorithmOutputCanvas(6.2, 4.8)
        diag_card = QFrame()
        diag_card.setProperty("class", "Card")
        d_lay = QVBoxLayout(diag_card)
        d_lay.setContentsMargins(14, 14, 14, 14)
        lbl_diag = QLabel("Automated Performance & Correctness Analysis")
        lbl_diag.setProperty("class", "SectionTitle")
        self.txt_diag = QTextEdit()
        self.txt_diag.setReadOnly(True)
        d_lay.addWidget(lbl_diag)
        d_lay.addWidget(self.txt_diag)
        algo_lay.addWidget(self._wrap_chart(self.algo_canvas), 3)
        algo_lay.addWidget(diag_card, 2)
        self.tabs.addTab(tab_algo, "4. Algorithm Output & Diagnostic Analysis")

        root.addWidget(self.tabs, stretch=1)

    def set_theme(self, is_dark: bool) -> None:
        for c in [
            self.chart_time,
            self.chart_speedup,
            self.chart_eff,
            self.chart_mem,
            self.chart_scale,
            self.chart_worker,
            self.chart_overhead,
            self.chart_lb,
            self.chart_chunk,
        ]:
            c.set_theme(is_dark)
        self.algo_canvas.set_theme(is_dark)
        self._refresh_charts()

    def _wrap_chart(self, canvas: QWidget, default_name: str = "chart") -> QFrame:
        f = QFrame()
        f.setProperty("class", "Card")
        lay = QVBoxLayout(f)
        lay.setContentsMargins(8, 6, 8, 8)
        lay.setSpacing(4)

        top = QHBoxLayout()
        top.addStretch()
        btn_png = QPushButton("Export PNG (300 DPI)")
        btn_png.setCursor(Qt.PointingHandCursor)
        btn_png.setStyleSheet("padding: 3px 9px; font-size: 11px;")
        btn_png.clicked.connect(lambda _c=False, cv=canvas, nm=default_name: self._export_chart_png(cv, nm))
        top.addWidget(btn_png)

        lay.addLayout(top)
        lay.addWidget(canvas)
        return f

    def _export_chart_png(self, canvas: QWidget, default_name: str) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export High-DPI Chart",
            f"{default_name}.png",
            "PNG Images (*.png)",
        )
        if not path:
            return
        fig = getattr(canvas, "fig", None)
        if fig is None:
            return
        fig.savefig(path, dpi=300, facecolor=fig.get_facecolor(), bbox_inches="tight")
        QMessageBox.information(self, "Chart Exported", f"Saved 300 DPI chart image to:\n{path}")

    def set_experiments(self, experiments: List[ExperimentResult], focus_exp: Optional[ExperimentResult] = None) -> None:
        self._experiments = list(experiments)
        self._refresh_charts()
        if focus_exp is not None:
            for i in range(self.cmb_worker_exp.count()):
                if self.cmb_worker_exp.itemData(i) == focus_exp.experiment_id:
                    self.cmb_worker_exp.setCurrentIndex(i)
                    break

    def set_load_balance_result(self, cmp: LoadBalanceComparison) -> None:
        self._lb_cmp = cmp
        self.chart_lb.plot_load_balancing_comparison(cmp)
        self.tabs.setCurrentIndex(2)

    def set_chunk_sweep_result(self, rows: List[ChunkBenchmarkRow]) -> None:
        self._chunk_rows = rows
        self.chart_chunk.plot_chunk_optimization(rows)
        self.tabs.setCurrentIndex(2)

    def _filtered_experiments(self) -> List[ExperimentResult]:
        flt = self.cmb_filter.currentData()
        if not flt or flt == "ALL":
            return self._experiments[:12]
        return [e for e in self._experiments if e.config.algorithm.value == flt][:12]

    def _refresh_charts(self) -> None:
        exps = self._filtered_experiments()
        self._update_summary_kpis(exps)
        self.chart_time.plot_execution_times(exps)
        self.chart_speedup.plot_speedup(exps)
        self.chart_eff.plot_efficiency(exps)
        self.chart_mem.plot_memory(exps)
        self.chart_scale.plot_scalability(exps)
        self.chart_overhead.plot_task_distribution_and_overhead(exps)

    def _update_summary_kpis(self, exps: List[ExperimentResult]) -> None:
        completed = [e for e in exps if e.status == "Completed"]
        if not completed:
            self.k_best_time.set_data("—", "No completed runs")
            self.k_best_speedup.set_data("—", "Sequential baseline needed")
            self.k_best_eff.set_data("—", "Speedup / Workers")
            self.k_lowest_ram.set_data("—", "No memory records")
            return

        fastest = min(completed, key=lambda e: e.execution_time_sec)
        self.k_best_time.set_data(
            f"{fastest.execution_time_sec:.3f} s",
            f"{fastest.config.execution_mode.value} ({fastest.experiment_id})",
        )
        sp_runs = [e for e in completed if e.speedup is not None]
        if sp_runs:
            best_sp = max(sp_runs, key=lambda e: float(e.speedup))
            self.k_best_speedup.set_data(
                f"{best_sp.speedup:.2f}x",
                f"{best_sp.config.execution_mode.value} (W={best_sp.config.num_workers})",
            )
        else:
            self.k_best_speedup.set_data("—", "Sequential baseline needed")

        eff_runs = [e for e in completed if e.efficiency_pct is not None]
        if eff_runs:
            best_eff = max(eff_runs, key=lambda e: float(e.efficiency_pct))
            self.k_best_eff.set_data(
                f"{best_eff.efficiency_pct:.1f}%",
                f"{best_eff.config.execution_mode.value} (W={best_eff.config.num_workers})",
            )
        else:
            self.k_best_eff.set_data("—", "Speedup / Workers")

        low_ram = min(completed, key=lambda e: e.ram_peak_mb)
        self.k_lowest_ram.set_data(
            f"{low_ram.ram_peak_mb:.1f} MB",
            f"{low_ram.config.execution_mode.value} ({low_ram.experiment_id})",
        )

        self.cmb_worker_exp.blockSignals(True)
        self.cmb_worker_exp.clear()
        for e in exps:
            label = f"{e.experiment_id} | {e.config.algorithm.value[:11]} | {e.config.execution_mode.value} ({e.execution_time_sec:.2f}s)"
            self.cmb_worker_exp.addItem(label, e.experiment_id)
        self.cmb_worker_exp.blockSignals(False)
        self._refresh_worker_and_algo()

    def _refresh_worker_and_algo(self) -> None:
        exp_id = self.cmb_worker_exp.currentData()
        target = next((e for e in self._experiments if e.experiment_id == exp_id), None)
        if target is None and self._experiments:
            target = self._experiments[0]

        self.chart_worker.plot_worker_utilization(target)
        if target is not None:
            self.algo_canvas.render_payload(target.visualization_payload, target.algorithm_metrics)
            self._update_diagnostics(target)
        else:
            self.algo_canvas.render_empty("No experiment selected.")
            self.txt_diag.setPlainText("Run or select an experiment to view automated diagnostics.")

    def _update_diagnostics(self, exp: ExperimentResult) -> None:
        lines = [
            f"Experiment ID: {exp.experiment_id}",
            f"Algorithm: {exp.config.algorithm.value}",
            f"Mode: {exp.config.execution_mode.value} ({exp.config.scheduling_strategy.value})",
            f"Dataset Size: {exp.config.dataset_size:,} | Workers: {exp.config.num_workers} | Chunk Size: {exp.config.chunk_size:,}",
            f"Wall Time: {exp.execution_time_sec:.4f} s",
            f"Task Creation Overhead: {exp.task_creation_overhead_sec:.4f} s",
            f"Communication/Sync Overhead: {exp.communication_overhead_sec:.4f} s",
            f"Avg Worker Utilization: {exp.avg_worker_utilization_pct:.1f}% | Workload Imbalance: {exp.imbalance_pct:.1f}%",
            f"Peak RAM: {exp.ram_peak_mb:.1f} MB | Avg CPU: {exp.cpu_avg_pct:.1f}% (Peak {exp.cpu_peak_pct:.1f}%)",
            "",
        ]
        if exp.speedup is not None and exp.config.execution_mode != ExecutionMode.SEQUENTIAL:
            lines.append(f"Speedup (Ts/Tp): {exp.speedup:.2f}x | Parallel Efficiency: {exp.efficiency_pct:.1f}%")
            if exp.speedup < 1.0:
                lines.append(
                    "Note: Parallel execution was slower than Sequential (Speedup < 1.0x). "
                    "This typically happens on smaller datasets or tiny chunk sizes where process spawning, "
                    "pickle serialization, and Dask scheduler IPC overhead outweigh raw compute savings."
                )
            elif exp.efficiency_pct is not None and exp.efficiency_pct < 60.0:
                lines.append(
                    "Observation: Efficiency below 60% indicates Amdahl's Law synchronization barriers "
                    "(e.g., iterative K-Means/PageRank merges) or inter-process communication overhead."
                )
        if exp.fault_recovery and exp.fault_recovery.failure_simulated:
            fr = exp.fault_recovery
            lines.extend([
                "",
                "Fault Tolerance Event:",
                f"  Failed Worker: {fr.failed_worker_name} at {fr.failure_time_sec:.2f}s",
                f"  Affected: {fr.affected_tasks} | Recovered: {fr.recovered_tasks} | Lost: {fr.lost_tasks}",
                f"  Notes: {fr.recovery_notes}",
            ])
        lines.append("")
        lines.append("Algorithm Output Metrics:")
        for k, v in exp.algorithm_metrics.items():
            if k not in ("centroids", "wcss_history"):
                lines.append(f"  • {k}: {v}")
        self.txt_diag.setPlainText("\n".join(lines))
