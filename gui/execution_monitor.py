"""Screen 4: Real-time Execution Monitoring with visual Worker Cards, telemetry chart, and colored event log."""
from __future__ import annotations

from collections import deque
from typing import Callable, Deque, Dict
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.models import ExecutionMode, ExperimentResult, ProgressSnapshot, WorkerMetric
from gui.styles import StatCard
from gui.widgets import ClusterTopologyWidget, WorkerCardWidget


class LiveTelemetryCanvas(FigureCanvasQTAgg):
    """Real-time scrolling dual-axis line chart for CPU % and RAM (MB)."""

    def __init__(self) -> None:
        self._is_dark = True
        self.fig = Figure(figsize=(5.5, 2.35), dpi=95, facecolor="#141824")
        super().__init__(self.fig)
        self._times: Deque[float] = deque(maxlen=80)
        self._cpus: Deque[float] = deque(maxlen=80)
        self._rams: Deque[float] = deque(maxlen=80)
        self._redraw()

    def set_theme(self, is_dark: bool) -> None:
        self._is_dark = is_dark
        self._redraw()

    def reset(self) -> None:
        self._times.clear()
        self._cpus.clear()
        self._rams.clear()
        self._redraw()

    def append_sample(self, t_sec: float, cpu_pct: float, ram_mb: float) -> None:
        self._times.append(t_sec)
        self._cpus.append(cpu_pct)
        self._rams.append(ram_mb)
        self._redraw()

    def _redraw(self) -> None:
        bg_card = "#141824" if self._is_dark else "#FFFFFF"
        bg_ax = "#0B0D12" if self._is_dark else "#F8FAFC"
        txt_p = "#F3F4F6" if self._is_dark else "#111827"
        txt_m = "#9CA3AF" if self._is_dark else "#6B7280"
        grid_c = "#1F2637" if self._is_dark else "#E5E7EB"

        self.fig.set_facecolor(bg_card)
        self.fig.clear()
        ax1 = self.fig.add_subplot(111)
        ax1.set_facecolor(bg_ax)
        for s in ax1.spines.values():
            s.set_color(grid_c)

        if self._times:
            xs = list(self._times)
            ax1.plot(xs, list(self._cpus), color="#A78BFA", linewidth=1.9, label="CPU %")
            ax1.set_ylim(0, 105)
            ax2 = ax1.twinx()
            ax2.plot(xs, list(self._rams), color="#67C5E8", linewidth=1.7, linestyle="--", label="RAM (MB)")
            ax2.tick_params(colors="#67C5E8", labelsize=8)
            ax2.set_ylabel("RAM (MB)", color="#67C5E8", fontsize=8)
            for s in ax2.spines.values():
                s.set_color(grid_c)
            ax1.set_title("Live CPU (%) & Process-Tree RAM (MB)", color=txt_p, fontsize=9.5, fontweight="bold")
        else:
            ax1.set_title("Live Telemetry (Idle)", color=txt_m, fontsize=9.5)

        ax1.set_xlabel("Elapsed (s)", color=txt_m, fontsize=8)
        ax1.set_ylabel("CPU %", color="#A78BFA", fontsize=8)
        ax1.tick_params(colors=txt_m, labelsize=8)
        ax1.grid(True, linestyle="--", alpha=0.45, color=grid_c)
        self.fig.tight_layout()
        self.draw_idle()


class ExecutionMonitorScreen(QWidget):
    """Screen 4: Responsive live execution dashboard with Worker Activity cards & colored event log."""

    def __init__(
        self,
        on_start_last: Callable[[], None],
        on_stop: Callable[[], None],
        on_simulate_failure: Callable[[], None],
        on_view_comparison: Callable[[], None],
    ) -> None:
        super().__init__()
        self.on_start_last = on_start_last
        self.on_stop = on_stop
        self.on_simulate_failure = on_simulate_failure
        self.on_view_comparison = on_view_comparison
        self._worker_cards: Dict[str, WorkerCardWidget] = {}
        self._init_ui()

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(12)

        # Header + Controls
        top_bar = QHBoxLayout()
        title_col = QVBoxLayout()
        lbl_t = QLabel("Execution Monitor")
        lbl_t.setProperty("class", "PageTitle")
        self.lbl_status = QLabel("Status: Ready. Configure an experiment or click Start.")
        self.lbl_status.setProperty("class", "Muted")
        title_col.addWidget(lbl_t)
        title_col.addWidget(self.lbl_status)

        self.btn_start = QPushButton("Start Experiment")
        self.btn_start.setProperty("class", "Success")
        self.btn_start.setCursor(Qt.PointingHandCursor)
        self.btn_start.clicked.connect(self.on_start_last)

        self.btn_stop = QPushButton("Stop Execution")
        self.btn_stop.setProperty("class", "Danger")
        self.btn_stop.setEnabled(False)
        self.btn_stop.setCursor(Qt.PointingHandCursor)
        self.btn_stop.clicked.connect(self.on_stop)

        self.btn_kill_worker = QPushButton("Simulate Worker Crash (Dask)")
        self.btn_kill_worker.setProperty("class", "Warning")
        self.btn_kill_worker.setEnabled(False)
        self.btn_kill_worker.setCursor(Qt.PointingHandCursor)
        self.btn_kill_worker.clicked.connect(self.on_simulate_failure)

        self.btn_results = QPushButton("View Comparison  ›")
        self.btn_results.setProperty("class", "Primary")
        self.btn_results.setCursor(Qt.PointingHandCursor)
        self.btn_results.clicked.connect(self.on_view_comparison)

        top_bar.addLayout(title_col, stretch=1)
        top_bar.addWidget(self.btn_start)
        top_bar.addWidget(self.btn_stop)
        top_bar.addWidget(self.btn_kill_worker)
        top_bar.addWidget(self.btn_results)
        root.addLayout(top_bar)

        # Progress Bar
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFormat("%p% Complete")
        root.addWidget(self.progress)

        # KPI Tiles
        kpi_grid = QGridLayout()
        kpi_grid.setSpacing(10)
        self.k_mode = StatCard("Execution Mode", "—", "Engine active", "#A78BFA")
        self.k_workers = StatCard("Active Workers", "0", "Compute workers", "#34D399")
        self.k_tasks = StatCard("Tasks (Done / Failed)", "0 / 0", "Total: 0", "#67C5E8")
        self.k_cpu = StatCard("CPU Usage", "0.0%", "Host CPU utilization", "#FBBF24")
        self.k_ram = StatCard("RAM Usage", "0 MB", "System RAM: 0%", "#67C5E8")
        self.k_time = StatCard("Execution Time", "0.000 s", "Wall-clock elapsed", "#A78BFA")
        kpi_grid.addWidget(self.k_mode, 0, 0)
        kpi_grid.addWidget(self.k_workers, 0, 1)
        kpi_grid.addWidget(self.k_tasks, 0, 2)
        kpi_grid.addWidget(self.k_cpu, 0, 3)
        kpi_grid.addWidget(self.k_ram, 0, 4)
        kpi_grid.addWidget(self.k_time, 0, 5)
        root.addLayout(kpi_grid)

        # Middle split: Live Chart + Colored Event Timeline
        mid = QHBoxLayout()
        mid.setSpacing(12)

        chart_card = QFrame()
        chart_card.setProperty("class", "Card")
        c_lay = QVBoxLayout(chart_card)
        c_lay.setContentsMargins(10, 10, 10, 10)
        self.live_chart = LiveTelemetryCanvas()
        c_lay.addWidget(self.live_chart)

        log_card = QFrame()
        log_card.setProperty("class", "Card")
        l_lay = QVBoxLayout(log_card)
        l_lay.setContentsMargins(12, 10, 12, 10)
        lbl_log = QLabel("Execution Events & Recovery Timeline")
        lbl_log.setProperty("class", "SectionTitle")
        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        l_lay.addWidget(lbl_log)
        l_lay.addWidget(self.log_box)

        mid.addWidget(chart_card, 3)
        mid.addWidget(log_card, 2)
        root.addLayout(mid, stretch=2)

        # Bottom: Tabbed Worker Activity (Visual Cards + Detailed Table)
        w_tabs = QTabWidget()

        cards_scroll = QScrollArea()
        cards_scroll.setWidgetResizable(True)
        self.cards_container = QWidget()
        self.cards_grid = QGridLayout(self.cards_container)
        self.cards_grid.setContentsMargins(10, 10, 10, 10)
        self.cards_grid.setSpacing(10)
        cards_scroll.setWidget(self.cards_container)
        w_tabs.addTab(cards_scroll, "Worker Activity Cards")

        self.topology_widget = ClusterTopologyWidget()
        w_tabs.addTab(self.topology_widget, "Cluster Topology")

        self.worker_table = QTableWidget(0, 7)
        self.worker_table.setHorizontalHeaderLabels([
            "Worker ID", "PID", "Completed Tasks", "Failed Tasks", "Compute Time (s)", "Utilization (%)", "Status"
        ])
        self.worker_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.worker_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.worker_table.setAlternatingRowColors(True)
        w_tabs.addTab(self.worker_table, "Worker Metrics Table")

        root.addWidget(w_tabs, stretch=2)

    def set_theme(self, is_dark: bool) -> None:
        self.live_chart.set_theme(is_dark)
        self.topology_widget.set_theme(is_dark)

    def set_running_state(self, running: bool, mode: ExecutionMode | str | None = None) -> None:
        self.btn_start.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        mode_str = mode.value if hasattr(mode, "value") else (str(mode) if mode else "")
        self.btn_kill_worker.setEnabled(running and mode_str == ExecutionMode.DASK.value)
        if running:
            self.live_chart.reset()
            self.log_box.clear()
            self._clear_worker_cards()
            self.topology_widget.set_topology(mode_str or "Scheduler", [])
            self.append_log(f"Started run in {mode_str or 'Selected'} mode...", level="info")
            self.progress.setValue(1)

    def append_log(self, msg: str, level: str = "info") -> None:
        colors = {
            "success": "#34D399",
            "info": "#67C5E8",
            "warning": "#FBBF24",
            "error": "#F87171",
        }
        c = colors.get(level, "#67C5E8")
        safe = msg.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")
        self.log_box.append(f"<span style='color:{c};'>●</span> {safe}")

    def update_snapshot(self, snap: ProgressSnapshot) -> None:
        self.progress.setValue(int(min(100, max(0, snap.progress_pct))))
        self.lbl_status.setText(f"Status: {snap.status_message}")
        self.k_mode.set_data(snap.execution_mode or "—", "Active engine")
        self.k_workers.set_data(str(snap.active_workers), "Live compute workers")
        self.k_tasks.set_data(f"{snap.completed_tasks} / {snap.failed_tasks}", f"Planned: {snap.total_tasks}")
        self.k_cpu.set_data(f"{snap.cpu_usage_pct:.1f}%", "System CPU")
        self.k_ram.set_data(f"{snap.ram_usage_mb:.1f} MB", f"Host RAM: {snap.ram_usage_pct:.1f}%")
        self.k_time.set_data(f"{snap.elapsed_time_sec:.3f} s", "Elapsed time")

        self.live_chart.append_sample(snap.elapsed_time_sec, snap.cpu_usage_pct, snap.ram_usage_mb)

        if snap.fault_event:
            lvl = "error" if "CRASH" in snap.fault_event.upper() or "FAIL" in snap.fault_event.upper() else "warning"
            self.append_log(f"[FAULT] {snap.fault_event}", level=lvl)

        self._populate_workers(snap.worker_metrics)

    def show_finished_result(self, res: ExperimentResult) -> None:
        self.progress.setValue(100 if res.status == "Completed" else 0)
        self.lbl_status.setText(
            f"Status: {res.status} in {res.execution_time_sec:.3f}s  •  "
            f"Speedup: {f'{res.speedup:.2f}x' if res.speedup else 'N/A'}  •  "
            f"Imbalance: {res.imbalance_pct:.1f}%"
        )
        self.k_time.set_data(f"{res.execution_time_sec:.3f} s", f"Comm overhead: {res.communication_overhead_sec:.3f} s")
        self.k_tasks.set_data(f"{res.completed_tasks} / {res.failed_tasks}", f"Planned: {res.total_tasks}")
        self.k_ram.set_data(f"{res.ram_peak_mb:.1f} MB", f"Avg RAM: {res.ram_avg_mb:.1f} MB")
        self._populate_workers(res.worker_metrics)

        lvl = "success" if res.status == "Completed" else "warning"
        self.append_log(f"Experiment {res.experiment_id} {res.status} in {res.execution_time_sec:.3f}s", level=lvl)
        if res.fault_recovery and res.fault_recovery.failure_simulated:
            fr = res.fault_recovery
            self.append_log(
                f"FAULT RECOVERY SUMMARY: Failed={fr.failed_worker_name} at {fr.failure_time_sec:.2f}s | "
                f"Affected={fr.affected_tasks}, Recovered={fr.recovered_tasks}, Lost={fr.lost_tasks} | "
                f"Completed={fr.computation_completed}. {fr.recovery_notes}",
                level="success" if fr.computation_completed else "error",
            )
        summary_pairs = [
            f"{k}={v}"
            for k, v in res.algorithm_metrics.items()
            if k not in ("centroids", "wcss_history")
        ]
        if summary_pairs:
            self.append_log("Output: " + ", ".join(summary_pairs[:8]), level="info")

    def _clear_worker_cards(self) -> None:
        for card in self._worker_cards.values():
            self.cards_grid.removeWidget(card)
            card.deleteLater()
        self._worker_cards.clear()

    def _populate_workers(self, workers: list[WorkerMetric]) -> None:
        self.topology_widget.set_topology(self.k_mode.lbl_value.text(), workers)
        # Update visual Worker Cards
        for idx, w in enumerate(workers):
            key = f"{w.worker_id}_{w.pid}"
            if key not in self._worker_cards:
                card = WorkerCardWidget(w)
                self._worker_cards[key] = card
                self.cards_grid.addWidget(card, idx // 3, idx % 3)
            else:
                self._worker_cards[key].update_worker(w)

        # Update Table
        self.worker_table.setRowCount(len(workers))
        for r, w in enumerate(workers):
            vals = [
                w.worker_id,
                str(w.pid),
                str(w.tasks_completed),
                str(w.tasks_failed),
                f"{w.execution_time_sec:.4f}",
                f"{w.utilization_pct:.1f}%",
                w.status,
            ]
            for c, v in enumerate(vals):
                item = QTableWidgetItem(v)
                item.setTextAlignment(Qt.AlignCenter)
                self.worker_table.setItem(r, c, item)
