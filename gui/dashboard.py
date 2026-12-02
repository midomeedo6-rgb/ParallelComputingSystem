"""Screen 1: Quiet Scientific Luxury Main Dashboard with animated gauges, sparkline, and empty state."""
from __future__ import annotations

from typing import Callable, List
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.models import AlgorithmType, ExperimentResult
from gui.motion import MOTION
from gui.widgets import (
    CircularGaugeWidget,
    EmptyStateWidget,
    HoverCard,
    MeshHeroCard,
    SmoothAreaSparkline,
    ToggleSwitch,
)
from monitoring.system_monitor import SystemMonitor


class DashboardScreen(QWidget):
    """Screen 1: Main control center, hardware telemetry, and recent experiments overview."""

    def __init__(
        self,
        on_navigate: Callable[[int], None],
        on_open_history_item: Callable[[ExperimentResult], None],
        on_toggle_theme: Callable[[bool], None] | None = None,
    ) -> None:
        super().__init__()
        self.on_navigate = on_navigate
        self.on_open_history_item = on_open_history_item
        self.on_toggle_theme = on_toggle_theme
        self._recent: List[ExperimentResult] = []
        self._user_name = "Researcher"
        self._init_ui()

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(14)

        # TOP BENTO GRID
        top_grid = QGridLayout()
        top_grid.setSpacing(12)

        # 1) Welcome Hero Card
        self.hero_card = MeshHeroCard(compact=True)
        hero_lay = QVBoxLayout(self.hero_card)
        hero_lay.setContentsMargins(22, 20, 22, 20)
        hero_lay.setSpacing(8)

        lbl_wb = QLabel("Welcome back")
        lbl_wb.setProperty("class", "Muted")
        self.lbl_user = QLabel(self._user_name)
        self.lbl_user.setStyleSheet("font-size: 25px; font-weight: 700; letter-spacing: -0.3px;")

        hero_lay.addWidget(lbl_wb)
        hero_lay.addWidget(self.lbl_user)
        hero_lay.addSpacing(8)

        for dot_color, title_txt, sub_txt in [
            ("#34D399", "Execution Engines", "Sequential • Multiprocessing • Dask Distributed"),
            ("#A78BFA", "Computational Suites", "K-Means • Graph (4 Algos) • Monte Carlo"),
            ("#67C5E8", "Telemetry & Recovery", "Real-Time psutil Monitoring & Task Failover"),
        ]:
            row_w = QVBoxLayout()
            row_w.setSpacing(1)
            t = QLabel(f"<span style='color:{dot_color};'>●</span>  <b>{title_txt}</b>")
            s = QLabel(f"     {sub_txt}")
            s.setProperty("class", "Muted")
            row_w.addWidget(t)
            row_w.addWidget(s)
            hero_lay.addLayout(row_w)

        hero_lay.addStretch()
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_cfg = QPushButton("Configure & Launch  ›")
        btn_cfg.setProperty("class", "Primary")
        btn_cfg.setCursor(Qt.PointingHandCursor)
        btn_cfg.clicked.connect(lambda: self.on_navigate(2))
        btn_row.addWidget(btn_cfg)
        hero_lay.addLayout(btn_row)

        # 2) Processor Card
        proc_card = HoverCard()
        p_lay = QHBoxLayout(proc_card)
        p_lay.setContentsMargins(16, 14, 16, 14)
        p_info = QVBoxLayout()
        p_title = QLabel("Processor")
        p_title.setProperty("class", "SectionTitle")
        self.lbl_cores = QLabel("-- Cores")
        self.lbl_cores.setProperty("class", "Muted")
        self.lbl_cpu_status = QLabel("<span style='color:#34D399;'>●</span> Optimal")
        p_info.addWidget(p_title)
        p_info.addWidget(self.lbl_cores)
        p_info.addWidget(self.lbl_cpu_status)
        p_info.addStretch()
        self.gauge_cpu = CircularGaugeWidget("CPU", "%", "#67C5E8")
        p_lay.addLayout(p_info, stretch=1)
        p_lay.addWidget(self.gauge_cpu)

        # 3) RAM Card
        ram_card = HoverCard()
        r_lay = QHBoxLayout(ram_card)
        r_lay.setContentsMargins(16, 14, 16, 14)
        r_info = QVBoxLayout()
        r_title = QLabel("System Memory")
        r_title.setProperty("class", "SectionTitle")
        self.lbl_ram_sub = QLabel("-- GB Total")
        self.lbl_ram_sub.setProperty("class", "Muted")
        self.lbl_ram_free = QLabel("<span style='color:#34D399;'>●</span> Available")
        r_info.addWidget(r_title)
        r_info.addWidget(self.lbl_ram_sub)
        r_info.addWidget(self.lbl_ram_free)
        r_info.addStretch()
        self.gauge_ram = CircularGaugeWidget("RAM", "%", "#34D399")
        r_lay.addLayout(r_info, stretch=1)
        r_lay.addWidget(self.gauge_ram)

        # 4) Live Compute Activity Sparkline Card
        spark_card = HoverCard()
        sp_lay = QVBoxLayout(spark_card)
        sp_lay.setContentsMargins(16, 14, 16, 10)
        sp_hdr = QHBoxLayout()
        sp_title = QLabel("Live Compute Activity")
        sp_title.setProperty("class", "SectionTitle")
        self.lbl_spark_val = QLabel("Monitoring")
        self.lbl_spark_val.setProperty("class", "Muted")
        sp_hdr.addWidget(sp_title)
        sp_hdr.addStretch()
        sp_hdr.addWidget(self.lbl_spark_val)
        self.sparkline = SmoothAreaSparkline("#A78BFA")
        sp_lay.addLayout(sp_hdr)
        sp_lay.addWidget(self.sparkline, stretch=1)

        top_grid.addWidget(self.hero_card, 0, 0, 2, 1)
        top_grid.addWidget(proc_card, 0, 1)
        top_grid.addWidget(ram_card, 0, 2)
        top_grid.addWidget(spark_card, 1, 1, 1, 2)
        top_grid.setColumnStretch(0, 4)
        top_grid.setColumnStretch(1, 3)
        top_grid.setColumnStretch(2, 3)
        root.addLayout(top_grid)

        # LOWER BENTO ROW
        mid_row = QHBoxLayout()
        mid_row.setSpacing(12)

        c_algo = HoverCard()
        ca_lay = QVBoxLayout(c_algo)
        ca_lay.setContentsMargins(16, 14, 16, 14)
        ca_t = QLabel("Algorithm Suites")
        ca_t.setProperty("class", "SectionTitle")
        ca_d = QLabel("Manual K-Means, Graph Processing (BFS, Dijkstra, PageRank, Centrality), and Monte Carlo VaR.")
        ca_d.setProperty("class", "Muted")
        ca_d.setWordWrap(True)
        btn_a = QPushButton("Browse Algorithms  ›")
        btn_a.setCursor(Qt.PointingHandCursor)
        btn_a.clicked.connect(lambda: self.on_navigate(1))
        ca_lay.addWidget(ca_t)
        ca_lay.addWidget(ca_d)
        ca_lay.addStretch()
        ca_lay.addWidget(btn_a)

        c_opt = HoverCard()
        co_lay = QVBoxLayout(c_opt)
        co_lay.setContentsMargins(16, 14, 16, 14)
        co_t = QLabel("Performance & Optimization")
        co_t.setProperty("class", "SectionTitle")
        co_d = QLabel("Analyze Sequential, Multiprocessing & Dask Speedup, Chunk Sweeps, and Load Balancing.")
        co_d.setProperty("class", "Muted")
        co_d.setWordWrap(True)
        btn_o = QPushButton("Open Analytics  ›")
        btn_o.setCursor(Qt.PointingHandCursor)
        btn_o.clicked.connect(lambda: self.on_navigate(4))
        co_lay.addWidget(co_t)
        co_lay.addWidget(co_d)
        co_lay.addStretch()
        co_lay.addWidget(btn_o)

        c_set = HoverCard()
        cs_lay = QVBoxLayout(c_set)
        cs_lay.setContentsMargins(16, 14, 16, 14)
        cs_lay.setSpacing(8)
        cs_t = QLabel("Platform Settings")
        cs_t.setProperty("class", "SectionTitle")
        cs_lay.addWidget(cs_t)

        t_row1 = QHBoxLayout()
        t_row1.addWidget(QLabel("Dark Mode (Neo Noir)"))
        t_row1.addStretch()
        self.dash_theme_toggle = ToggleSwitch(checked=True)
        if self.on_toggle_theme:
            self.dash_theme_toggle.toggled_theme.connect(self.on_toggle_theme)
        t_row1.addWidget(self.dash_theme_toggle)

        t_row2 = QHBoxLayout()
        t_row2.addWidget(QLabel("Real-Time Hardware Telemetry"))
        t_row2.addStretch()
        self.dash_mon_toggle = ToggleSwitch(checked=True)
        t_row2.addWidget(self.dash_mon_toggle)

        t_row3 = QHBoxLayout()
        t_row3.addWidget(QLabel("Reduced Motion"))
        t_row3.addStretch()
        self.dash_motion_toggle = ToggleSwitch(checked=MOTION.reduced_motion)
        self.dash_motion_toggle.toggled.connect(self._on_reduced_motion)
        t_row3.addWidget(self.dash_motion_toggle)

        cs_lay.addLayout(t_row1)
        cs_lay.addLayout(t_row2)
        cs_lay.addLayout(t_row3)
        cs_lay.addStretch()

        mid_row.addWidget(c_algo, 1)
        mid_row.addWidget(c_opt, 1)
        mid_row.addWidget(c_set, 1)
        root.addLayout(mid_row)

        # BOTTOM CARD: Recent Experiments + Empty State
        rec_card = QFrame()
        rec_card.setProperty("class", "Card")
        rec_lay = QVBoxLayout(rec_card)
        rec_lay.setContentsMargins(16, 12, 16, 12)

        hdr = QHBoxLayout()
        lbl_r = QLabel("Recent Experiments")
        lbl_r.setProperty("class", "SectionTitle")
        btn_hist = QPushButton("View Archive  ›")
        btn_hist.setCursor(Qt.PointingHandCursor)
        btn_hist.clicked.connect(lambda: self.on_navigate(5))
        hdr.addWidget(lbl_r)
        hdr.addStretch()
        hdr.addWidget(btn_hist)
        rec_lay.addLayout(hdr)

        self.recent_stack = QStackedWidget()
        self.empty_recent = EmptyStateWidget(
            "No Experiments Recorded Yet",
            "Configure and run an experiment in Screen 3 to inspect execution times, speedup, and worker metrics here.",
            icon_text="◈",
        )
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels([
            "ID", "Timestamp", "Algorithm", "Mode", "Size", "Workers", "Time (s)", "Speedup"
        ])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.cellDoubleClicked.connect(self._on_row_double_click)

        self.recent_stack.addWidget(self.empty_recent)
        self.recent_stack.addWidget(self.table)
        rec_lay.addWidget(self.recent_stack)

        root.addWidget(rec_card, stretch=1)
        self.refresh_hardware()

    @staticmethod
    def _on_reduced_motion(enabled: bool) -> None:
        MOTION.reduced_motion = enabled

    def set_user_name(self, name: str) -> None:
        self._user_name = name
        self.lbl_user.setText(name)

    def set_theme(self, is_dark: bool) -> None:
        self.hero_card.set_theme(is_dark)
        self.gauge_cpu.set_theme(is_dark)
        self.gauge_ram.set_theme(is_dark)
        self.sparkline.set_theme(is_dark)
        self.dash_theme_toggle.blockSignals(True)
        self.dash_theme_toggle.setChecked(is_dark)
        self.dash_theme_toggle._thumb_pos = 24.0 if is_dark else 3.0
        self.dash_theme_toggle.update()
        self.dash_theme_toggle.blockSignals(False)

    def refresh_hardware(self) -> None:
        hw = SystemMonitor.hardware_info()
        self.lbl_cores.setText(f"{hw['physical_cores']} Physical / {hw['logical_cores']} Logical")
        self.lbl_ram_sub.setText(f"{hw['total_ram_gb']} GB Total ({hw['available_ram_gb']} GB Free)")
        self.gauge_cpu.set_value(hw["cpu_pct"])
        self.gauge_ram.set_value(hw["ram_used_pct"])
        if self.dash_mon_toggle.isChecked():
            self.sparkline.push_value(hw["cpu_pct"])
            self.lbl_spark_val.setText(f"CPU {hw['cpu_pct']:.1f}%  •  RAM {hw['ram_used_pct']:.1f}%")

    def refresh_recent_experiments(self, experiments: List[ExperimentResult]) -> None:
        self._recent = experiments[:8]
        if not self._recent:
            self.recent_stack.setCurrentIndex(0)
            return
        self.recent_stack.setCurrentIndex(1)
        self.table.setRowCount(len(self._recent))
        for r, exp in enumerate(self._recent):
            c = exp.config
            algo_txt = c.algorithm.value
            if c.algorithm == AlgorithmType.GRAPH:
                algo_txt = f"Graph ({c.graph_sub_algorithm.value.split('(')[0].strip()})"
            sp_txt = f"{exp.speedup:.2f}x" if exp.speedup is not None else "—"
            vals = [
                exp.experiment_id,
                exp.timestamp,
                algo_txt,
                c.execution_mode.value,
                f"{c.dataset_size:,}",
                str(c.num_workers),
                f"{exp.execution_time_sec:.3f}",
                sp_txt,
            ]
            for col, v in enumerate(vals):
                item = QTableWidgetItem(v)
                item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(r, col, item)

    def _on_row_double_click(self, row: int, _col: int) -> None:
        if 0 <= row < len(self._recent):
            self.on_open_history_item(self._recent[row])
