"""Main Application Window with Neo's Noir / Arctic Light themes, animated transitions, and User Profile."""
from __future__ import annotations

from typing import Callable, List, Optional
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.controller import ExperimentController
from core.models import AlgorithmType, ExperimentConfig, ExperimentResult, ProgressSnapshot
from gui.algorithm_selection import AlgorithmSelectionScreen
from gui.dashboard import DashboardScreen
from gui.execution_monitor import ExecutionMonitorScreen
from gui.experiment_config import ExperimentConfigScreen
from gui.experiment_history import ExperimentHistoryScreen
from gui.performance_comparison import PerformanceComparisonScreen
from gui.smart_insights import SmartInsightsScreen
from gui.styles import build_stylesheet
from gui.motion import ToastNotification
from gui.widgets import AnimatedStackedWidget, ToggleSwitch
from monitoring.system_monitor import SystemMonitor
from optimization.chunk_optimizer import ChunkBenchmarkRow, run_chunk_size_benchmark
from optimization.load_balancer import LoadBalanceComparison, run_load_balancing_benchmark
from storage.user_session import UserProfile, load_user_profile, save_user_profile


class SingleExperimentThread(QThread):
    progress_sig = Signal(object)
    finished_sig = Signal(object)
    error_sig = Signal(str)

    def __init__(self, controller: ExperimentController, config: ExperimentConfig) -> None:
        super().__init__()
        self.controller = controller
        self.config = config

    def run(self) -> None:
        try:
            res = self.controller.run_experiment(
                self.config,
                progress_cb=lambda snap: self.progress_sig.emit(snap),
            )
            self.finished_sig.emit(res)
        except Exception as exc:
            self.error_sig.emit(str(exc))


class ComparisonThread(QThread):
    progress_sig = Signal(object)
    finished_sig = Signal(list)
    error_sig = Signal(str)

    def __init__(self, controller: ExperimentController, config: ExperimentConfig) -> None:
        super().__init__()
        self.controller = controller
        self.config = config

    def run(self) -> None:
        try:
            results = self.controller.run_three_mode_comparison(
                self.config,
                progress_cb=lambda snap: self.progress_sig.emit(snap),
            )
            self.finished_sig.emit(results)
        except Exception as exc:
            self.error_sig.emit(str(exc))


class ChunkSweepThread(QThread):
    log_sig = Signal(str)
    finished_sig = Signal(list)
    error_sig = Signal(str)

    def __init__(self, controller: ExperimentController, config: ExperimentConfig) -> None:
        super().__init__()
        self.controller = controller
        self.config = config

    def run(self) -> None:
        try:
            dataset = self.controller.prepare_dataset(self.config)
            rows = run_chunk_size_benchmark(
                self.config,
                dataset,
                progress_cb=lambda i, tot, ch: self.log_sig.emit(f"Chunk Sweep [{i}/{tot}]: testing chunk_size={ch:,}..."),
            )
            self.finished_sig.emit(rows)
        except Exception as exc:
            self.error_sig.emit(str(exc))


class LoadBalanceThread(QThread):
    log_sig = Signal(str)
    finished_sig = Signal(object)
    error_sig = Signal(str)

    def __init__(self, num_workers: int) -> None:
        super().__init__()
        self.num_workers = num_workers

    def run(self) -> None:
        try:
            cmp = run_load_balancing_benchmark(
                num_workers=self.num_workers,
                progress_cb=lambda msg: self.log_sig.emit(msg),
            )
            self.finished_sig.emit(cmp)
        except Exception as exc:
            self.error_sig.emit(str(exc))


class MainWindow(QMainWindow):
    """Main desktop shell hosting sidebar navigation, theme switcher, user profile, and 6 screens."""

    def __init__(
        self,
        user_profile: Optional[UserProfile] = None,
        on_logout: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__()
        self.user_profile = user_profile or load_user_profile()
        if not self.user_profile.display_name:
            self.user_profile.display_name = "Researcher"
        if not self.user_profile.email:
            self.user_profile.email = "local@pdcs.studio"
        self.on_logout = on_logout
        self._theme = self.user_profile.theme if self.user_profile.theme in ("dark", "light") else "dark"

        self.setWindowTitle("PDCS Studio — Parallel & Distributed Computing System")
        self.resize(1400, 880)

        self.controller = ExperimentController()
        self._last_config = ExperimentConfig()
        self._active_thread: Optional[QThread] = None

        self._init_ui()
        self.apply_theme(self._theme)
        self._reload_all_data()

        self._hw_timer = QTimer(self)
        self._hw_timer.timeout.connect(self._update_sidebar_hw)
        self._hw_timer.start(2200)

    def _init_ui(self) -> None:
        central = QWidget()
        central.setObjectName("RootWindow")
        self.setCentralWidget(central)
        main_lay = QHBoxLayout(central)
        main_lay.setContentsMargins(0, 0, 0, 0)
        main_lay.setSpacing(0)

        # SIDEBAR
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(250)
        sb_lay = QVBoxLayout(sidebar)
        sb_lay.setContentsMargins(14, 18, 14, 14)
        sb_lay.setSpacing(6)

        brand_row = QHBoxLayout()
        orb = QLabel("⚛")
        orb.setFixedSize(28, 28)
        orb.setAlignment(Qt.AlignCenter)
        orb.setStyleSheet(
            "background-color: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #2563eb, stop:1 #7c3aed);"
            "color: #ffffff; border-radius: 14px; font-size: 15px;"
        )
        brand = QLabel("PDCS STELLAR")
        brand.setStyleSheet("font-size: 16px; font-weight: 900; letter-spacing: 1px;")
        badge = QLabel("PRO")
        badge.setStyleSheet(
            "background-color: #10b981; color: #ffffff; font-size: 10px; "
            "font-weight: 800; padding: 2px 7px; border-radius: 6px;"
        )
        brand_row.addWidget(orb)
        brand_row.addWidget(brand)
        brand_row.addWidget(badge)
        brand_row.addStretch()
        sb_lay.addLayout(brand_row)

        sb_lay.addSpacing(12)
        lbl_main = QLabel("MAIN CLUSTER")
        lbl_main.setProperty("class", "Muted")
        lbl_main.setStyleSheet("font-size: 10.5px; font-weight: 800; letter-spacing: 0.8px; padding-left: 6px;")
        sb_lay.addWidget(lbl_main)

        self.nav_buttons: List[QPushButton] = []
        nav_labels = [
            "🏠  Home Dashboard",
            "🧠  Algorithm Selection",
            "⚙️  Experiment Config",
            "📡  Execution Monitor",
            "📊  Performance Charts",
            "🗂️  Experiment History",
            "✨  Smart Insights",
        ]
        for idx, text in enumerate(nav_labels):
            if idx == 3:
                sb_lay.addSpacing(10)
                lbl_an = QLabel("TELEMETRY & ANALYTICS")
                lbl_an.setProperty("class", "Muted")
                lbl_an.setStyleSheet("font-size: 10.5px; font-weight: 800; letter-spacing: 0.8px; padding-left: 6px;")
                sb_lay.addWidget(lbl_an)
            btn = QPushButton(text)
            btn.setProperty("class", "NavBtn")
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, i=idx: self.navigate_to(i))
            self.nav_buttons.append(btn)
            sb_lay.addWidget(btn)

        sb_lay.addStretch()

        # Theme Selector Card in Sidebar (just like "Themes: Neo's Noir" in screenshot)
        theme_card = QFrame()
        theme_card.setProperty("class", "Card")
        tc_lay = QVBoxLayout(theme_card)
        tc_lay.setContentsMargins(10, 10, 10, 10)
        tc_lay.setSpacing(6)
        lbl_th = QLabel("Themes")
        lbl_th.setProperty("class", "Muted")
        self.cmb_theme = QComboBox()
        self.cmb_theme.addItem("Neo's Noir (Dark)", "dark")
        self.cmb_theme.addItem("Arctic Light", "light")
        self.cmb_theme.setCurrentIndex(0 if self._theme == "dark" else 1)
        self.cmb_theme.currentIndexChanged.connect(
            lambda _i: self.apply_theme(self.cmb_theme.currentData())
        )
        tc_lay.addWidget(lbl_th)
        tc_lay.addWidget(self.cmb_theme)
        sb_lay.addWidget(theme_card)

        # Live Hardware Footer
        hw_card = QFrame()
        hw_card.setProperty("class", "Card")
        hw_lay = QVBoxLayout(hw_card)
        hw_lay.setContentsMargins(10, 10, 10, 10)
        hw_lay.setSpacing(3)
        self.lbl_sb_stats = QLabel("--")
        self.lbl_sb_stats.setProperty("class", "Muted")
        self.lbl_sb_stats.setWordWrap(True)
        hw_lay.addWidget(self.lbl_sb_stats)
        sb_lay.addWidget(hw_card)

        if self.on_logout:
            btn_logout = QPushButton("🚪  Sign Out")
            btn_logout.setCursor(Qt.PointingHandCursor)
            btn_logout.clicked.connect(self._handle_logout)
            sb_lay.addWidget(btn_logout)

        # RIGHT CONTENT AREA
        right_col = QVBoxLayout()
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.setSpacing(0)

        top_bar = QFrame()
        top_bar.setObjectName("TopBar")
        top_bar.setFixedHeight(60)
        tb_lay = QHBoxLayout(top_bar)
        tb_lay.setContentsMargins(20, 8, 20, 8)
        tb_lay.setSpacing(14)

        title_wrap = QVBoxLayout()
        title_wrap.setSpacing(0)
        lbl_sub_top = QLabel("PDCS Workspace")
        lbl_sub_top.setProperty("class", "Muted")
        self.lbl_top_title = QLabel("Home")
        self.lbl_top_title.setStyleSheet("font-size: 16px; font-weight: 800;")
        title_wrap.addWidget(lbl_sub_top)
        title_wrap.addWidget(self.lbl_top_title)

        self.lbl_top_badge = QLabel("● Engine: Ready")
        self.lbl_top_badge.setStyleSheet("color: #10b981; font-weight: 700; font-size: 12px;")

        # Top Bar Theme Toggle Switch
        self.lbl_top_mode = QLabel("Dark Mode")
        self.lbl_top_mode.setProperty("class", "Muted")
        self.top_theme_toggle = ToggleSwitch(checked=(self._theme == "dark"))
        self.top_theme_toggle.toggled_theme.connect(
            lambda is_dark: self.apply_theme("dark" if is_dark else "light")
        )

        # User Profile Pill (Avatar + Email + Name)
        profile_pill = QFrame()
        profile_pill.setProperty("class", "Card")
        pp_lay = QHBoxLayout(profile_pill)
        pp_lay.setContentsMargins(8, 4, 12, 4)
        pp_lay.setSpacing(8)
        avatar = QLabel(self.user_profile.initials)
        avatar.setFixedSize(30, 30)
        avatar.setAlignment(Qt.AlignCenter)
        avatar.setStyleSheet(
            "background-color: #10b981; color: #ffffff; border-radius: 15px; font-weight: 800; font-size: 11px;"
        )
        p_txt = QVBoxLayout()
        p_txt.setSpacing(0)
        lbl_p_email = QLabel(self.user_profile.email)
        lbl_p_email.setProperty("class", "Muted")
        lbl_p_email.setStyleSheet("font-size: 10.5px;")
        lbl_p_name = QLabel(self.user_profile.display_name)
        lbl_p_name.setStyleSheet("font-weight: 700; font-size: 12px;")
        p_txt.addWidget(lbl_p_email)
        p_txt.addWidget(lbl_p_name)
        pp_lay.addWidget(avatar)
        pp_lay.addLayout(p_txt)

        tb_lay.addLayout(title_wrap)
        tb_lay.addSpacing(12)
        tb_lay.addWidget(self.lbl_top_badge)
        tb_lay.addStretch()
        tb_lay.addWidget(self.lbl_top_mode)
        tb_lay.addWidget(self.top_theme_toggle)
        tb_lay.addWidget(profile_pill)

        # Animated Stacked Widget for smooth transitions
        self.stack = AnimatedStackedWidget()
        self.screen_dashboard = DashboardScreen(
            on_navigate=self.navigate_to,
            on_open_history_item=self._open_experiment_in_comparison,
            on_toggle_theme=lambda is_dark: self.apply_theme("dark" if is_dark else "light"),
        )
        self.screen_dashboard.set_user_name(self.user_profile.display_name)
        self.screen_algo = AlgorithmSelectionScreen(on_configure_algorithm=self._configure_algorithm)
        self.screen_config = ExperimentConfigScreen(
            on_run_single=self._start_single_experiment,
            on_run_comparison=self._start_three_mode_comparison,
            on_run_chunk_sweep=self._start_chunk_sweep,
            on_run_load_balance=self._start_load_balance_benchmark,
        )
        self.screen_monitor = ExecutionMonitorScreen(
            on_start_last=lambda: self._start_single_experiment(self.screen_config.build_config()),
            on_stop=self._stop_running,
            on_simulate_failure=self._trigger_fault,
            on_view_comparison=lambda: self.navigate_to(4),
        )
        self.screen_compare = PerformanceComparisonScreen()
        self.screen_history = ExperimentHistoryScreen(
            repository=self.controller.repository,
            on_compare_selected=self._compare_selected_experiments,
            on_notify=self.notify,
        )
        self.screen_insights = SmartInsightsScreen()

        for scr in [
            self.screen_dashboard,
            self.screen_algo,
            self.screen_config,
            self.screen_monitor,
            self.screen_compare,
            self.screen_history,
            self.screen_insights,
        ]:
            self.stack.addWidget(scr)

        right_col.addWidget(top_bar)
        right_col.addWidget(self.stack, stretch=1)

        main_lay.addWidget(sidebar)
        main_lay.addLayout(right_col, stretch=1)
        self.toast = ToastNotification(self)
        self.navigate_to(0, animated=False)
        self._update_sidebar_hw()

    def notify(self, message: str, level: str = "info") -> None:
        self.toast.show_message(message, level=level)

    def apply_theme(self, theme: str) -> None:
        self._theme = theme if theme in ("dark", "light") else "dark"
        is_dark = self._theme == "dark"
        self.setStyleSheet(build_stylesheet(self._theme))
        self.lbl_top_mode.setText("Dark Mode" if is_dark else "Light Mode")

        # Sync theme controls without recursive signals
        self.cmb_theme.blockSignals(True)
        self.cmb_theme.setCurrentIndex(0 if is_dark else 1)
        self.cmb_theme.blockSignals(False)

        self.top_theme_toggle.blockSignals(True)
        self.top_theme_toggle.setChecked(is_dark)
        self.top_theme_toggle._thumb_pos = 24.0 if is_dark else 3.0
        self.top_theme_toggle.update()
        self.top_theme_toggle.blockSignals(False)

        self.screen_dashboard.set_theme(is_dark)
        self.screen_algo.set_theme(is_dark)
        self.screen_monitor.set_theme(is_dark)
        self.screen_compare.set_theme(is_dark)
        self.screen_insights.set_theme(is_dark)

        self.user_profile.theme = self._theme
        if self.user_profile.remember_me:
            save_user_profile(self.user_profile)

    def navigate_to(self, index: int, animated: bool = True) -> None:
        titles = [
            "Home Dashboard",
            "Algorithm Selection",
            "Experiment Configuration",
            "Execution Monitoring",
            "Performance Comparison",
            "Experiment History",
            "Smart Experiment Insights",
        ]
        if animated:
            self.stack.setCurrentIndexAnimated(index)
        else:
            self.stack.setCurrentIndex(index)
        self.lbl_top_title.setText(titles[index])
        for i, btn in enumerate(self.nav_buttons):
            btn.setProperty("active", "true" if i == index else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _update_sidebar_hw(self) -> None:
        hw = SystemMonitor.hardware_info()
        self.lbl_sb_stats.setText(
            f"Cores: {hw['physical_cores']}P / {hw['logical_cores']}L\n"
            f"CPU: {hw['cpu_pct']:.1f}%  |  RAM: {hw['ram_used_pct']:.1f}%"
        )
        if self.stack.currentIndex() == 0:
            self.screen_dashboard.refresh_hardware()

    def _reload_all_data(self, focus_exp: Optional[ExperimentResult] = None) -> None:
        exps = self.screen_history.reload()
        self.screen_dashboard.refresh_recent_experiments(exps)
        self.screen_compare.set_experiments(exps, focus_exp=focus_exp)
        self.screen_insights.set_experiments(exps, focus_exp=focus_exp)

    def _configure_algorithm(self, algo: AlgorithmType) -> None:
        self.screen_config.set_algorithm(algo)
        self.navigate_to(2)

    def _guard_not_running(self) -> bool:
        if self._active_thread is not None and self._active_thread.isRunning():
            QMessageBox.warning(self, "Experiment Running", "An experiment or benchmark is already running. Stop it or wait for completion.")
            return False
        return True

    def _start_single_experiment(self, config: ExperimentConfig) -> None:
        if not self._guard_not_running():
            return
        self._last_config = config
        self.navigate_to(3)
        self.screen_monitor.set_running_state(True, config.execution_mode)
        self.lbl_top_badge.setText(f"● Running: {config.execution_mode.value}")
        self.notify(f"Started {config.algorithm.value} ({config.execution_mode.value})", "info")

        t = SingleExperimentThread(self.controller, config)
        t.progress_sig.connect(self.screen_monitor.update_snapshot)
        t.finished_sig.connect(self._on_single_finished)
        t.error_sig.connect(self._on_worker_error)
        self._active_thread = t
        t.start()

    def _on_single_finished(self, res: ExperimentResult) -> None:
        self.screen_monitor.set_running_state(False)
        self.screen_monitor.show_finished_result(res)
        self.lbl_top_badge.setText("● Engine: Ready")
        self._reload_all_data(focus_exp=res)
        if res.fault_recovery and res.fault_recovery.failure_simulated:
            self.notify(
                f"Worker crash recovered ({res.fault_recovery.recovered_tasks} tasks) & run completed.",
                "warning",
            )
        else:
            self.notify(f"Experiment {res.experiment_id} {res.status} in {res.execution_time_sec:.2f}s", "success")

    def _start_three_mode_comparison(self, config: ExperimentConfig) -> None:
        if not self._guard_not_running():
            return
        self._last_config = config
        self.navigate_to(3)
        self.screen_monitor.set_running_state(True, config.execution_mode)
        self.screen_monitor.append_log("Running full 3-mode comparison: Sequential -> Multiprocessing -> Dask Distributed...")
        self.lbl_top_badge.setText("● Running: 3-Mode Comparison")

        t = ComparisonThread(self.controller, config)
        t.progress_sig.connect(self.screen_monitor.update_snapshot)
        t.finished_sig.connect(self._on_comparison_finished)
        t.error_sig.connect(self._on_worker_error)
        self._active_thread = t
        t.start()

    def _on_comparison_finished(self, results: List[ExperimentResult]) -> None:
        self.screen_monitor.set_running_state(False)
        self.lbl_top_badge.setText("● Engine: Ready")
        if results:
            self.screen_monitor.show_finished_result(results[-1])
        self._reload_all_data(focus_exp=results[-1] if results else None)
        if results:
            self.screen_compare.set_experiments(results, focus_exp=results[-1])
            self.navigate_to(4)

    def _start_chunk_sweep(self, config: ExperimentConfig) -> None:
        if not self._guard_not_running():
            return
        self.navigate_to(3)
        self.screen_monitor.set_running_state(True, config.execution_mode)
        self.screen_monitor.append_log("Starting Chunk-Size Optimization Sweep (100, 1,000, 10,000, 50,000)...")
        self.lbl_top_badge.setText("● Running: Chunk Sweep")

        t = ChunkSweepThread(self.controller, config)
        t.log_sig.connect(self.screen_monitor.append_log)
        t.finished_sig.connect(self._on_chunk_sweep_finished)
        t.error_sig.connect(self._on_worker_error)
        self._active_thread = t
        t.start()

    def _on_chunk_sweep_finished(self, rows: List[ChunkBenchmarkRow]) -> None:
        self.screen_monitor.set_running_state(False)
        self.screen_monitor.progress.setValue(100)
        self.lbl_top_badge.setText("● Engine: Ready")
        for r in rows:
            self.screen_monitor.append_log(
                f"Chunk={r.chunk_size:,} | Tasks={r.total_tasks} | Time={r.execution_time_sec:.3f}s | "
                f"CreateOv={r.task_creation_overhead_sec:.3f}s | CommOv={r.communication_overhead_sec:.3f}s | Util={r.worker_utilization_pct:.1f}%"
            )
        self.screen_compare.set_chunk_sweep_result(rows)
        self.navigate_to(4)

    def _start_load_balance_benchmark(self, num_workers: int) -> None:
        if not self._guard_not_running():
            return
        self.navigate_to(3)
        self.screen_monitor.set_running_state(True)
        self.screen_monitor.append_log(f"Running Load Balancing Before/After Benchmark ({max(2, num_workers)} workers)...")
        self.lbl_top_badge.setText("● Running: Load Balancing")

        t = LoadBalanceThread(num_workers)
        t.log_sig.connect(self.screen_monitor.append_log)
        t.finished_sig.connect(self._on_lb_finished)
        t.error_sig.connect(self._on_worker_error)
        self._active_thread = t
        t.start()

    def _on_lb_finished(self, cmp: LoadBalanceComparison) -> None:
        self.screen_monitor.set_running_state(False)
        self.screen_monitor.progress.setValue(100)
        self.lbl_top_badge.setText("● Engine: Ready")
        self.screen_monitor.append_log(
            f"Before ({cmp.before_strategy}): {cmp.before_time_sec:.3f}s | Imbalance={cmp.before_imbalance_pct:.1f}%\n"
            f"After ({cmp.after_strategy}): {cmp.after_time_sec:.3f}s | Imbalance={cmp.after_imbalance_pct:.1f}% | "
            f"Improvement={cmp.improvement_pct:.1f}%"
        )
        self.screen_compare.set_load_balance_result(cmp)
        self.navigate_to(4)

    def _stop_running(self) -> None:
        self.controller.request_stop()
        self.screen_monitor.append_log("Stop requested — terminating active tasks cleanly...")

    def _trigger_fault(self) -> None:
        ok = self.controller.trigger_dask_worker_failure()
        if ok:
            self.screen_monitor.append_log("Manual worker crash signal sent to active Dask cluster!", level="warning")
            self.notify("Worker crash signal sent to Dask cluster.", "warning")

    def _on_worker_error(self, msg: str) -> None:
        self.screen_monitor.set_running_state(False)
        self.lbl_top_badge.setText("● Engine: Error")
        self.screen_monitor.append_log(f"[ERROR] {msg}", level="error")
        self.notify(f"Execution error: {msg}", "error")
        QMessageBox.critical(self, "Execution Error", msg)

    def _open_experiment_in_comparison(self, exp: ExperimentResult) -> None:
        self.screen_compare.set_experiments(self.controller.repository.list_all(limit=100), focus_exp=exp)
        self.navigate_to(4)

    def _compare_selected_experiments(self, exps: List[ExperimentResult]) -> None:
        self.screen_compare.set_experiments(exps, focus_exp=exps[0])
        self.navigate_to(4)

    def _handle_logout(self) -> None:
        if not self._guard_not_running():
            return
        self.close()
        if self.on_logout:
            self.on_logout()
