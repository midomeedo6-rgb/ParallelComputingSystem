"""Screen 3: Experiment Configuration with responsive 2-column grid and pinned sticky bottom action bar."""
from __future__ import annotations

import os
from typing import Callable, Optional
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.models import (
    AlgorithmType,
    ExecutionMode,
    ExperimentConfig,
    GraphSubAlgorithm,
    SchedulingStrategy,
)
from data.dataset_loader import DatasetValidationError, load_graph_dataset, load_kmeans_dataset
from monitoring.system_monitor import SystemMonitor


class ExperimentConfigScreen(QWidget):
    """Screen 3: Cleanly spaced configuration form with non-overlapping pinned bottom CTA bar."""

    def __init__(
        self,
        on_run_single: Callable[[ExperimentConfig], None],
        on_run_comparison: Callable[[ExperimentConfig], None],
        on_run_chunk_sweep: Callable[[ExperimentConfig], None],
        on_run_load_balance: Callable[[int], None],
    ) -> None:
        super().__init__()
        self.on_run_single = on_run_single
        self.on_run_comparison = on_run_comparison
        self.on_run_chunk_sweep = on_run_chunk_sweep
        self.on_run_load_balance = on_run_load_balance
        self._uploaded_path: Optional[str] = None
        self._init_ui()

    def _init_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Scrollable form body
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        root = QVBoxLayout(container)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(16)

        hdr = QLabel("Experiment Configuration")
        hdr.setProperty("class", "PageTitle")
        sub = QLabel(
            "Configure dataset source, algorithm hyperparameters, worker concurrency, "
            "chunk size, scheduling policy, and Dask fault tolerance."
        )
        sub.setProperty("class", "Muted")
        sub.setWordWrap(True)
        root.addWidget(hdr)
        root.addWidget(sub)

        grid = QHBoxLayout()
        grid.setSpacing(18)

        # PANEL 1: Algorithm & Dataset Settings
        left_card = QFrame()
        left_card.setProperty("class", "Card")
        left_lay = QVBoxLayout(left_card)
        left_lay.setContentsMargins(20, 18, 20, 18)
        left_lay.setSpacing(14)

        lbl_l = QLabel("1. Algorithm & Dataset Settings")
        lbl_l.setProperty("class", "SectionTitle")
        left_lay.addWidget(lbl_l)

        form_l = self._make_form()
        self.txt_name = QLineEdit()
        self.txt_name.setPlaceholderText("Optional custom experiment label...")

        self.cmb_algo = QComboBox()
        for a in AlgorithmType:
            self.cmb_algo.addItem(a.value, a)
        self.cmb_algo.currentIndexChanged.connect(self._on_algo_changed)

        self.spin_size = QSpinBox()
        self.spin_size.setRange(100, 20_000_000)
        self.spin_size.setSingleStep(10_000)
        self.spin_size.setValue(10_000)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(8)
        self.preset_btns: list[QPushButton] = []
        for idx in range(3):
            b = QPushButton("Preset")
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _c=False, i=idx: self._apply_size_preset(i))
            self.preset_btns.append(b)
            preset_row.addWidget(b)

        # Dataset Upload Box
        upload_box = QFrame()
        upload_box.setProperty("class", "Card")
        ub_lay = QVBoxLayout(upload_box)
        ub_lay.setContentsMargins(12, 10, 12, 10)
        ub_lay.setSpacing(6)
        self.lbl_dataset_src = QLabel("Source: Synthetic Generator")
        self.lbl_dataset_src.setStyleSheet("font-weight: 600;")
        lbl_fmt = QLabel("Supported formats: CSV, NPY, EDGELIST, JSON")
        lbl_fmt.setProperty("class", "Muted")
        upload_btns = QHBoxLayout()
        upload_btns.setSpacing(8)
        btn_upload = QPushButton("Upload Dataset...")
        btn_upload.setCursor(Qt.PointingHandCursor)
        btn_upload.clicked.connect(self._browse_dataset)
        btn_clear_ds = QPushButton("Use Synthetic")
        btn_clear_ds.setCursor(Qt.PointingHandCursor)
        btn_clear_ds.clicked.connect(self._clear_dataset)
        upload_btns.addWidget(btn_upload)
        upload_btns.addWidget(btn_clear_ds)
        ub_lay.addWidget(self.lbl_dataset_src)
        ub_lay.addWidget(lbl_fmt)
        ub_lay.addLayout(upload_btns)

        form_l.addRow("Experiment Name:", self.txt_name)
        form_l.addRow("Algorithm Suite:", self.cmb_algo)
        form_l.addRow("Dataset Size:", self.spin_size)
        form_l.addRow("Scale Presets:", preset_row)
        form_l.addRow("Dataset Source:", upload_box)
        left_lay.addLayout(form_l)

        # Dynamic Algorithm Parameters Stack
        self.algo_stack = QStackedWidget()
        self.algo_stack.addWidget(self._build_kmeans_panel())
        self.algo_stack.addWidget(self._build_graph_panel())
        self.algo_stack.addWidget(self._build_mc_panel())
        left_lay.addWidget(self.algo_stack)
        left_lay.addStretch()

        # PANEL 2: Execution Engine & Advanced Parameters
        right_card = QFrame()
        right_card.setProperty("class", "Card")
        right_lay = QVBoxLayout(right_card)
        right_lay.setContentsMargins(20, 18, 20, 18)
        right_lay.setSpacing(14)

        lbl_r = QLabel("2. Execution Engine & Advanced Parameters")
        lbl_r.setProperty("class", "SectionTitle")
        right_lay.addWidget(lbl_r)

        form_r = self._make_form()

        self.cmb_mode = QComboBox()
        for m in ExecutionMode:
            self.cmb_mode.addItem(m.value, m)
        self.cmb_mode.currentIndexChanged.connect(self._on_mode_changed)

        logical_cores = SystemMonitor.hardware_info()["logical_cores"]
        self.spin_workers = QSpinBox()
        self.spin_workers.setRange(1, max(16, logical_cores * 2))
        self.spin_workers.setValue(min(4, logical_cores))
        self.spin_workers.setToolTip("Number of parallel worker processes (Multiprocessing or Dask).")

        self.spin_chunk = QSpinBox()
        self.spin_chunk.setRange(10, 5_000_000)
        self.spin_chunk.setValue(1_000)
        self.spin_chunk.setToolTip("Number of records/nodes per distributed task chunk.")

        chunk_pills = QHBoxLayout()
        chunk_pills.setSpacing(8)
        for ch_val in [100, 1_000, 10_000, 50_000]:
            b = QPushButton(f"{ch_val:,}")
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _c=False, v=ch_val: self.spin_chunk.setValue(v))
            chunk_pills.addWidget(b)

        self.cmb_sched = QComboBox()
        for s in SchedulingStrategy:
            self.cmb_sched.addItem(s.value, s)
        self.cmb_sched.setToolTip("Static assigns blocks upfront; Dynamic/Load-Balanced dispatches on worker availability.")

        self.spin_reps = QSpinBox()
        self.spin_reps.setRange(1, 10)
        self.spin_reps.setValue(1)

        self.spin_seed = QSpinBox()
        self.spin_seed.setRange(0, 999_999)
        self.spin_seed.setValue(42)

        form_r.addRow("Execution Mode:", self.cmb_mode)
        form_r.addRow("Number of Workers:", self.spin_workers)
        form_r.addRow("Chunk Size:", self.spin_chunk)
        form_r.addRow("Chunk Presets:", chunk_pills)
        form_r.addRow("Task Scheduling:", self.cmb_sched)
        form_r.addRow("Repetitions:", self.spin_reps)
        form_r.addRow("Random Seed:", self.spin_seed)
        right_lay.addLayout(form_r)

        # Restrained Fault Tolerance Box
        ft_box = QFrame()
        ft_box.setProperty("class", "Card")
        ft_lay = QVBoxLayout(ft_box)
        ft_lay.setContentsMargins(14, 12, 14, 12)
        ft_lay.setSpacing(8)
        ft_hdr = QLabel("Fault Tolerance (Dask Distributed)")
        ft_hdr.setStyleSheet("font-weight: 700; font-size: 12.5px;")
        self.chk_fault = QCheckBox("Simulate Dask Worker Crash & Task Recovery")
        self.chk_fault.setEnabled(False)
        ft_row = QHBoxLayout()
        ft_row.addWidget(QLabel("Trigger crash after completed tasks:"))
        self.spin_fail_after = QSpinBox()
        self.spin_fail_after.setRange(1, 500)
        self.spin_fail_after.setValue(2)
        self.spin_fail_after.setEnabled(False)
        self.chk_fault.toggled.connect(self.spin_fail_after.setEnabled)
        ft_row.addWidget(self.spin_fail_after)
        ft_lay.addWidget(ft_hdr)
        ft_lay.addWidget(self.chk_fault)
        ft_lay.addLayout(ft_row)
        right_lay.addWidget(ft_box)

        note_box = QLabel(
            "Tip: Use 'Compare All 3 Modes' to run Sequential, Multiprocessing, and Dask Distributed "
            "on identical data so Speedup (Ts/Tp) and Parallel Efficiency (S/P) are computed automatically."
        )
        note_box.setProperty("class", "Muted")
        note_box.setWordWrap(True)
        right_lay.addWidget(note_box)
        right_lay.addStretch()

        grid.addWidget(left_card, 1)
        grid.addWidget(right_card, 1)
        root.addLayout(grid)

        scroll.setWidget(container)
        outer.addWidget(scroll, stretch=1)

        # DEDICATED PINNED BOTTOM ACTION BAR (never overlaps or clips)
        act_bar = QFrame()
        act_bar.setObjectName("ActionBar")
        act_lay = QHBoxLayout(act_bar)
        act_lay.setContentsMargins(24, 12, 24, 12)
        act_lay.setSpacing(12)

        btn_run = QPushButton("Run Configured Experiment")
        btn_run.setProperty("class", "Primary")
        btn_run.setMinimumHeight(40)
        btn_run.setCursor(Qt.PointingHandCursor)
        btn_run.clicked.connect(self._handle_run_single)

        btn_cmp = QPushButton("Compare All 3 Modes (Seq + MP + Dask)")
        btn_cmp.setProperty("class", "Success")
        btn_cmp.setMinimumHeight(40)
        btn_cmp.setCursor(Qt.PointingHandCursor)
        btn_cmp.clicked.connect(self._handle_run_comparison)

        btn_chunk = QPushButton("Run Chunk-Size Sweep")
        btn_chunk.setProperty("class", "Warning")
        btn_chunk.setMinimumHeight(40)
        btn_chunk.setCursor(Qt.PointingHandCursor)
        btn_chunk.clicked.connect(self._handle_chunk_sweep)

        btn_lb = QPushButton("Run Load-Balancing Benchmark")
        btn_lb.setMinimumHeight(40)
        btn_lb.setCursor(Qt.PointingHandCursor)
        btn_lb.clicked.connect(lambda: self.on_run_load_balance(self.spin_workers.value()))

        act_lay.addWidget(btn_run, 2)
        act_lay.addWidget(btn_cmp, 2)
        act_lay.addWidget(btn_chunk, 1)
        act_lay.addWidget(btn_lb, 1)
        outer.addWidget(act_bar)

        self._on_algo_changed(0)
        self._on_mode_changed(0)

    @staticmethod
    def _make_form() -> QFormLayout:
        f = QFormLayout()
        f.setSpacing(11)
        f.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        f.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        return f

    def _build_kmeans_panel(self) -> QWidget:
        w = QWidget()
        f = self._make_form()
        f.setContentsMargins(0, 8, 0, 0)
        self.spin_k = QSpinBox()
        self.spin_k.setRange(2, 50)
        self.spin_k.setValue(5)
        self.spin_features = QSpinBox()
        self.spin_features.setRange(2, 32)
        self.spin_features.setValue(4)
        self.spin_km_iter = QSpinBox()
        self.spin_km_iter.setRange(1, 200)
        self.spin_km_iter.setValue(20)
        self.spin_km_tol = QDoubleSpinBox()
        self.spin_km_tol.setDecimals(6)
        self.spin_km_tol.setRange(0.000001, 1.0)
        self.spin_km_tol.setValue(0.0001)
        f.addRow("Number of Clusters (K):", self.spin_k)
        f.addRow("Feature Dimensions:", self.spin_features)
        f.addRow("Max Iterations:", self.spin_km_iter)
        f.addRow("Convergence Tolerance:", self.spin_km_tol)
        w.setLayout(f)
        return w

    def _build_graph_panel(self) -> QWidget:
        w = QWidget()
        f = self._make_form()
        f.setContentsMargins(0, 8, 0, 0)
        self.cmb_graph_sub = QComboBox()
        for g in GraphSubAlgorithm:
            self.cmb_graph_sub.addItem(g.value, g)
        self.cmb_density = QComboBox()
        self.cmb_density.addItems(["Sparse", "Medium", "Dense"])
        self.cmb_density.setCurrentText("Medium")
        self.chk_directed = QCheckBox("Directed Graph")
        self.chk_directed.setChecked(True)
        self.chk_weighted = QCheckBox("Weighted Edges (Dijkstra)")
        self.spin_src = QSpinBox()
        self.spin_src.setRange(0, 100_000)
        self.spin_src.setValue(0)
        self.spin_tgt = QSpinBox()
        self.spin_tgt.setRange(0, 100_000)
        self.spin_tgt.setValue(25)
        self.spin_num_src = QSpinBox()
        self.spin_num_src.setRange(1, 200)
        self.spin_num_src.setValue(12)
        self.spin_damping = QDoubleSpinBox()
        self.spin_damping.setRange(0.1, 0.99)
        self.spin_damping.setSingleStep(0.05)
        self.spin_damping.setValue(0.85)
        self.spin_gr_iter = QSpinBox()
        self.spin_gr_iter.setRange(1, 150)
        self.spin_gr_iter.setValue(30)

        f.addRow("Graph Algorithm:", self.cmb_graph_sub)
        f.addRow("Graph Density:", self.cmb_density)
        f.addRow("Topology:", self.chk_directed)
        f.addRow("Weights:", self.chk_weighted)
        f.addRow("Source / Target Node:", self._pair_row(self.spin_src, self.spin_tgt))
        f.addRow("Parallel Source Queries:", self.spin_num_src)
        f.addRow("PageRank Damping (d):", self.spin_damping)
        f.addRow("PageRank Max Iters:", self.spin_gr_iter)
        w.setLayout(f)
        return w

    def _pair_row(self, s1: QSpinBox, s2: QSpinBox) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        lay.addWidget(s1)
        lay.addWidget(QLabel("→"))
        lay.addWidget(s2)
        return w

    def _build_mc_panel(self) -> QWidget:
        w = QWidget()
        f = self._make_form()
        f.setContentsMargins(0, 8, 0, 0)
        self.spin_v0 = QDoubleSpinBox()
        self.spin_v0.setRange(100.0, 100_000_000.0)
        self.spin_v0.setValue(100_000.0)
        self.spin_mu = QDoubleSpinBox()
        self.spin_mu.setDecimals(4)
        self.spin_mu.setRange(-1.0, 2.0)
        self.spin_mu.setSingleStep(0.01)
        self.spin_mu.setValue(0.08)
        self.spin_sigma = QDoubleSpinBox()
        self.spin_sigma.setDecimals(4)
        self.spin_sigma.setRange(0.01, 2.0)
        self.spin_sigma.setSingleStep(0.01)
        self.spin_sigma.setValue(0.20)
        self.spin_conf = QDoubleSpinBox()
        self.spin_conf.setDecimals(2)
        self.spin_conf.setRange(0.80, 0.99)
        self.spin_conf.setSingleStep(0.01)
        self.spin_conf.setValue(0.95)
        self.spin_horizon = QDoubleSpinBox()
        self.spin_horizon.setRange(0.1, 30.0)
        self.spin_horizon.setValue(1.0)

        f.addRow("Initial Portfolio V0 ($):", self.spin_v0)
        f.addRow("Expected Return (mu):", self.spin_mu)
        f.addRow("Volatility (sigma):", self.spin_sigma)
        f.addRow("VaR Confidence Level:", self.spin_conf)
        f.addRow("Time Horizon (Years):", self.spin_horizon)
        w.setLayout(f)
        return w

    def set_algorithm(self, algo: AlgorithmType) -> None:
        idx = self.cmb_algo.findData(algo)
        if idx < 0:
            idx = self.cmb_algo.findData(algo.value)
        if idx >= 0:
            self.cmb_algo.setCurrentIndex(idx)

    def _on_algo_changed(self, idx: int) -> None:
        self.algo_stack.setCurrentIndex(idx)
        algo = AlgorithmType(self.cmb_algo.currentData())
        self._clear_dataset()
        if algo == AlgorithmType.KMEANS:
            self._presets = [10_000, 100_000, 1_000_000]
            labels = ["10,000 pts", "100,000 pts", "1,000,000 pts"]
            self.spin_size.setValue(10_000)
            self.spin_chunk.setValue(2_500)
        elif algo == AlgorithmType.GRAPH:
            self._presets = [1_000, 5_000, 10_000]
            labels = ["1,000 nodes", "5,000 nodes", "10,000 nodes"]
            self.spin_size.setValue(1_000)
            self.spin_chunk.setValue(250)
        else:
            self._presets = [100_000, 1_000_000, 10_000_000]
            labels = ["100,000 sims", "1,000,000 sims", "10,000,000 sims"]
            self.spin_size.setValue(100_000)
            self.spin_chunk.setValue(25_000)

        for b, lbl in zip(self.preset_btns, labels):
            b.setText(lbl)

    def _apply_size_preset(self, idx: int) -> None:
        if 0 <= idx < len(self._presets):
            self.spin_size.setValue(self._presets[idx])

    def _on_mode_changed(self, _idx: int) -> None:
        mode = ExecutionMode(self.cmb_mode.currentData())
        is_seq = mode == ExecutionMode.SEQUENTIAL
        is_dask = mode == ExecutionMode.DASK
        self.spin_workers.setEnabled(not is_seq)
        self.cmb_sched.setEnabled(not is_seq)
        self.chk_fault.setEnabled(is_dask)
        if not is_dask:
            self.chk_fault.setChecked(False)

    def _browse_dataset(self) -> None:
        algo = AlgorithmType(self.cmb_algo.currentData())
        if algo == AlgorithmType.MONTE_CARLO:
            QMessageBox.information(self, "Monte Carlo Input", "Monte Carlo generates market scenarios stochastically from your seed and portfolio parameters.")
            return
        filt = "Datasets (*.csv *.npy)" if algo == AlgorithmType.KMEANS else "Graphs (*.csv *.txt *.edgelist *.json)"
        path, _ = QFileDialog.getOpenFileName(self, "Select Dataset File", "", filt)
        if not path:
            return
        try:
            if algo == AlgorithmType.KMEANS:
                arr = load_kmeans_dataset(path, min_rows=max(2, self.spin_k.value()))
                self.spin_size.setValue(int(arr.shape[0]))
                self.spin_features.setValue(int(arr.shape[1]))
            else:
                g = load_graph_dataset(path, directed=self.chk_directed.isChecked())
                self.spin_size.setValue(g.num_nodes)
                self.chk_weighted.setChecked(g.weighted)
            self._uploaded_path = path
            self.lbl_dataset_src.setText(f"Loaded: {os.path.basename(path)}")
        except DatasetValidationError as exc:
            QMessageBox.warning(self, "Invalid Dataset", str(exc))

    def _clear_dataset(self) -> None:
        self._uploaded_path = None
        if hasattr(self, "lbl_dataset_src"):
            self.lbl_dataset_src.setText("Source: Synthetic Generator")

    def build_config(self) -> ExperimentConfig:
        algo = AlgorithmType(self.cmb_algo.currentData())
        mode = ExecutionMode(self.cmb_mode.currentData())
        sched = SchedulingStrategy(self.cmb_sched.currentData())
        graph_sub = GraphSubAlgorithm(self.cmb_graph_sub.currentData())
        max_iter = self.spin_km_iter.value() if algo == AlgorithmType.KMEANS else self.spin_gr_iter.value()
        return ExperimentConfig(
            experiment_name=self.txt_name.text().strip(),
            algorithm=algo,
            execution_mode=mode,
            dataset_size=self.spin_size.value(),
            num_workers=1 if mode == ExecutionMode.SEQUENTIAL else self.spin_workers.value(),
            chunk_size=self.spin_chunk.value(),
            repetitions=self.spin_reps.value(),
            random_seed=self.spin_seed.value(),
            scheduling_strategy=sched,
            simulate_worker_failure=self.chk_fault.isChecked(),
            failure_delay_tasks=self.spin_fail_after.value(),
            dataset_path=self._uploaded_path,
            num_clusters=self.spin_k.value(),
            num_features=self.spin_features.value(),
            max_iterations=max_iter,
            tolerance=self.spin_km_tol.value(),
            graph_sub_algorithm=graph_sub,
            graph_density=self.cmb_density.currentText(),
            graph_directed=self.chk_directed.isChecked(),
            graph_weighted=self.chk_weighted.isChecked(),
            source_node=self.spin_src.value(),
            target_node=self.spin_tgt.value(),
            num_source_nodes=self.spin_num_src.value(),
            damping_factor=self.spin_damping.value(),
            initial_portfolio=self.spin_v0.value(),
            expected_return=self.spin_mu.value(),
            volatility=self.spin_sigma.value(),
            confidence_level=self.spin_conf.value(),
            time_horizon_years=self.spin_horizon.value(),
        )

    def _handle_run_single(self) -> None:
        self.on_run_single(self.build_config())

    def _handle_run_comparison(self) -> None:
        self.on_run_comparison(self.build_config())

    def _handle_chunk_sweep(self) -> None:
        self.on_run_chunk_sweep(self.build_config())
