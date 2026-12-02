"""Screen 6: Experiment History with Smart Detail Inspector Drawer, CSV Export, and PDF Reports."""
from __future__ import annotations

from typing import Callable, List
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.models import AlgorithmType, ExperimentResult
from reports.csv_exporter import export_experiments_to_csv
from reports.pdf_generator import generate_pdf_report
from storage.experiment_repository import ExperimentRepository


class ExperimentHistoryScreen(QWidget):
    """Screen 6: Manage saved experiments, inspect details inline, compare runs, and export CSV/PDF."""

    def __init__(
        self,
        repository: ExperimentRepository,
        on_compare_selected: Callable[[List[ExperimentResult]], None],
        on_notify: Callable[[str, str], None] | None = None,
    ) -> None:
        super().__init__()
        self.repository = repository
        self.on_compare_selected = on_compare_selected
        self.on_notify = on_notify
        self._all_experiments: List[ExperimentResult] = []
        self._visible_experiments: List[ExperimentResult] = []
        self._init_ui()

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(12)

        hdr = QLabel("Experiment History & Reporting")
        hdr.setProperty("class", "PageTitle")
        sub = QLabel(
            "Click any row to inspect full configuration, worker stats, and fault recovery inline, "
            "or select multiple experiments to compare and export CSV / PDF reports."
        )
        sub.setProperty("class", "Muted")
        sub.setWordWrap(True)
        root.addWidget(hdr)
        root.addWidget(sub)

        # Toolbar: Filter + Actions
        bar = QFrame()
        bar.setProperty("class", "Card")
        b_lay = QHBoxLayout(bar)
        b_lay.setContentsMargins(12, 10, 12, 10)
        b_lay.setSpacing(8)

        self.txt_search = QLineEdit()
        self.txt_search.setPlaceholderText("Search ID, name, or mode...")
        self.txt_search.textChanged.connect(self._apply_filter)

        self.cmb_algo = QComboBox()
        self.cmb_algo.addItem("All Algorithms", "ALL")
        for a in AlgorithmType:
            self.cmb_algo.addItem(a.value, a.value)
        self.cmb_algo.currentIndexChanged.connect(self._apply_filter)

        btn_cmp = QPushButton("Compare Selected")
        btn_cmp.setProperty("class", "Primary")
        btn_cmp.setCursor(Qt.PointingHandCursor)
        btn_cmp.clicked.connect(self._handle_compare)

        btn_csv = QPushButton("Export CSV")
        btn_csv.setProperty("class", "Success")
        btn_csv.setCursor(Qt.PointingHandCursor)
        btn_csv.clicked.connect(self._handle_export_csv)

        btn_pdf = QPushButton("Generate PDF Report")
        btn_pdf.setProperty("class", "Warning")
        btn_pdf.setCursor(Qt.PointingHandCursor)
        btn_pdf.clicked.connect(self._handle_export_pdf)

        btn_del = QPushButton("Delete Selected")
        btn_del.setProperty("class", "Danger")
        btn_del.setCursor(Qt.PointingHandCursor)
        btn_del.clicked.connect(self._handle_delete)

        b_lay.addWidget(self.txt_search, stretch=2)
        b_lay.addWidget(self.cmb_algo, stretch=1)
        b_lay.addWidget(btn_cmp)
        b_lay.addWidget(btn_csv)
        b_lay.addWidget(btn_pdf)
        b_lay.addWidget(btn_del)
        root.addWidget(bar)

        # Split View: History Table (Left) + Smart Detail Inspector Drawer (Right)
        splitter = QSplitter(Qt.Horizontal)

        self.table = QTableWidget(0, 13)
        self.table.setHorizontalHeaderLabels([
            "ID", "Timestamp", "Algorithm", "Mode", "Scheduling", "Size",
            "Workers", "Chunk", "Time (s)", "Speedup", "Eff (%)", "Peak RAM", "Status"
        ])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.ExtendedSelection)
        self.table.setAlternatingRowColors(True)
        self.table.cellClicked.connect(self._on_row_clicked)

        self.detail_drawer = QFrame()
        self.detail_drawer.setProperty("class", "Card")
        self.detail_drawer.setMinimumWidth(310)
        self.detail_drawer.hide()
        d_lay = QVBoxLayout(self.detail_drawer)
        d_lay.setContentsMargins(14, 12, 14, 12)
        d_lay.setSpacing(8)

        d_hdr = QHBoxLayout()
        self.lbl_drawer_title = QLabel("Experiment Details")
        self.lbl_drawer_title.setProperty("class", "SectionTitle")
        btn_close = QPushButton("✕")
        btn_close.setFixedSize(28, 28)
        btn_close.setCursor(Qt.PointingHandCursor)
        btn_close.clicked.connect(self.detail_drawer.hide)
        d_hdr.addWidget(self.lbl_drawer_title)
        d_hdr.addStretch()
        d_hdr.addWidget(btn_close)

        self.txt_details = QTextEdit()
        self.txt_details.setReadOnly(True)
        d_lay.addLayout(d_hdr)
        d_lay.addWidget(self.txt_details)

        splitter.addWidget(self.table)
        splitter.addWidget(self.detail_drawer)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter, stretch=1)

    def reload(self) -> List[ExperimentResult]:
        self._all_experiments = self.repository.list_all(limit=300)
        self._apply_filter()
        return self._all_experiments

    def _apply_filter(self) -> None:
        q = self.txt_search.text().strip().lower()
        algo_flt = self.cmb_algo.currentData()
        self._visible_experiments = []
        for e in self._all_experiments:
            if algo_flt != "ALL" and e.config.algorithm.value != algo_flt:
                continue
            hay = f"{e.experiment_id} {e.config.experiment_name} {e.config.algorithm.value} {e.config.execution_mode.value}".lower()
            if q and q not in hay:
                continue
            self._visible_experiments.append(e)
        self._render_table()

    def _render_table(self) -> None:
        self.table.setRowCount(len(self._visible_experiments))
        for r, e in enumerate(self._visible_experiments):
            c = e.config
            algo_lbl = c.algorithm.value
            if c.algorithm == AlgorithmType.GRAPH:
                algo_lbl = f"Graph: {c.graph_sub_algorithm.value.split('(')[0].strip()}"
            vals = [
                e.experiment_id,
                e.timestamp,
                algo_lbl,
                c.execution_mode.value,
                c.scheduling_strategy.value.split()[0],
                f"{c.dataset_size:,}",
                str(c.num_workers),
                f"{c.chunk_size:,}",
                f"{e.execution_time_sec:.3f}",
                f"{e.speedup:.2f}x" if e.speedup is not None else "—",
                f"{e.efficiency_pct:.1f}%" if e.efficiency_pct is not None else "—",
                f"{e.ram_peak_mb:.1f} MB",
                e.status + (" [Fault]" if e.fault_recovery and e.fault_recovery.failure_simulated else ""),
            ]
            for col, v in enumerate(vals):
                item = QTableWidgetItem(v)
                item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(r, col, item)

    def _on_row_clicked(self, row: int, _col: int) -> None:
        if not (0 <= row < len(self._visible_experiments)):
            return
        exp = self._visible_experiments[row]
        c = exp.config
        self.lbl_drawer_title.setText(f"Run #{exp.experiment_id}")

        html = [
            f"<h4>{c.algorithm.value} — {c.execution_mode.value}</h4>",
            f"<p><b>Timestamp:</b> {exp.timestamp}<br>"
            f"<b>Status:</b> {exp.status}<br>"
            f"<b>Scheduling:</b> {c.scheduling_strategy.value}<br>"
            f"<b>Dataset Size:</b> {c.dataset_size:,} | <b>Workers:</b> {c.num_workers} | <b>Chunk:</b> {c.chunk_size:,}<br>"
            f"<b>Seed:</b> {c.random_seed} | <b>Repetitions:</b> {c.repetitions}</p>",
            f"<p><b>Wall Time:</b> {exp.execution_time_sec:.4f} s<br>"
            f"<b>Speedup:</b> {f'{exp.speedup:.2f}x' if exp.speedup is not None else '—'} | "
            f"<b>Efficiency:</b> {f'{exp.efficiency_pct:.1f}%' if exp.efficiency_pct is not None else '—'}<br>"
            f"<b>Peak RAM:</b> {exp.ram_peak_mb:.1f} MB | <b>Avg CPU:</b> {exp.cpu_avg_pct:.1f}%<br>"
            f"<b>Imbalance:</b> {exp.imbalance_pct:.1f}% | <b>Tasks:</b> {exp.completed_tasks}/{exp.total_tasks}</p>",
        ]
        if exp.fault_recovery and exp.fault_recovery.failure_simulated:
            fr = exp.fault_recovery
            html.append(
                f"<p><b>Fault Recovery:</b><br>"
                f"Worker: {fr.failed_worker_name} at {fr.failure_time_sec:.2f}s<br>"
                f"Affected: {fr.affected_tasks} | Recovered: {fr.recovered_tasks} | Lost: {fr.lost_tasks}<br>"
                f"{fr.recovery_notes}</p>"
            )
        if exp.worker_metrics:
            w_lines = "".join(
                f"<li>{w.worker_id} (PID {w.pid}): {w.tasks_completed} ok, {w.execution_time_sec:.3f}s ({w.utilization_pct:.1f}%)</li>"
                for w in exp.worker_metrics
            )
            html.append(f"<p><b>Workers:</b></p><ul>{w_lines}</ul>")

        out_items = "".join(
            f"<li><b>{k}:</b> {v}</li>"
            for k, v in exp.algorithm_metrics.items()
            if k not in ("centroids", "wcss_history")
        )
        if out_items:
            html.append(f"<p><b>Algorithm Output:</b></p><ul>{out_items}</ul>")

        self.txt_details.setHtml("".join(html))
        self.detail_drawer.show()

    def _selected_experiments(self) -> List[ExperimentResult]:
        rows = sorted({idx.row() for idx in self.table.selectedIndexes()})
        if not rows:
            return self._visible_experiments[:10]
        return [self._visible_experiments[r] for r in rows if 0 <= r < len(self._visible_experiments)]

    def _handle_compare(self) -> None:
        selected = self._selected_experiments()
        if not selected:
            QMessageBox.information(self, "No Experiments", "Run or select at least one experiment first.")
            return
        self.on_compare_selected(selected)

    def _handle_export_csv(self) -> None:
        selected = self._selected_experiments()
        if not selected:
            QMessageBox.warning(self, "Export CSV", "No experiments available to export.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Experiments CSV", "experiments_report.csv", "CSV Files (*.csv)")
        if not path:
            return
        export_experiments_to_csv(selected, path)
        if self.on_notify:
            self.on_notify(f"Exported {len(selected)} experiment(s) to CSV.", "success")
        QMessageBox.information(self, "CSV Exported", f"Successfully exported {len(selected)} experiment(s) to:\n{path}")

    def _handle_export_pdf(self) -> None:
        selected = self._selected_experiments()
        if not selected:
            QMessageBox.warning(self, "PDF Report", "No experiments available to include in PDF report.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save PDF Performance Report", "performance_report.pdf", "PDF Files (*.pdf)")
        if not path:
            return
        generate_pdf_report(selected, path)
        if self.on_notify:
            self.on_notify(f"Generated PDF performance report ({len(selected)} runs).", "success")
        QMessageBox.information(self, "PDF Generated", f"Successfully generated PDF report for {len(selected)} experiment(s):\n{path}")

    def _handle_delete(self) -> None:
        rows = sorted({idx.row() for idx in self.table.selectedIndexes()})
        if not rows:
            QMessageBox.information(self, "Delete", "Select one or more rows to delete.")
            return
        reply = QMessageBox.question(
            self,
            "Confirm Delete",
            f"Delete {len(rows)} selected experiment record(s) from SQLite history?",
        )
        if reply != QMessageBox.Yes:
            return
        for r in rows:
            if 0 <= r < len(self._visible_experiments):
                self.repository.delete(self._visible_experiments[r].experiment_id)
        self.detail_drawer.hide()
        self.reload()
