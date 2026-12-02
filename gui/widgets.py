"""Reusable restrained scientific widgets: ToggleSwitch, CircularGauge, Sparkline, Hero, AlgoPreview, WorkerCard, EmptyState."""
from __future__ import annotations

from collections import deque
import math
from typing import Deque, Optional
from PySide6.QtCore import (
    Property,
    QEasingCurve,
    QPointF,
    QPropertyAnimation,
    QRectF,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import (
    QAbstractButton,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.models import WorkerMetric
from gui.motion import MOTION, fade_in_widget


class HoverCard(QFrame):
    """Card with restrained border highlight on hover (no bright glow)."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._selected = False
        self.setProperty("class", "Card")

    def set_selected(self, selected: bool) -> None:
        self._selected = selected
        self.setProperty("class", "CardHighlight" if selected else "Card")
        self.style().unpolish(self)
        self.style().polish(self)

    def enterEvent(self, event) -> None:
        if not self._selected:
            self.setProperty("class", "CardHover")
            self.style().unpolish(self)
            self.style().polish(self)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        if not self._selected:
            self.setProperty("class", "Card")
            self.style().unpolish(self)
            self.style().polish(self)
        super().leaveEvent(event)


class EmptyStateWidget(QFrame):
    """Intentional, informative empty state for tables and charts."""

    def __init__(self, title: str, description: str, icon_text: str = "○", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setProperty("class", "Card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 28, 24, 28)
        lay.setSpacing(6)
        lay.setAlignment(Qt.AlignCenter)

        ico = QLabel(icon_text)
        ico.setAlignment(Qt.AlignCenter)
        ico.setStyleSheet("font-size: 26px; color: #A78BFA;")
        t = QLabel(title)
        t.setAlignment(Qt.AlignCenter)
        t.setProperty("class", "SectionTitle")
        d = QLabel(description)
        d.setAlignment(Qt.AlignCenter)
        d.setProperty("class", "Muted")
        d.setWordWrap(True)

        lay.addWidget(ico)
        lay.addWidget(t)
        lay.addWidget(d)


class ToggleSwitch(QAbstractButton):
    """Restrained animated pill toggle switch."""

    toggled_theme = Signal(bool)

    def __init__(self, checked: bool = False, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setFixedSize(44, 22)
        self.setCursor(Qt.PointingHandCursor)
        self._thumb_pos = 24.0 if checked else 3.0
        self._anim = QPropertyAnimation(self, b"thumb_pos", self)
        self._anim.setDuration(170)
        self._anim.setEasingCurve(QEasingCurve.OutCubic)
        self.toggled.connect(self._animate_thumb)

    def _get_thumb_pos(self) -> float:
        return self._thumb_pos

    def _set_thumb_pos(self, val: float) -> None:
        self._thumb_pos = val
        self.update()

    thumb_pos = Property(float, _get_thumb_pos, _set_thumb_pos)

    def _animate_thumb(self, state: bool) -> None:
        if MOTION.reduced_motion:
            self._thumb_pos = 24.0 if state else 3.0
            self.update()
        else:
            self._anim.stop()
            self._anim.setStartValue(self._thumb_pos)
            self._anim.setEndValue(24.0 if state else 3.0)
            self._anim.start()
        self.toggled_theme.emit(state)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        track_color = QColor("#A78BFA") if self.isChecked() else QColor("#374151")
        p.setBrush(QBrush(track_color))
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(0, 0, self.width(), self.height(), 11, 11)

        p.setBrush(QBrush(QColor("#F3F4F6")))
        p.drawEllipse(QRectF(self._thumb_pos, 3.0, 16.0, 16.0))
        p.end()


class CircularGaugeWidget(QWidget):
    """Smoothly animated circular progress arc for real CPU and RAM telemetry."""

    def __init__(
        self,
        title: str = "CPU",
        unit: str = "%",
        accent_color: str = "#67C5E8",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.title = title
        self.unit = unit
        self.accent_color = accent_color
        self._value = 0.0
        self._is_dark = True
        self.setMinimumSize(92, 92)
        self.setMaximumSize(108, 108)

        self._anim = QPropertyAnimation(self, b"gauge_value", self)
        self._anim.setDuration(360)
        self._anim.setEasingCurve(QEasingCurve.OutCubic)

    def _get_val(self) -> float:
        return self._value

    def _set_val(self, val: float) -> None:
        self._value = max(0.0, min(100.0, val))
        self.update()

    gauge_value = Property(float, _get_val, _set_val)

    def set_theme(self, is_dark: bool) -> None:
        self._is_dark = is_dark
        self.update()

    def set_value(self, target: float) -> None:
        clamped = max(0.0, min(100.0, float(target)))
        if MOTION.reduced_motion:
            self._set_val(clamped)
            return
        self._anim.stop()
        self._anim.setStartValue(self._value)
        self._anim.setEndValue(clamped)
        self._anim.start()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        side = min(self.width(), self.height()) - 12
        rect = QRectF((self.width() - side) / 2, (self.height() - side) / 2, side, side)

        track_color = QColor("#1F2637") if self._is_dark else QColor("#E5E7EB")
        p.setPen(QPen(track_color, 6.5, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(rect, 225 * 16, -270 * 16)

        span = int((-270.0 * (self._value / 100.0)) * 16)
        p.setPen(QPen(QColor(self.accent_color), 6.5, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(rect, 225 * 16, span)

        text_color = QColor("#F3F4F6") if self._is_dark else QColor("#111827")
        muted_color = QColor("#9CA3AF") if self._is_dark else QColor("#6B7280")

        p.setPen(text_color)
        p.setFont(QFont("Inter", 13, QFont.Bold))
        p.drawText(rect.adjusted(0, -6, 0, 0), Qt.AlignCenter, f"{self._value:.0f}{self.unit}")

        p.setPen(muted_color)
        p.setFont(QFont("Inter", 8, QFont.DemiBold))
        p.drawText(rect.adjusted(0, 22, 0, 0), Qt.AlignCenter, self.title)
        p.end()


class SmoothAreaSparkline(QWidget):
    """Calm gradient-filled telemetry sparkline driven purely by real psutil samples."""

    def __init__(
        self,
        line_color: str = "#A78BFA",
        max_points: int = 40,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.line_color = QColor(line_color)
        self._samples: Deque[float] = deque(maxlen=max_points)
        self._is_dark = True
        self.setMinimumHeight(68)

    def set_theme(self, is_dark: bool) -> None:
        self._is_dark = is_dark
        self.update()

    def push_value(self, val: float) -> None:
        self._samples.append(max(0.0, min(100.0, float(val))))
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = float(self.width())
        h = float(self.height())

        # Minimal horizontal grid lines
        grid_c = QColor("#FFFFFF") if self._is_dark else QColor("#0F172A")
        grid_c.setAlpha(15)
        p.setPen(QPen(grid_c, 1.0))
        for frac in (0.33, 0.66):
            p.drawLine(QPointF(0, h * frac), QPointF(w, h * frac))

        if len(self._samples) < 2:
            p.end()
            return

        pad_top = 8.0
        pad_bot = 4.0
        usable_h = max(10.0, h - pad_top - pad_bot)
        vals = list(self._samples)
        vmax = max(max(vals), 25.0)
        pts = []
        step = w / max(1, len(vals) - 1)
        for i, v in enumerate(vals):
            x = i * step
            y = pad_top + usable_h * (1.0 - (v / vmax))
            pts.append(QPointF(x, y))

        line_path = QPainterPath()
        line_path.moveTo(pts[0])
        for i in range(len(pts) - 1):
            mid = QPointF((pts[i].x() + pts[i + 1].x()) / 2.0, (pts[i].y() + pts[i + 1].y()) / 2.0)
            line_path.quadTo(pts[i], mid)
        line_path.lineTo(pts[-1])

        fill_path = QPainterPath(line_path)
        fill_path.lineTo(pts[-1].x(), h)
        fill_path.lineTo(pts[0].x(), h)
        fill_path.closeSubpath()

        grad = QLinearGradient(0, 0, 0, h)
        c_top = QColor(self.line_color)
        c_top.setAlpha(70)
        c_bot = QColor(self.line_color)
        c_bot.setAlpha(4)
        grad.setColorAt(0.0, c_top)
        grad.setColorAt(1.0, c_bot)

        p.fillPath(fill_path, QBrush(grad))
        p.setPen(QPen(self.line_color, 1.8))
        p.drawPath(line_path)
        p.end()


class MeshHeroCard(QFrame):
    """Calm scientific orbital & connected-node visualization for Login & Welcome Hero."""

    def __init__(self, compact: bool = True, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setProperty("class", "Card")
        self._compact = compact
        self._phase = 0.0
        self._is_dark = True
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        # Calm 65ms cadence, paused automatically when reduced_motion is enabled
        self._timer.start(65)

    def set_theme(self, is_dark: bool) -> None:
        self._is_dark = is_dark
        self.update()

    def _tick(self) -> None:
        if MOTION.reduced_motion:
            return
        self._phase = (self._phase + 0.012) % (2.0 * math.pi)
        if self.isVisible():
            self.update()

    def _draw_orbit_cluster(
        self,
        p: QPainter,
        cx: float,
        cy: float,
        radius: float,
        color: QColor,
        label: str,
        phase_offset: float,
    ) -> None:
        ring_c = QColor(color)
        ring_c.setAlpha(48 if self._is_dark else 40)
        p.setPen(QPen(ring_c, 1.0))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(QPointF(cx, cy), radius, radius)

        node_c = QColor(color)
        node_c.setAlpha(155 if self._is_dark else 135)
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(node_c))
        for i in range(4):
            a = self._phase * 0.6 + phase_offset + i * (math.pi / 2.0)
            r_in = radius * (0.45 + 0.3 * (i % 2))
            p.drawEllipse(QPointF(cx + math.cos(a) * r_in, cy + math.sin(a) * r_in * 0.72), 2.2, 2.2)

        if label:
            lbl_c = QColor("#9CA3AF") if self._is_dark else QColor("#4B5563")
            lbl_c.setAlpha(190)
            p.setPen(lbl_c)
            p.setFont(QFont("Inter", 8.5, QFont.DemiBold))
            p.drawText(QRectF(cx - 70, cy - radius - 17, 140, 15), Qt.AlignCenter, label)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        w = float(self.width())
        h = float(self.height())
        cx = w * (0.76 if self._compact else 0.50)
        cy = h * 0.52
        main_r = min(w, h) * (0.40 if self._compact else 0.38)

        # Subtle outer orbital rings
        for scale, alpha in ((1.0, 32), (0.68, 24)):
            oc = QColor("#A78BFA") if self._is_dark else QColor("#7C3AED")
            oc.setAlpha(alpha)
            p.setPen(QPen(oc, 1.0))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(QPointF(cx, cy), main_r * scale, main_r * scale)

        clusters = [
            ("K-Means Cluster", "#A78BFA", 0.2, main_r * 0.25, 0.86),
            ("Graph Network", "#34D399", 1.8, main_r * 0.24, 0.80),
            ("Monte Carlo", "#67C5E8", 3.4, main_r * 0.26, 0.88),
            ("Dask Workers", "#9CA3AF", 5.0, main_r * 0.22, 0.76),
        ]
        for name, hex_c, base_ang, sub_r, dist_f in clusters:
            ang = base_ang + self._phase * 0.25
            sx = cx + math.cos(ang) * main_r * dist_f
            sy = cy + math.sin(ang) * main_r * dist_f * 0.82
            col = QColor(hex_c)

            link_c = QColor(col)
            link_c.setAlpha(45)
            p.setPen(QPen(link_c, 0.9, Qt.DashLine))
            p.drawLine(QPointF(cx, cy), QPointF(sx, sy))

            self._draw_orbit_cluster(p, sx, sy, sub_r, col, "" if self._compact else name, base_ang)

        # Subtle central node
        core_r = max(7.0, main_r * 0.09)
        core_c = QColor("#A78BFA")
        core_c.setAlpha(180)
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(core_c))
        p.drawEllipse(QPointF(cx, cy), core_r, core_r)
        p.end()


class AlgoPreviewCanvas(QWidget):
    """Subtle domain-specific scientific preview for Screen 2 cards (animates gently on hover)."""

    def __init__(self, kind: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.kind = kind  # 'kmeans', 'graph', 'monte_carlo'
        self._hovered = False
        self._phase = 0.0
        self._is_dark = True
        self.setFixedHeight(86)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)

    def set_theme(self, is_dark: bool) -> None:
        self._is_dark = is_dark
        self.update()

    def set_hovered(self, hovered: bool) -> None:
        self._hovered = hovered
        if hovered and not MOTION.reduced_motion:
            self._timer.start(45)
        else:
            self._timer.stop()
        self.update()

    def _tick(self) -> None:
        self._phase = (self._phase + 0.06) % (2.0 * math.pi)
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = float(self.width())
        h = float(self.height())

        if self.kind == "kmeans":
            centers = [(w * 0.24, h * 0.45, "#A78BFA"), (w * 0.52, h * 0.62, "#67C5E8"), (w * 0.78, h * 0.36, "#34D399")]
            pull = 0.14 * math.sin(self._phase) if self._hovered else 0.0
            for idx, (cx, cy, hex_c) in enumerate(centers):
                col = QColor(hex_c)
                col.setAlpha(165)
                p.setPen(Qt.NoPen)
                p.setBrush(QBrush(col))
                for k in range(5):
                    a = idx * 1.4 + k * 1.25
                    r = (14.0 - pull * 22.0) * (0.55 + 0.4 * (k % 2))
                    p.drawEllipse(QPointF(cx + math.cos(a) * r, cy + math.sin(a) * r * 0.8), 3.0, 3.0)
                p.setPen(QPen(QColor("#F3F4F6" if self._is_dark else "#111827"), 1.5))
                p.drawEllipse(QPointF(cx, cy), 4.2, 4.2)

        elif self.kind == "graph":
            nodes = [(0.16, 0.55), (0.34, 0.25), (0.42, 0.72), (0.62, 0.34), (0.72, 0.70), (0.86, 0.44)]
            edges = [(0, 1), (0, 2), (1, 3), (2, 4), (3, 4), (3, 5), (4, 5), (1, 2)]
            line_c = QColor("#67C5E8")
            line_c.setAlpha(95 if not self._hovered else 150)
            p.setPen(QPen(line_c, 1.2))
            for u, v in edges:
                p.drawLine(QPointF(nodes[u][0] * w, nodes[u][1] * h), QPointF(nodes[v][0] * w, nodes[v][1] * h))
            for idx, (nx, ny) in enumerate(nodes):
                dy = math.sin(self._phase + idx) * 2.5 if self._hovered else 0.0
                p.setPen(Qt.NoPen)
                p.setBrush(QBrush(QColor("#34D399" if idx in (0, 3, 5) else "#A78BFA")))
                p.drawEllipse(QPointF(nx * w, ny * h + dy), 4.2, 4.2)

        else:  # monte_carlo
            path = QPainterPath()
            fill = QPainterPath()
            fill.moveTo(0, h - 6)
            for i in range(41):
                t = i / 40.0
                x = t * w
                shift = 0.03 * math.sin(self._phase) if self._hovered else 0.0
                bell = math.exp(-((t - (0.55 + shift)) ** 2) / 0.045)
                y = (h - 8) - bell * (h - 22)
                if i == 0:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)
                fill.lineTo(x, y)
            fill.lineTo(w, h - 6)
            fill.closeSubpath()

            grad = QLinearGradient(0, 0, 0, h)
            c1 = QColor("#A78BFA")
            c1.setAlpha(75)
            c2 = QColor("#A78BFA")
            c2.setAlpha(5)
            grad.setColorAt(0.0, c1)
            grad.setColorAt(1.0, c2)
            p.fillPath(fill, QBrush(grad))
            p.setPen(QPen(QColor("#A78BFA"), 1.8))
            p.drawPath(path)

            # VaR 95% threshold marker
            vx = w * 0.28
            p.setPen(QPen(QColor("#F87171"), 1.3, Qt.DashLine))
            p.drawLine(QPointF(vx, 8), QPointF(vx, h - 6))
        p.end()


class WorkerCardWidget(QFrame):
    """Visual worker activity card for Screen 4 showing status, tasks, compute time, and utilization."""

    def __init__(self, worker: WorkerMetric, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setProperty("class", "Card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)

        top = QHBoxLayout()
        self.lbl_id = QLabel(worker.worker_id)
        self.lbl_id.setStyleSheet("font-weight: 700; font-size: 13px;")
        self.lbl_status = QLabel(worker.status)
        top.addWidget(self.lbl_id)
        top.addStretch()
        top.addWidget(self.lbl_status)

        self.lbl_meta = QLabel("")
        self.lbl_meta.setProperty("class", "Muted")

        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setFixedHeight(14)
        self.bar.setTextVisible(True)

        lay.addLayout(top)
        lay.addWidget(self.lbl_meta)
        lay.addWidget(self.bar)
        self.update_worker(worker)

    def update_worker(self, worker: WorkerMetric) -> None:
        st = worker.status
        if "Fail" in st or "Crash" in st:
            color = "#F87171"
        elif "Run" in st:
            color = "#67C5E8"
        elif "Stop" in st:
            color = "#FBBF24"
        else:
            color = "#34D399"
        self.lbl_id.setText(f"{worker.worker_id}  (PID {worker.pid})")
        self.lbl_status.setText(f"<span style='color:{color};'>●</span> {st}")
        self.lbl_meta.setText(
            f"Tasks: {worker.tasks_completed} ok / {worker.tasks_failed} fail  •  "
            f"Compute: {worker.execution_time_sec:.3f}s"
        )
        util = int(min(100, max(0, round(worker.utilization_pct))))
        self.bar.setValue(util)
        self.bar.setFormat(f"{worker.utilization_pct:.1f}% util")


class ClusterTopologyWidget(QWidget):
    """
    Lightweight event-driven Scheduler <-> Workers topology visualizer.
    Redraws only when worker snapshots update (zero background timers / zero CPU overhead).
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._workers: list[WorkerMetric] = []
        self._mode_label: str = "Scheduler"
        self._is_dark: bool = True
        self.setMinimumHeight(210)

    def set_theme(self, is_dark: bool) -> None:
        self._is_dark = is_dark
        self.update()

    def set_topology(self, mode_label: str, workers: list[WorkerMetric]) -> None:
        self._mode_label = mode_label or "Scheduler"
        self._workers = list(workers)
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = float(self.width())
        h = float(self.height())
        cx, cy = w * 0.5, h * 0.5

        txt_p = QColor("#F3F4F6" if self._is_dark else "#111827")
        txt_m = QColor("#9CA3AF" if self._is_dark else "#6B7280")
        card_bg = QColor("#181D27" if self._is_dark else "#F8FAFC")

        if not self._workers:
            p.setPen(txt_m)
            p.setFont(QFont("Poppins", 10))
            p.drawText(self.rect(), Qt.AlignCenter, "Start an experiment to inspect live Scheduler & Worker topology.")
            p.end()
            return

        n = len(self._workers)
        rx = min(w * 0.36, 250.0)
        ry = min(h * 0.34, 95.0)
        positions: list[tuple[float, float]] = []
        for idx in range(n):
            ang = -math.pi / 2.0 + idx * (2.0 * math.pi / max(1, n))
            positions.append((cx + math.cos(ang) * rx, cy + math.sin(ang) * ry))

        crashed_indices = [
            i for i, wm in enumerate(self._workers)
            if "Fail" in wm.status or "Crash" in wm.status
        ]
        healthy_indices = [i for i in range(n) if i not in crashed_indices]

        # Draw failover rerouting arcs from crashed workers to surviving workers
        for ci in crashed_indices:
            sx, sy = positions[ci]
            for hi in healthy_indices:
                tx, ty = positions[hi]
                reroute_pen = QPen(QColor("#F59E0B"), 1.5, Qt.DashDotLine)
                p.setPen(reroute_pen)
                p.drawLine(QPointF(sx, sy), QPointF(tx, ty))

        # Draw links from center Scheduler to each Worker
        for idx, wm in enumerate(self._workers):
            wx, wy = positions[idx]
            is_crashed = idx in crashed_indices
            if is_crashed:
                pen = QPen(QColor("#EF4444"), 1.6, Qt.DashLine)
            elif "Run" in wm.status:
                pen = QPen(QColor("#00F2FF"), 2.0, Qt.SolidLine)
            else:
                pen = QPen(QColor("#10B981"), 1.6, Qt.SolidLine)
            p.setPen(pen)
            p.drawLine(QPointF(cx, cy), QPointF(wx, wy))

        # Draw Center Scheduler Node
        sched_r = 26.0
        p.setBrush(QBrush(card_bg))
        p.setPen(QPen(QColor("#00F2FF"), 2.0))
        p.drawEllipse(QPointF(cx, cy), sched_r, sched_r)
        p.setPen(txt_p)
        p.setFont(QFont("Orbitron", 8, QFont.Bold))
        p.drawText(QRectF(cx - 45, cy - 12, 90, 24), Qt.AlignCenter, "SCHEDULER")

        # Draw Worker Nodes
        for idx, wm in enumerate(self._workers):
            wx, wy = positions[idx]
            is_crashed = idx in crashed_indices
            if is_crashed:
                border_c = QColor("#EF4444")
            elif "Run" in wm.status:
                border_c = QColor("#00F2FF")
            else:
                border_c = QColor("#10B981")

            p.setBrush(QBrush(card_bg))
            p.setPen(QPen(border_c, 2.0))
            p.drawEllipse(QPointF(wx, wy), 18.0, 18.0)

            p.setPen(txt_p)
            p.setFont(QFont("Poppins", 8, QFont.Bold))
            p.drawText(QRectF(wx - 18, wy - 10, 36, 20), Qt.AlignCenter, f"W{idx + 1}")

            label_txt = f"{wm.worker_id}\n{wm.tasks_completed} ok / {wm.tasks_failed} fail"
            if is_crashed:
                label_txt = f"{wm.worker_id}\nCRASHED (Rerouted)"
            p.setPen(QColor("#EF4444") if is_crashed else txt_m)
            p.setFont(QFont("Poppins", 7.5))
            p.drawText(QRectF(wx - 70, wy + 20, 140, 30), Qt.AlignHCenter | Qt.AlignTop, label_txt)

        p.end()


class AnimatedStackedWidget(QStackedWidget):
    """QStackedWidget with restrained fade-in transition respecting MotionConfig."""

    def setCurrentIndexAnimated(self, index: int) -> None:
        if index == self.currentIndex():
            return
        super().setCurrentIndex(index)
        w = self.currentWidget()
        if w is not None:
            fade_in_widget(w, duration_ms=MOTION.page_ms, start=0.18)
