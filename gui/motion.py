"""Centralized motion system, timing tokens, reduced-motion support, and toast notifications."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
from PySide6.QtCore import QEasingCurve, QPropertyAnimation, Qt, QTimer
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QWidget,
)


@dataclass
class MotionConfig:
    reduced_motion: bool = False
    hover_ms: int = 180
    button_ms: int = 150
    card_ms: int = 240
    page_ms: int = 210
    chart_ms: int = 300


MOTION = MotionConfig()


def fade_in_widget(widget: QWidget, duration_ms: Optional[int] = None, start: float = 0.15) -> None:
    """Apply a lightweight non-blocking opacity fade-in; cleans up effect on finish."""
    if MOTION.reduced_motion:
        return
    dur = duration_ms if duration_ms is not None else MOTION.page_ms
    effect = QGraphicsOpacityEffect(widget)
    widget.setGraphicsEffect(effect)
    anim = QPropertyAnimation(effect, b"opacity", widget)
    anim.setDuration(dur)
    anim.setStartValue(start)
    anim.setEndValue(1.0)
    anim.setEasingCurve(QEasingCurve.OutCubic)
    anim.finished.connect(lambda: widget.setGraphicsEffect(None))
    widget._active_fade_anim = anim  # keep reference until finished
    anim.start()


class ToastNotification(QFrame):
    """Restrained floating status toast for experiment lifecycle and export events."""

    LEVEL_COLORS = {
        "info": "#67C5E8",
        "success": "#34D399",
        "warning": "#FBBF24",
        "error": "#F87171",
    }

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("ToastCard")
        self.setFixedWidth(360)
        self.hide()

        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(10)

        self._dot = QLabel("●")
        self._dot.setStyleSheet("font-size: 11px;")
        self._msg = QLabel("")
        self._msg.setWordWrap(True)
        self._msg.setStyleSheet("font-size: 12.5px; font-weight: 600;")

        lay.addWidget(self._dot)
        lay.addWidget(self._msg, stretch=1)

        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self.hide)

    def show_message(self, message: str, level: str = "info", duration_ms: int = 3600) -> None:
        color = self.LEVEL_COLORS.get(level, "#67C5E8")
        self._dot.setStyleSheet(f"color: {color}; font-size: 11px;")
        self._msg.setText(message)
        self.adjustSize()

        pw = self.parentWidget()
        if pw is not None:
            x = max(16, pw.width() - self.width() - 24)
            y = max(16, pw.height() - self.height() - 24)
            self.move(x, y)

        self.show()
        self.raise_()
        fade_in_widget(self, duration_ms=180, start=0.0)
        self._hide_timer.start(duration_ms)
