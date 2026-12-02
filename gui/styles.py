"""PDCS STELLAR — Cohesive Dark (#080808 / #00f2ff) & Arctic Light design system."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout


@dataclass(frozen=True)
class ThemePalette:
    name: str
    is_dark: bool
    bg_root: str
    bg_secondary: str
    bg_card: str
    bg_elevated: str
    bg_input: str
    border: str
    border_hover: str
    text_primary: str
    text_secondary: str
    text_muted: str
    accent: str
    accent_hover: str
    secondary_accent: str
    success: str
    warning: str
    error: str
    table_alt: str
    nav_active_bg: str
    nav_active_text: str


DARK_PALETTE = ThemePalette(
    name="Stellar Obsidian",
    is_dark=True,
    bg_root="#080808",
    bg_secondary="#0E1015",
    bg_card="#12161E",
    bg_elevated="#181D27",
    bg_input="#0B0E14",
    border="rgba(255, 255, 255, 0.09)",
    border_hover="rgba(0, 242, 255, 0.45)",
    text_primary="#F3F4F6",
    text_secondary="#D1D5DB",
    text_muted="#9CA3AF",
    accent="#00F2FF",
    accent_hover="#00C8D4",
    secondary_accent="#A855F7",
    success="#10B981",
    warning="#F59E0B",
    error="#EF4444",
    table_alt="#151A24",
    nav_active_bg="rgba(0, 242, 255, 0.11)",
    nav_active_text="#00F2FF",
)

LIGHT_PALETTE = ThemePalette(
    name="Arctic Light",
    is_dark=False,
    bg_root="#F4F6FA",
    bg_secondary="#ECEFF5",
    bg_card="#FFFFFF",
    bg_elevated="#F8FAFC",
    bg_input="#F8FAFC",
    border="rgba(15, 23, 42, 0.10)",
    border_hover="rgba(2, 132, 199, 0.45)",
    text_primary="#111827",
    text_secondary="#374151",
    text_muted="#6B7280",
    accent="#0284C7",
    accent_hover="#0369A1",
    secondary_accent="#7C3AED",
    success="#059669",
    warning="#D97706",
    error="#DC2626",
    table_alt="#F8FAFC",
    nav_active_bg="rgba(2, 132, 199, 0.10)",
    nav_active_text="#0284C7",
)

PALETTES: Dict[str, ThemePalette] = {
    "dark": DARK_PALETTE,
    "light": LIGHT_PALETTE,
}


def build_stylesheet(theme: str = "dark") -> str:
    p = PALETTES.get(theme, DARK_PALETTE)
    primary_btn_text = "#080808" if p.is_dark else "#FFFFFF"
    return f"""
QMainWindow, QWidget#RootWindow, QWidget#LoginRoot {{
    background-color: {p.bg_root};
    color: {p.text_primary};
    font-family: "Poppins", "Segoe UI", sans-serif;
    font-size: 13px;
}}

QFrame#Sidebar {{
    background-color: {p.bg_secondary};
    border-right: 1px solid {p.border};
}}

QFrame#TopBar, QFrame#ActionBar {{
    background-color: {p.bg_secondary};
    border-bottom: 1px solid {p.border};
}}

QFrame#ActionBar {{
    border-top: 1px solid {p.border};
    border-bottom: none;
}}

QFrame#ToastCard {{
    background-color: {p.bg_elevated};
    border: 1px solid {p.border_hover};
    border-radius: 10px;
}}

QFrame.Card {{
    background-color: {p.bg_card};
    border: 1px solid {p.border};
    border-radius: 12px;
}}

QFrame.CardHover {{
    background-color: {p.bg_elevated};
    border: 1px solid {p.border_hover};
    border-radius: 12px;
}}

QFrame.CardHighlight {{
    background-color: {p.bg_elevated};
    border: 1.5px solid {p.accent};
    border-radius: 12px;
}}

QLabel {{
    color: {p.text_primary};
    background: transparent;
}}

QLabel.Muted {{
    color: {p.text_muted};
    font-size: 12px;
}}

QLabel.SectionTitle {{
    color: {p.text_primary};
    font-family: "Orbitron", "Poppins", "Segoe UI", sans-serif;
    font-size: 13.5px;
    font-weight: 700;
    letter-spacing: 0.3px;
}}

QLabel.PageTitle {{
    color: {p.text_primary};
    font-family: "Orbitron", "Poppins", "Segoe UI", sans-serif;
    font-size: 19px;
    font-weight: 700;
    letter-spacing: 0.4px;
}}

QLabel.KpiValue {{
    color: {p.text_primary};
    font-family: "Orbitron", "Poppins", "Segoe UI", sans-serif;
    font-size: 20px;
    font-weight: 700;
}}

QPushButton {{
    background-color: {p.bg_elevated};
    color: {p.text_primary};
    border: 1px solid {p.border};
    border-radius: 8px;
    padding: 8px 14px;
    font-weight: 600;
}}

QPushButton:hover {{
    background-color: {p.bg_card};
    border-color: {p.border_hover};
}}

QPushButton:pressed {{
    padding-top: 9px;
    padding-bottom: 7px;
}}

QPushButton:disabled {{
    background-color: {p.bg_secondary};
    color: {p.text_muted};
    border-color: {p.border};
}}

QPushButton.Primary {{
    background-color: {p.accent};
    border: 1px solid {p.accent};
    color: {primary_btn_text};
    font-weight: 700;
}}

QPushButton.Primary:hover {{
    background-color: {p.accent_hover};
    border-color: {p.accent_hover};
}}

QPushButton.Success {{
    background-color: rgba(16, 185, 129, 0.16);
    border: 1px solid rgba(16, 185, 129, 0.45);
    color: {p.success};
    font-weight: 700;
}}

QPushButton.Success:hover {{
    background-color: rgba(16, 185, 129, 0.25);
}}

QPushButton.Warning {{
    background-color: rgba(245, 158, 11, 0.14);
    border: 1px solid rgba(245, 158, 11, 0.42);
    color: {p.warning};
    font-weight: 700;
}}

QPushButton.Warning:hover {{
    background-color: rgba(245, 158, 11, 0.24);
}}

QPushButton.Danger {{
    background-color: rgba(239, 68, 68, 0.14);
    border: 1px solid rgba(239, 68, 68, 0.42);
    color: {p.error};
    font-weight: 700;
}}

QPushButton.Danger:hover {{
    background-color: rgba(239, 68, 68, 0.24);
}}

QPushButton.NavBtn {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 8px;
    text-align: left;
    padding: 10px 12px;
    color: {p.text_muted};
    font-size: 13px;
    font-weight: 600;
}}

QPushButton.NavBtn:hover {{
    background-color: {p.bg_elevated};
    color: {p.text_primary};
}}

QPushButton.NavBtn[active="true"] {{
    background-color: {p.nav_active_bg};
    border-left: 3px solid {p.accent};
    color: {p.nav_active_text};
}}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QTextEdit, QPlainTextEdit {{
    background-color: {p.bg_input};
    color: {p.text_primary};
    border: 1px solid {p.border};
    border-radius: 8px;
    padding: 7px 11px;
    min-height: 20px;
    selection-background-color: {p.accent};
}}

QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border: 1px solid {p.accent};
}}

QComboBox QAbstractItemView {{
    background-color: {p.bg_card};
    color: {p.text_primary};
    border: 1px solid {p.border};
    selection-background-color: {p.nav_active_bg};
    selection-color: {p.text_primary};
}}

QCheckBox {{
    color: {p.text_primary};
    spacing: 8px;
}}

QProgressBar {{
    background-color: {p.bg_input};
    border: 1px solid {p.border};
    border-radius: 7px;
    text-align: center;
    color: {p.text_primary};
    font-weight: 700;
    min-height: 20px;
}}

QProgressBar::chunk {{
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {p.accent}, stop:1 {p.secondary_accent});
    border-radius: 6px;
}}

QTableWidget {{
    background-color: {p.bg_card};
    alternate-background-color: {p.table_alt};
    color: {p.text_primary};
    gridline-color: {p.border};
    border: 1px solid {p.border};
    border-radius: 10px;
    selection-background-color: {p.nav_active_bg};
    selection-color: {p.text_primary};
}}

QHeaderView::section {{
    background-color: {p.bg_elevated};
    color: {p.text_secondary};
    padding: 8px 10px;
    border: none;
    border-right: 1px solid {p.border};
    border-bottom: 1px solid {p.border};
    font-weight: 700;
    font-size: 12px;
}}

QTabWidget::pane {{
    border: 1px solid {p.border};
    background-color: {p.bg_card};
    border-radius: 10px;
}}

QTabBar::tab {{
    background-color: {p.bg_elevated};
    color: {p.text_muted};
    padding: 8px 16px;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    margin-right: 4px;
    font-weight: 600;
}}

QTabBar::tab:selected {{
    background-color: {p.accent};
    color: {primary_btn_text};
}}

QScrollArea {{
    border: none;
    background: transparent;
}}
"""


class StatCard(QFrame):
    """Spacious KPI tile with crisp header, Orbitron metric value, and non-truncating subtitle."""

    def __init__(self, title: str, value: str = "—", subtitle: str = "", accent: str = "#00F2FF") -> None:
        super().__init__()
        self.setProperty("class", "Card")
        self.setMinimumHeight(96)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 13, 16, 13)
        layout.setSpacing(5)

        top = QHBoxLayout()
        lbl_title = QLabel(title)
        lbl_title.setProperty("class", "Muted")
        dot = QLabel("●")
        dot.setStyleSheet(f"color: {accent}; font-size: 10px;")
        top.addWidget(lbl_title)
        top.addStretch()
        top.addWidget(dot)

        self.lbl_value = QLabel(value)
        self.lbl_value.setProperty("class", "KpiValue")
        self.lbl_sub = QLabel(subtitle)
        self.lbl_sub.setProperty("class", "Muted")
        self.lbl_sub.setWordWrap(True)

        layout.addLayout(top)
        layout.addWidget(self.lbl_value)
        layout.addWidget(self.lbl_sub)

    def set_data(self, value: str, subtitle: str | None = None) -> None:
        self.lbl_value.setText(value)
        if subtitle is not None:
            self.lbl_sub.setText(subtitle)
