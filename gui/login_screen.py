"""KubeStellar-inspired split-screen Email Login with animated 3D cluster constellation & password eye toggle."""
from __future__ import annotations

import re
from typing import Callable
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from gui.styles import build_stylesheet
from gui.widgets import MeshHeroCard, ToggleSwitch
from storage.user_session import (
    UserProfile,
    derive_name_from_email,
    load_user_profile,
    save_user_profile,
)


EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")


class LoginScreen(QWidget):
    """Split-screen cosmic Sign-In window with animated Multi-Cluster Sphere & Email authentication."""

    def __init__(self, on_authenticated: Callable[[UserProfile], None]) -> None:
        super().__init__()
        self.on_authenticated = on_authenticated
        self.profile = load_user_profile()
        self._theme = self.profile.theme if self.profile.theme in ("dark", "light") else "dark"
        self._pass_visible = False

        self.setObjectName("LoginRoot")
        self.setWindowTitle("PDCS Studio — Multi-Cluster Sign In")
        self.resize(1080, 660)
        self._init_ui()
        self.apply_theme(self._theme)

    def _init_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # LEFT SIDE (60%): Animated 3D Multi-Cluster Constellation Canvas
        self.hero = MeshHeroCard(compact=False)
        self.hero.setStyleSheet("border: none; border-radius: 0px;")
        h_lay = QVBoxLayout(self.hero)
        h_lay.setContentsMargins(32, 28, 28, 28)

        brand_row = QHBoxLayout()
        orb_badge = QLabel("⚛")
        orb_badge.setFixedSize(34, 34)
        orb_badge.setAlignment(Qt.AlignCenter)
        orb_badge.setStyleSheet(
            "background-color: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #38bdf8, stop:1 #6366f1);"
            "color: #ffffff; border-radius: 17px; font-size: 18px;"
        )
        brand_lbl = QLabel("PDCS STELLAR")
        brand_lbl.setStyleSheet("font-size: 20px; font-weight: 900; letter-spacing: 2px;")
        brand_row.addWidget(orb_badge)
        brand_row.addSpacing(8)
        brand_row.addWidget(brand_lbl)
        brand_row.addStretch()

        tagline1 = QLabel("Seamless Multi-Cluster Parallel Execution.")
        tagline1.setStyleSheet("font-size: 15px; font-weight: 600;")
        tagline2 = QLabel("Built for Scale, Fault Tolerance & Speed.")
        tagline2.setStyleSheet("font-size: 15px; font-weight: 700; color: #818cf8;")

        h_lay.addLayout(brand_row)
        h_lay.addSpacing(10)
        h_lay.addWidget(tagline1)
        h_lay.addWidget(tagline2)
        h_lay.addStretch()

        bottom_badges = QLabel("⚡ Sequential   •   🔥 Multiprocessing   •   🌐 Dask Distributed")
        bottom_badges.setProperty("class", "Muted")
        bottom_badges.setStyleSheet("font-size: 12px; font-weight: 600;")
        h_lay.addWidget(bottom_badges)

        # RIGHT SIDE (40%): Welcome Back & Glassmorphic Login Card
        right_panel = QWidget()
        r_lay = QVBoxLayout(right_panel)
        r_lay.setContentsMargins(36, 22, 36, 22)

        # Top theme switcher
        top_theme = QHBoxLayout()
        top_theme.addStretch()
        self.lbl_theme = QLabel("Dark Mode")
        self.lbl_theme.setProperty("class", "Muted")
        self.theme_toggle = ToggleSwitch(checked=(self._theme == "dark"))
        self.theme_toggle.toggled_theme.connect(
            lambda is_dark: self.apply_theme("dark" if is_dark else "light")
        )
        top_theme.addWidget(self.lbl_theme)
        top_theme.addWidget(self.theme_toggle)
        r_lay.addLayout(top_theme)
        r_lay.addStretch()

        welcome_lbl = QLabel("Welcome Back")
        welcome_lbl.setAlignment(Qt.AlignCenter)
        welcome_lbl.setStyleSheet("font-size: 26px; font-weight: 800;")
        r_lay.addWidget(welcome_lbl)
        r_lay.addSpacing(14)

        # Login Card
        card = QFrame()
        card.setProperty("class", "Card")
        c_lay = QVBoxLayout(card)
        c_lay.setContentsMargins(26, 24, 26, 24)
        c_lay.setSpacing(11)

        icon_box = QLabel("⚛")
        icon_box.setFixedSize(44, 44)
        icon_box.setAlignment(Qt.AlignCenter)
        icon_box.setStyleSheet(
            "background-color: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #2563eb, stop:1 #7c3aed);"
            "color: #ffffff; border-radius: 12px; font-size: 22px;"
        )
        icon_row = QHBoxLayout()
        icon_row.addStretch()
        icon_row.addWidget(icon_box)
        icon_row.addStretch()

        sub_title = QLabel("Access Your Dashboard")
        sub_title.setAlignment(Qt.AlignCenter)
        sub_title.setStyleSheet("font-size: 16px; font-weight: 700;")
        sub_desc = QLabel("Enter your email credentials below")
        sub_desc.setAlignment(Qt.AlignCenter)
        sub_desc.setProperty("class", "Muted")

        self.txt_email = QLineEdit()
        self.txt_email.setPlaceholderText("✉  name@university.edu or name@gmail.com")
        if self.profile.remember_me and self.profile.email:
            self.txt_email.setText(self.profile.email)
        self.txt_email.returnPressed.connect(self._handle_login)

        self.txt_name = QLineEdit()
        self.txt_name.setPlaceholderText("👤  Display Name (auto from email if blank)")
        if self.profile.remember_me and self.profile.display_name:
            self.txt_name.setText(self.profile.display_name)
        self.txt_name.returnPressed.connect(self._handle_login)

        # Password row with Eye toggle
        pass_row = QHBoxLayout()
        pass_row.setSpacing(6)
        self.txt_pass = QLineEdit()
        self.txt_pass.setEchoMode(QLineEdit.Password)
        self.txt_pass.setPlaceholderText("🔒  Password (optional)")
        self.txt_pass.returnPressed.connect(self._handle_login)
        self.btn_eye = QPushButton("👁")
        self.btn_eye.setFixedSize(36, 34)
        self.btn_eye.setCursor(Qt.PointingHandCursor)
        self.btn_eye.clicked.connect(self._toggle_password)
        pass_row.addWidget(self.txt_pass, stretch=1)
        pass_row.addWidget(self.btn_eye)

        self.chk_remember = QCheckBox("Remember me")
        self.chk_remember.setChecked(self.profile.remember_me)

        self.lbl_error = QLabel("")
        self.lbl_error.setStyleSheet("color: #ef4444; font-size: 12px; font-weight: 600;")

        self.btn_login = QPushButton("🌐  Sign In to PDCS Studio")
        self.btn_login.setProperty("class", "Primary")
        self.btn_login.setMinimumHeight(42)
        self.btn_login.setCursor(Qt.PointingHandCursor)
        self.btn_login.clicked.connect(self._handle_login)

        c_lay.addLayout(icon_row)
        c_lay.addWidget(sub_title)
        c_lay.addWidget(sub_desc)
        c_lay.addSpacing(4)
        c_lay.addWidget(self.txt_email)
        c_lay.addWidget(self.txt_name)
        c_lay.addLayout(pass_row)
        c_lay.addWidget(self.chk_remember)
        c_lay.addWidget(self.lbl_error)
        c_lay.addWidget(self.btn_login)

        r_lay.addWidget(card)
        r_lay.addStretch()

        footer = QLabel("Parallel & Distributed Computing Suite  •  PySide6 + Dask")
        footer.setAlignment(Qt.AlignCenter)
        footer.setProperty("class", "Muted")
        r_lay.addWidget(footer)

        root.addWidget(self.hero, 3)
        root.addWidget(right_panel, 2)

    def _toggle_password(self) -> None:
        self._pass_visible = not self._pass_visible
        self.txt_pass.setEchoMode(QLineEdit.Normal if self._pass_visible else QLineEdit.Password)
        self.btn_eye.setText("🙈" if self._pass_visible else "👁")

    def apply_theme(self, theme: str) -> None:
        self._theme = theme
        is_dark = theme == "dark"
        self.setStyleSheet(build_stylesheet(theme))
        self.hero.set_theme(is_dark)
        self.lbl_theme.setText("Dark Mode" if is_dark else "Light Mode")

    def _handle_login(self) -> None:
        email = self.txt_email.text().strip()
        if not EMAIL_REGEX.match(email):
            self.lbl_error.setText("Please enter a valid email address (e.g., user@gmail.com).")
            return
        self.lbl_error.setText("")
        name = self.txt_name.text().strip() or derive_name_from_email(email)
        profile = UserProfile(
            email=email,
            display_name=name,
            theme=self._theme,
            remember_me=self.chk_remember.isChecked(),
        )
        if profile.remember_me:
            save_user_profile(profile)
        else:
            save_user_profile(UserProfile(theme=self._theme, remember_me=False))
        self.on_authenticated(profile)
