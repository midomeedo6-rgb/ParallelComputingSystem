"""Headless Qt offscreen smoke test verifying LoginScreen, Light/Dark themes, and all 6 GUI screens."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from core.controller import ExperimentController
from core.models import AlgorithmType, ExecutionMode, ExperimentConfig
from storage.database import DatabaseManager
from storage.experiment_repository import ExperimentRepository
from storage.user_session import UserProfile


def test_login_and_gui_six_screens_smoke(tmp_path):
    from PySide6.QtWidgets import QApplication
    from gui.login_screen import LoginScreen
    from gui.main_window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv)

    # 1) Verify LoginScreen email validation & authentication
    authed = []
    login = LoginScreen(on_authenticated=lambda prof: authed.append(prof))
    login.txt_email.setText("invalid-email")
    login._handle_login()
    assert len(authed) == 0 and login.lbl_error.text() != ""

    login.txt_email.setText("ahmed.ali@university.edu")
    login.txt_name.setText("Ahmed Ali")
    login.chk_remember.setChecked(False)
    login._handle_login()
    assert len(authed) == 1
    assert authed[0].email == "ahmed.ali@university.edu"
    assert authed[0].display_name == "Ahmed Ali"
    login.close()

    # 2) Verify MainWindow with profile, Light/Dark switching, and all 6 screens
    win = MainWindow(user_profile=UserProfile(email="ahmed.ali@university.edu", display_name="Ahmed Ali", remember_me=False))
    temp_repo = ExperimentRepository(DatabaseManager(str(tmp_path / "gui_smoke.db")))
    ctrl = ExperimentController(temp_repo)
    res = ctrl.run_experiment(
        ExperimentConfig(
            algorithm=AlgorithmType.MONTE_CARLO,
            execution_mode=ExecutionMode.SEQUENTIAL,
            dataset_size=5_000,
            chunk_size=2_500,
            random_seed=42,
        )
    )
    win.controller = ctrl
    win.screen_history.repository = temp_repo
    win._reload_all_data(focus_exp=res)

    # Toggle Light & Dark themes
    win.apply_theme("light")
    assert win._theme == "light"
    win.apply_theme("dark")
    assert win._theme == "dark"

    # Navigate across all 6 screens (with animated transition)
    for idx in range(6):
        win.navigate_to(idx, animated=True)
        assert win.stack.currentIndex() == idx

    for algo in [AlgorithmType.KMEANS, AlgorithmType.GRAPH, AlgorithmType.MONTE_CARLO]:
        win.screen_config.set_algorithm(algo)
        cfg = win.screen_config.build_config()
        assert cfg.algorithm == algo

    win.close()
    app.processEvents()
