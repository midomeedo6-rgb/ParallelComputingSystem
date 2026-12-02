"""Entrypoint for PDCS Studio Desktop Application with Email Login & Main Workspace."""
from __future__ import annotations

import multiprocessing as mp
import sys


def main() -> int:
    # Required on Windows when spawning multiprocessing & Dask worker subprocesses
    mp.freeze_support()

    from PySide6.QtWidgets import QApplication
    from gui.login_screen import LoginScreen
    from gui.main_window import MainWindow
    from storage.user_session import UserProfile

    app = QApplication(sys.argv)
    app.setApplicationName("PDCS Studio")

    state = {"login": None, "main": None}

    def show_login() -> None:
        login = LoginScreen(on_authenticated=open_main)
        state["login"] = login
        login.show()

    def open_main(profile: UserProfile) -> None:
        win = MainWindow(user_profile=profile, on_logout=show_login)
        state["main"] = win
        win.show()
        if state["login"] is not None:
            state["login"].close()
            state["login"] = None

    show_login()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
