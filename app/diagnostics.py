"""Offline smoke test for the installed build. Uses an isolated working directory."""
import subprocess
from unittest.mock import patch

import numpy as np
from PyQt5.QtWidgets import QApplication

from app.window import MainWindow
from app.pages.live import LivePage
from config.settings import FFMPEG_PATH
from core.detector import Detector
from core.emergency import HandPatternDetector


def self_test():
    app = QApplication([])
    window = MainWindow()
    window.show()
    app.processEvents()
    assert window.auth_page.login_btn.isEnabled()
    with patch.object(LivePage, "_sync_with_backend"):
        window._show_app({"token": "test", "user": {"name": "Test"}, "camera": {"id": "offline"}})
        app.processEvents()
        assert window.live_page.feed_state == "inactive"
        window.settings_page.save_settings()
        window.close()
    Detector().detect_with_botsort(np.zeros((320, 480, 3), dtype=np.uint8))
    detector = HandPatternDetector()
    if not detector.is_available():
        raise RuntimeError(detector.init_error)
    detector.landmarker.close()
    subprocess.run([FFMPEG_PATH, "-version"], check=True, stdout=subprocess.DEVNULL,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
