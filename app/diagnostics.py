"""Offline smoke test for the installed build. Uses an isolated working directory."""
import subprocess
from unittest.mock import patch

import numpy as np
from PyQt5.QtWidgets import QApplication

from app.window import MainWindow
from app.pages.live import LivePage
from config.settings import FFMPEG_PATH
from core.ai_worker import AIWorker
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
        # Exercise both face detection paths and multiple tracking passes.
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        window.sidebar.setCurrentRow(2)
        app.processEvents()
        assert not window.register_page.face_engine.face_cascade.empty()
        with patch("core.ai_worker.Camera") as camera:
            camera.return_value.get_frame.side_effect = frame.copy
            worker = AIWorker(window.live_page._toggle_map())
            assert not worker.face_engine.face_cascade.empty()
            worker.raw_frame_ready.connect(window.register_page.on_live_frame)
            frames = []

            def count_frame(*args):
                frames.append(True)
                if len(frames) == 20:
                    worker.running = False

            worker.frame_ready.connect(count_frame)
            worker.run()
            assert len(frames) == 20 and window.register_page.current_frame is not None
        window.settings_page.save_settings()
        window.close()
    detector = HandPatternDetector()
    if not detector.is_available():
        raise RuntimeError(detector.init_error)
    detector.landmarker.close()
    subprocess.run([FFMPEG_PATH, "-version"], check=True, stdout=subprocess.DEVNULL,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
