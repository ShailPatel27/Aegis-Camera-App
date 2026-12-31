"""Exercise the real detection loop and encoder without webcam or network access."""
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PyQt5.QtCore import Qt

from app.services import recorder
from core.ai_worker import AIWorker
from core.face_engine import FaceEngine


class ContinuousFeed(unittest.TestCase):
    def test_missing_classifier_does_not_abort_recognition(self):
        with patch.object(cv2.data, "haarcascades", "missing/"):
            engine = FaceEngine()
        self.assertTrue(engine.face_cascade.empty())
        self.assertEqual(engine.recognize(np.zeros((120, 160, 3), np.uint8)), [])

    def test_two_segments(self):
        session = {"camera": {"id": "test"}, "token": "offline"}
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(recorder, "LOCAL_CHUNKS_DIR", Path(tmp)), \
                patch.object(recorder.auth_client, "load_session", return_value=session), \
                patch.object(recorder.auth_client, "_request") as request, \
                patch("core.ai_worker.Camera") as camera:
            errors, segments = [], []
            service = recorder.ChunkRecorderService(on_error=errors.append)
            flags = dict.fromkeys(("motion", "crowd", "vehicle", "threat", "loiter", "emergency"), lambda: False)
            flags.update(intrusion=lambda: True, face_recognition=lambda: True)
            worker = AIWorker(flags)
            self.assertFalse(worker.face_engine.face_cascade.empty())

            def upload(method, path, **kwargs):
                video = cv2.VideoCapture(kwargs["data"].name)
                try:
                    segments.append((path, int(video.get(cv2.CAP_PROP_FRAME_COUNT)), video.read()[0]))
                finally:
                    video.release()
                return response

            response = request.return_value
            request.side_effect = upload
            camera.return_value.get_frame.side_effect = lambda: np.zeros((240, 320, 3), np.uint8)
            worker.raw_frame_ready.connect(service.add_frame, Qt.DirectConnection)
            service.start()
            try:
                worker.start()
                deadline = time.monotonic() + 60
                while worker.isRunning() and len(segments) < 2 and time.monotonic() < deadline:
                    time.sleep(0.1)
            finally:
                worker.stop()
                service.close()
                service.frame_queue.join()
                service.task_queue.join()
            self.assertEqual(errors, [])
            self.assertEqual(segments[:2], [("/api/cameras/test/chunks", recorder.FRAMES_PER_CHUNK, True)] * 2)
            camera.return_value.release.assert_called_once()
