import re
import subprocess
import threading
import time
from pathlib import Path
from queue import Empty, Full, Queue
from typing import Optional, Tuple

import cv2
from app.services.auth_client import auth_client

from config.settings import FFMPEG_PATH, RECORD_CHUNK_SECONDS, RECORD_FPS

FPS = RECORD_FPS
CHUNK_SECONDS = RECORD_CHUNK_SECONDS
FRAMES_PER_CHUNK = FPS * CHUNK_SECONDS
MAX_QUEUE_CHUNKS = 8
MAX_UPLOAD_LAG_SECONDS = max(30, CHUNK_SECONDS * 6)
LOCAL_CHUNK_MAX_AGE_SECONDS = max(90, CHUNK_SECONDS * 12)
LOCAL_CHUNKS_DIR = Path.cwd() / "data" / "chunks"


class ChunkRecorderService:
    def __init__(self, on_error=print):
        self._on_error = on_error
        self._closed = threading.Event()
        self._last_frame_at = 0.0
        self.camera_id: Optional[str] = None
        self.token = None
        self.running = False

        self.writer = None
        self.frame_count = 0
        self.current_chunk_ts = 0
        self.current_avi_path: Optional[Path] = None
        self.current_size = (0, 0)

        self.frame_queue: "Queue[Optional[object]]" = Queue(maxsize=max(FPS * 2, 20))
        self.task_queue: "Queue[Tuple[Path, int, str, str]]" = Queue(maxsize=MAX_QUEUE_CHUNKS)
        self.frame_worker_thread = threading.Thread(target=self._frame_writer_worker, daemon=True)
        self.frame_worker_thread.start()
        self.worker_thread = threading.Thread(target=self._encode_and_upload_worker, daemon=True)
        self.worker_thread.start()

        LOCAL_CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    def _safe_unlink(self, file_path: Path) -> None:
        try:
            file_path.unlink(missing_ok=True)
        except Exception:
            pass

    def _cleanup_local_chunks(self, now_ts: Optional[int] = None, force_all: bool = False) -> None:
        now_ts = now_ts or int(time.time())
        for pattern in ("chunk_*.avi", "chunk_*.mp4"):
            for path in LOCAL_CHUNKS_DIR.glob(pattern):
                match = re.match(r"^chunk_(\d+)\.(avi|mp4)$", path.name)
                if not match:
                    continue
                chunk_ts = int(match.group(1))
                if force_all or (now_ts - chunk_ts) > LOCAL_CHUNK_MAX_AGE_SECONDS:
                    self._safe_unlink(path)

    def _drop_queued_task(self, task: Tuple[Path, int, str, str], reason: str) -> None:
        avi_path, timestamp, _, _ = task
        mp4_path = avi_path.with_suffix(".mp4")
        self._safe_unlink(avi_path)
        self._safe_unlink(mp4_path)
        print(f"Dropped local chunk ({reason}): chunk_{timestamp}")

    def start(self) -> None:
        if self.running:
            return
        session = auth_client.load_session()
        if not session or not session["camera"].get("id"):
            raise RuntimeError("Sign in to a camera first.")
        self.camera_id = session["camera"]["id"]
        self.token = session["token"]
        self._cleanup_local_chunks()
        self.running = True
        print(f"Recorder started for camera {self.camera_id}")

    def stop(self) -> None:
        if not self.running:
            return
        self.running = False
        self._enqueue_control(None)
        print("Recorder stopped")

    def close(self):
        self.stop()
        self._closed.set()

    def add_frame(self, frame) -> None:
        if not self.running or self.camera_id is None:
            return
        if frame is None:
            return
        now = time.monotonic()
        if now < self._last_frame_at + 1 / FPS:
            return
        self._last_frame_at = max(now - 0.05, self._last_frame_at + 1 / FPS)
        self._enqueue_frame(frame)

    def _start_new_chunk(self, size: Tuple[int, int]) -> None:
        self.current_chunk_ts = max(self.current_chunk_ts + 1, int(time.time()))
        self.current_avi_path = LOCAL_CHUNKS_DIR / f"chunk_{self.current_chunk_ts}.avi"
        self.current_size = size
        self.frame_count = 0
        self.writer = cv2.VideoWriter(
            str(self.current_avi_path),
            cv2.VideoWriter_fourcc(*"MJPG"),
            FPS,
            size,
        )
        print("Chunk started:", self.current_avi_path.as_posix())

    def _finalize_current_chunk(self) -> None:
        if self.writer is None or self.current_avi_path is None or self.camera_id is None:
            return

        self.writer.release()
        self.writer = None

        if self.frame_count > 0:
            print("Chunk recorded:", self.current_avi_path.as_posix())
            task = (self.current_avi_path, self.current_chunk_ts, self.camera_id, self.token)
            while self.task_queue.full():
                try:
                    old_task = self.task_queue.get_nowait()
                    self._drop_queued_task(old_task, "uploader_backlog")
                    self.task_queue.task_done()
                except Empty:
                    break
            try:
                self.task_queue.put_nowait(task)
            except Full:
                self._drop_queued_task(task, "queue_full")
        else:
            self._safe_unlink(self.current_avi_path)

        self.current_avi_path = None
        self.frame_count = 0
        self._cleanup_local_chunks()

    def _enqueue_control(self, marker) -> None:
        try:
            self.frame_queue.put_nowait(marker)
        except Full:
            # Ensure control markers are not dropped when queue is saturated.
            try:
                self.frame_queue.get_nowait()
                self.frame_queue.task_done()
            except Empty:
                pass
            try:
                self.frame_queue.put_nowait(marker)
            except Full:
                pass

    def _enqueue_frame(self, frame) -> None:
        try:
            self.frame_queue.put_nowait(frame)
        except Full:
            # Drop oldest frame to keep UI thread non-blocking and maintain recency.
            try:
                self.frame_queue.get_nowait()
                self.frame_queue.task_done()
            except Empty:
                pass
            try:
                self.frame_queue.put_nowait(frame)
            except Full:
                pass

    def _frame_writer_worker(self) -> None:
        while True:
            try:
                item = self.frame_queue.get(timeout=1)
            except Empty:
                if self._closed.is_set():
                    return
                continue
            try:
                if item is None:
                    self._finalize_current_chunk()
                    continue

                if not self.running or self.camera_id is None:
                    continue

                frame = item
                h, w = frame.shape[:2]
                if w <= 0 or h <= 0:
                    continue

                size_changed = self.current_size != (w, h)
                if self.writer is None or size_changed:
                    self._finalize_current_chunk()
                    self._start_new_chunk((w, h))

                self.writer.write(frame)
                self.frame_count += 1

                if self.frame_count >= FRAMES_PER_CHUNK:
                    self._finalize_current_chunk()
            finally:
                self.frame_queue.task_done()

    def _encode_and_upload_worker(self) -> None:
        while True:
            try:
                avi_path, timestamp, camera_id, token = self.task_queue.get(timeout=1)
            except Empty:
                if self._closed.is_set() and not self.frame_worker_thread.is_alive():
                    return
                continue
            mp4_path = avi_path.with_suffix(".mp4")
            try:
                age_seconds = int(time.time()) - int(timestamp)
                if age_seconds > MAX_UPLOAD_LAG_SECONDS:
                    print(f"Skipping stale queued chunk: chunk_{timestamp} ({age_seconds}s old)")
                    continue

                subprocess.run(
                    [
                        FFMPEG_PATH,
                        "-y",
                        "-i",
                        str(avi_path),
                        "-r",
                        str(FPS),
                        "-vf", "scale=trunc(min(1280\\,iw)/2)*2:-2",
                        "-preset",
                        "ultrafast",
                        "-tune",
                        "zerolatency",
                        "-pix_fmt",
                        "yuv420p",
                        "-profile:v",
                        "baseline",
                        "-level",
                        "3.1",
                        "-movflags",
                        "+faststart",
                        "-vcodec",
                        "libx264",
                        str(mp4_path),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    timeout=25,
                    check=True,
                )
                if not self.running or self._closed.is_set():
                    continue
                with mp4_path.open("rb") as fp:
                    response = auth_client._request(
                        "POST", f"/api/cameras/{camera_id}/chunks",
                        headers={"Authorization": f"Bearer {token}", "Content-Type": "video/mp4"},
                        data=fp, timeout=20,
                    )
                    response.raise_for_status()
            except Exception as exc:
                if not self._closed.is_set():
                    self._on_error(f"Video upload failed: {exc}")
            finally:
                self._safe_unlink(avi_path)
                self._safe_unlink(mp4_path)
                self._cleanup_local_chunks()
                self.task_queue.task_done()
