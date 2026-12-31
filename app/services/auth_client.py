import json
import os
import base64
import threading
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple
from uuid import uuid4

import cv2
import requests
from dotenv import load_dotenv

from config.settings import (
    CAMERA_INDEX,
    DEFAULT_CROWD,
    DEFAULT_EMERGENCY,
    DEFAULT_FACE_RECOGNITION,
    DEFAULT_INTRUSION,
    DEFAULT_LOITER,
    DEFAULT_MOTION,
    DEFAULT_THREAT,
    DEFAULT_VEHICLE,
    FACE_DB_PATH,
)


if not getattr(sys, "frozen", False):
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")


class AuthClient:
    def __init__(self):
        self.base_url = os.getenv("MONITOR_BACKEND_URL", "https://me.lenex.dev/aegis").rstrip("/")
        self.session_path = Path("data/auth/session.json")
        self._lock = threading.RLock()
        self._closed_tokens = set()
        self._face_version = None

    @staticmethod
    def _ai_toggle_defaults() -> Dict[str, bool]:
        return {
            "intrusion": bool(DEFAULT_INTRUSION),
            "crowd": bool(DEFAULT_CROWD),
            "vehicle": bool(DEFAULT_VEHICLE),
            "threat": bool(DEFAULT_THREAT),
            "motion": bool(DEFAULT_MOTION),
            "loiter": bool(DEFAULT_LOITER),
            "emergency": bool(DEFAULT_EMERGENCY),
            "face_recognition": bool(DEFAULT_FACE_RECOGNITION),
            "screenshot": False,
        }

    def _normalize_ai_toggles(self, raw: Optional[Dict]) -> Dict[str, bool]:
        normalized = self._ai_toggle_defaults()
        if isinstance(raw, dict):
            for key in normalized.keys():
                if key in raw:
                    normalized[key] = bool(raw[key])
        return normalized

    def _merge_camera_with_defaults(self, camera: Dict) -> Dict:
        merged = dict(camera or {})
        config = merged.get("config")
        if not isinstance(config, dict):
            config = {}
        config = dict(config)
        config["ai_toggles"] = self._normalize_ai_toggles(config.get("ai_toggles"))
        merged["config"] = config
        return merged

    def _save_session(self, token: str, user: Dict, camera: Optional[Dict] = None):
        with self._lock:
            if token in self._closed_tokens:
                return
            self.session_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"token": token, "user": user, "camera": camera or {}, "server": self.base_url}
            tmp = self.session_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            tmp.replace(self.session_path)

    def clear_session(self):
        with self._lock:
            session = self.load_session()
            if session:
                self._closed_tokens.add(session["token"])
                threading.Thread(target=self._logout, args=(session["token"],), daemon=True).start()
            self.session_path.unlink(missing_ok=True)
            self._face_version = None
            Path(FACE_DB_PATH).unlink(missing_ok=True)

    def _logout(self, token):
        try:
            self._request("POST", "/api/v1/auth/logout", headers=self._auth_headers(token), timeout=8)
        except requests.RequestException:
            pass

    def load_session(self) -> Optional[Dict]:
        if not self.session_path.exists():
            return None
        try:
            data = json.loads(self.session_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("token") and data.get("user") and data.get("server") == self.base_url:
                return data
        except Exception:
            pass
        return None

    def _extract_auth_payload(self, payload: Dict) -> Tuple[str, Dict]:
        if payload.get("success") and isinstance(payload.get("data"), dict):
            data = payload["data"]
        else:
            data = payload
        token = data.get("access_token")
        user = data.get("user")
        if not token or not isinstance(user, dict):
            raise ValueError(payload.get("message") or payload.get("detail") or "Invalid auth response")
        return token, user

    @staticmethod
    def _normalize_embedding(values, target_dim: int = 9216):
        if not isinstance(values, (list, tuple)):
            return [0.0] * target_dim
        casted = []
        for v in values:
            try:
                casted.append(float(v))
            except Exception:
                casted.append(0.0)
        if len(casted) < target_dim:
            casted.extend([0.0] * (target_dim - len(casted)))
        if len(casted) > target_dim:
            casted = casted[:target_dim]
        return casted

    def _auth_headers(self, token: str) -> Dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    @staticmethod
    def _safe_json(response) -> Dict:
        try:
            payload = response.json()
        except ValueError:
            return {}
        return payload if isinstance(payload, dict) else {}

    @staticmethod
    def _response_error_message(response, fallback: str) -> str:
        payload = AuthClient._safe_json(response)
        message = payload.get("message") or payload.get("detail") or payload.get("error")
        if isinstance(message, str) and message.strip():
            return message.strip()

        text = (response.text or "").strip()
        content_type = response.headers.get("Content-Type", "")
        if text and "application/json" not in content_type.lower() and len(text) <= 160:
            return text

        if response.status_code in (401, 403):
            return "Invalid email or password."
        if response.status_code >= 500:
            return "Login service is temporarily unavailable. Please try again."
        if response.status_code:
            return f"{fallback} (HTTP {response.status_code})"
        return fallback

    @staticmethod
    def _jpeg(frame):
        if frame is None:
            return None
        height, width = frame.shape[:2]
        if width > 800:
            frame = cv2.resize(frame, (800, round(height * 800 / width)))
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii") if ok else None

    def _request(self, method, path, **kwargs):
        return requests.request(method, self.base_url + path, allow_redirects=False, **kwargs)

    def _device_id(self):
        path = self.session_path.with_name("device.txt")
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(str(uuid4()), encoding="ascii")
        return path.read_text(encoding="ascii").strip()

    def _get_existing_camera(self, token: str) -> Optional[Dict]:
        response = self._request("GET", "/api/cameras/", headers=self._auth_headers(token), timeout=20)
        if response.status_code in (401, 403):
            raise PermissionError("Session expired")
        if not response.ok:
            raise ValueError("Could not load cameras. Please try again.")
        device_id = self._device_id()
        for camera in response.json():
            if camera.get("device_id") == device_id:
                return self._merge_camera_with_defaults(camera)
        return None

    def get_current_user(self, token: str) -> Dict:
        response = self._request(
            "GET",
            "/api/v1/auth/me",
            headers=self._auth_headers(token),
            timeout=20,
        )
        if response.status_code in (401, 403):
            raise PermissionError("Session expired")
        if not response.ok:
            raise ValueError("Failed to validate user session")
        payload = response.json()
        if not isinstance(payload, dict) or not payload.get("id"):
            raise ValueError("Invalid user payload from backend")
        return payload

    def refresh_session(self, session: Dict) -> Dict:
        token, user = session["token"], session["user"]
        camera = self._get_existing_camera(token)
        if not camera or camera["id"] != session["camera"]["id"]:
            raise PermissionError("Camera removed. Sign in again to set it up.")
        self._save_session(token, user, camera)
        return {"token": token, "user": user, "camera": camera}

    def sync_faces_registry(self, session: Dict) -> Dict[str, Dict]:
        camera = session["camera"]
        version = (camera["id"], camera.get("face_version"))
        if self._face_version == version:
            return {}
        response = self._request("GET", "/api/v1/monitor/faces",
                                 params={"camera_id": camera["id"]},
                                 headers=self._auth_headers(session["token"]), timeout=20)
        response.raise_for_status()
        face_rows = response.json()["faces"]
        registry: Dict[str, Dict] = {}
        for row in face_rows:
            name = (row.get("name") or "").strip()
            if not name:
                continue
            embedding = row.get("embedding")
            if not isinstance(embedding, list) or len(embedding) == 0:
                continue

            role = str(row.get("role") or "user").lower()
            registry[name] = {
                "centroid": self._normalize_embedding(embedding, len(embedding)),
                "samples": int(row.get("samples") or 1),
                "role": role,
                "image_url": row.get("image_url"),
            }

        with self._lock:
            if session["token"] in self._closed_tokens:
                return {}
            db_path = Path(FACE_DB_PATH)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = db_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(registry), encoding="utf-8")
            tmp.replace(db_path)
            self._face_version = version
        return registry

    def _create_camera(self, token: str, user: Dict, camera_name: str) -> Dict:
        name = (camera_name or "").strip()
        if not name:
            raise ValueError("Camera name cannot be empty.")

        register_resp = self._request(
            "POST",
            "/api/cameras/register",
            headers={**self._auth_headers(token), "Content-Type": "application/json"},
            json={
                "name": name,
                "selected_camera": int(CAMERA_INDEX),
                "device_id": self._device_id(),
                "type": "webcam",
                "location": None,
                "config": {"ai_toggles": self._ai_toggle_defaults()},
            },
            timeout=20,
        )
        if not register_resp.ok:
            try:
                payload = register_resp.json()
                message = payload.get("detail") or payload.get("message") or "Failed to create camera"
            except Exception:
                message = "Failed to create camera"
            raise ValueError(message)

        payload = register_resp.json()
        camera_id = payload.get("camera_id")
        resolved_name = name
        camera_data = {}
        if isinstance(payload.get("camera"), list) and payload["camera"]:
            camera_data = payload["camera"][0]
            resolved_name = camera_data.get("name", resolved_name)
        created = {
            "id": camera_id,
            "name": resolved_name,
            "selected_camera": int(CAMERA_INDEX),
            "config": {"ai_toggles": self._ai_toggle_defaults()},
        }
        created.update(camera_data)
        return self._merge_camera_with_defaults(created)

    def _finalize_session(self, token: str, user: Dict, camera: Dict) -> Dict:
        user["camera_id"] = camera.get("id")
        self._save_session(token, user, camera)
        return {"token": token, "user": user, "camera": camera}

    def get_ai_toggles(self, session: Dict) -> Dict[str, bool]:
        camera = session.get("camera") if isinstance(session, dict) else None
        if not isinstance(camera, dict):
            return self._ai_toggle_defaults()
        config = camera.get("config")
        if not isinstance(config, dict):
            return self._ai_toggle_defaults()
        return self._normalize_ai_toggles(config.get("ai_toggles"))

    def refresh_camera(self, session: Dict) -> Optional[Dict]:
        if not isinstance(session, dict):
            return None
        token = session.get("token")
        if not token:
            return None
        latest = self._get_existing_camera(token)
        if not latest:
            return None
        self._save_session(token, session.get("user", {}), latest)
        return latest

    def update_selected_camera(self, session: Dict, selected_camera: int) -> Dict:
        if not isinstance(session, dict):
            raise ValueError("Missing session")

        token = session.get("token")
        user = dict(session.get("user", {}))
        camera = dict(session.get("camera", {}))
        camera_id = camera.get("id")
        if not token or not camera_id:
            raise ValueError("Missing authenticated camera session")

        response = self._request("PATCH", f"/api/cameras/{camera_id}/config",
                                 headers=self._auth_headers(token),
                                 json={"selected_camera": int(selected_camera)}, timeout=20)
        response.raise_for_status()
        camera = self._merge_camera_with_defaults(response.json()["camera"])
        self._save_session(token, user, camera)
        return camera

    def update_ai_toggle(self, session: Dict, toggle_key: str, enabled: bool) -> Dict:
        valid_keys = self._ai_toggle_defaults().keys()
        if toggle_key not in valid_keys:
            raise ValueError(f"Unknown AI toggle key: {toggle_key}")

        if not isinstance(session, dict):
            raise ValueError("Missing session")

        token = session.get("token")
        user = dict(session.get("user", {}))
        camera = dict(session.get("camera", {}))
        if not token or not camera.get("id"):
            raise ValueError("Missing authenticated camera session")

        camera = self._merge_camera_with_defaults(camera)
        config = dict(camera.get("config", {}))
        ai_toggles = self._normalize_ai_toggles(config.get("ai_toggles"))
        ai_toggles[toggle_key] = bool(enabled)
        config["ai_toggles"] = ai_toggles
        camera["config"] = config

        camera_id = camera.get("id")
        updated_camera = None

        # Primary write path: backend API, so monitor and camera stay in sync.
        response = self._request(
            "PATCH",
            f"/api/cameras/{camera_id}/config",
            headers={**self._auth_headers(token), "Content-Type": "application/json"},
            json={"config": {"ai_toggles": {toggle_key: bool(enabled)}}},
            timeout=20,
        )
        if response.status_code in (401, 403):
            raise PermissionError("Session expired")
        if response.ok:
            payload = response.json()
            candidate = payload.get("camera") if isinstance(payload, dict) else None
            if isinstance(candidate, dict):
                updated_camera = candidate
        else:
            raise ValueError("Failed to update AI toggles")

        if isinstance(updated_camera, dict):
            camera = self._merge_camera_with_defaults(updated_camera)

        self._save_session(token, user, camera)
        return camera

    def set_camera_stream_state(self, session: Dict, enabled: bool) -> Dict:
        if not isinstance(session, dict):
            raise ValueError("Missing session")

        token = session.get("token")
        user = dict(session.get("user", {}))
        camera = dict(session.get("camera", {}))
        camera_id = camera.get("id")
        if not token or not camera_id:
            raise ValueError("Missing authenticated camera session")

        response = self._request(
            "PATCH",
            f"/api/cameras/{camera_id}/stream",
            headers={**self._auth_headers(token), "Content-Type": "application/json"},
            json={"enabled": bool(enabled)},
            timeout=20,
        )
        if response.status_code in (401, 403):
            raise PermissionError("Session expired")
        if not response.ok:
            raise ValueError("Failed to update camera stream state")

        payload = response.json()
        updated = payload.get("camera") if isinstance(payload, dict) else None
        if isinstance(updated, dict):
            camera = self._merge_camera_with_defaults(updated)
        else:
            camera["status"] = "online" if enabled else "offline"
            camera = self._merge_camera_with_defaults(camera)

        self._save_session(token, user, camera)
        return camera

    def set_camera_paused(self, session: Dict, paused: bool) -> Dict:
        if not isinstance(session, dict):
            raise ValueError("Missing session")

        token = session.get("token")
        user = dict(session.get("user", {}))
        camera = dict(session.get("camera", {}))
        camera_id = camera.get("id")
        if not token or not camera_id:
            raise ValueError("Missing authenticated camera session")

        current_config = camera.get("config") if isinstance(camera.get("config"), dict) else {}
        config = dict(current_config)
        config["feed_paused"] = bool(paused)

        response = self._request(
            "PATCH",
            f"/api/cameras/{camera_id}/config",
            headers={**self._auth_headers(token), "Content-Type": "application/json"},
            json={"config": {"feed_paused": bool(paused)}},
            timeout=20,
        )
        if response.status_code in (401, 403):
            raise PermissionError("Session expired")
        if not response.ok:
            raise ValueError("Failed to update camera pause state")

        payload = response.json()
        updated = payload.get("camera") if isinstance(payload, dict) else None
        if isinstance(updated, dict):
            camera = self._merge_camera_with_defaults(updated)
        else:
            camera["config"] = config
            camera = self._merge_camera_with_defaults(camera)

        self._save_session(token, user, camera)
        return camera

    def register(self, name: str, email: str, password: str) -> Dict:
        try:
            response = self._request(
                "POST",
                "/api/v1/auth/register",
                json={"name": name, "email": email, "password": password},
                timeout=20,
            )
        except requests.RequestException:
            raise ValueError("Registration service is unavailable. Please check your connection and try again.")
        payload = self._safe_json(response)
        if not response.ok or not payload or not payload.get("success", True):
            raise ValueError(self._response_error_message(response, "Registration failed"))
        token, user = self._extract_auth_payload(payload)
        camera = self._get_existing_camera(token)
        if camera:
            return self._finalize_session(token, user, camera)
        return {"token": token, "user": user, "camera": None, "needs_camera_name": True}

    def login(self, email: str, password: str) -> Dict:
        try:
            response = self._request(
                "POST",
                "/api/v1/auth/login",
                json={"email": email, "password": password},
                timeout=20,
            )
        except requests.RequestException:
            raise ValueError("Login service is unavailable. Please check your connection and try again.")
        payload = self._safe_json(response)
        if not response.ok or not payload or not payload.get("success", True):
            raise ValueError(self._response_error_message(response, "Login failed"))
        token, user = self._extract_auth_payload(payload)
        camera = self._get_existing_camera(token)
        if camera:
            return self._finalize_session(token, user, camera)
        return {"token": token, "user": user, "camera": None, "needs_camera_name": True}

    def complete_camera_setup(self, token: str, user: Dict, camera_name: str) -> Dict:
        existing = self._get_existing_camera(token)
        camera = existing or self._create_camera(token, user, camera_name)
        return self._finalize_session(token, user, camera)

    def create_alert(
        self,
        session: Dict,
        alert_type: str,
        message: str,
        confidence: Optional[float] = None,
        image_url: Optional[str] = None,
        metadata: Optional[Dict] = None,
        face_name: Optional[str] = None,
        frame_bgr=None,
    ) -> Dict:
        if not isinstance(session, dict):
            raise ValueError("Missing session")

        token = session.get("token")
        camera = session.get("camera") if isinstance(session.get("camera"), dict) else {}
        camera_id = camera.get("id")
        if not token or not camera_id:
            raise ValueError("Missing authenticated camera session")

        resolved_image_url = image_url
        if not resolved_image_url and frame_bgr is not None:
            try:
                resolved_image_url = self._jpeg(frame_bgr)
            except Exception:
                resolved_image_url = None

        payload = {
            "camera_id": camera_id,
            "alert_type": alert_type,
            "message": message,
            "confidence": confidence,
            "image_url": resolved_image_url,
            "metadata": metadata or {},
            "face_name": face_name,
        }
        response = self._request(
            "POST",
            "/api/v1/monitor/alerts",
            headers={**self._auth_headers(token), "Content-Type": "application/json"},
            json=payload,
            timeout=20,
        )
        if response.status_code in (401, 403):
            raise PermissionError("Session expired")
        if not response.ok:
            detail = None
            try:
                err = response.json()
                detail = err.get("detail") or err.get("message")
            except Exception:
                detail = response.text.strip() or None
            raise ValueError(detail or f"Failed to create alert (HTTP {response.status_code})")
        return response.json()

    def ingest_analytics(
        self,
        session: Dict,
        total_detections: int = 0,
        people_detected: int = 0,
        unique_people_entries: int = 0,
        recognized_faces: int = 0,
        unknown_faces: int = 0,
        timestamp_iso: Optional[str] = None,
    ) -> Dict:
        if not isinstance(session, dict):
            raise ValueError("Missing session")

        token = session.get("token")
        camera = session.get("camera") if isinstance(session.get("camera"), dict) else {}
        camera_id = camera.get("id")
        if not token or not camera_id:
            raise ValueError("Missing authenticated camera session")

        payload = {
            "camera_id": camera_id,
            "total_detections": int(max(0, total_detections)),
            "people_detected": int(max(0, people_detected)),
            "unique_people_entries": int(max(0, unique_people_entries)),
            "recognized_faces": int(max(0, recognized_faces)),
            "unknown_faces": int(max(0, unknown_faces)),
            "timestamp": timestamp_iso,
        }

        response = self._request(
            "POST",
            "/api/v1/monitor/analytics/ingest",
            headers={**self._auth_headers(token), "Content-Type": "application/json"},
            json=payload,
            timeout=20,
        )
        if response.status_code in (401, 403):
            raise PermissionError("Session expired")
        if not response.ok:
            detail = None
            try:
                err = response.json()
                detail = err.get("detail") or err.get("message")
            except Exception:
                detail = response.text.strip() or None
            raise ValueError(detail or f"Failed to ingest analytics (HTTP {response.status_code})")
        return response.json()

    def sync_face_profile(self, session: Dict, name: str, embedding, role: str = "user", image_url: Optional[str] = None) -> Dict:
        if not isinstance(session, dict):
            raise ValueError("Missing session")
        user = session.get("user") if isinstance(session.get("user"), dict) else {}
        user_id = user.get("id")
        if not user_id:
            raise ValueError("Missing user id")

        clean_name = (name or "").strip()
        if not clean_name:
            raise ValueError("Face name is required")

        if embedding is None:
            raise ValueError("Missing face embedding")
        response = self._request("POST", "/api/v1/monitor/faces",
                                 headers=self._auth_headers(session["token"]),
                                 json={"name": clean_name, "role": role or "user",
                                       "embedding": self._normalize_embedding(embedding),
                                       "image_url": image_url}, timeout=20)
        if not response.ok:
            raise ValueError(self._response_error_message(response, "Face sync failed"))
        return response.json()["face"]

    def delete_face(self, session, name):
        response = self._request("DELETE", "/api/v1/monitor/faces",
                                 headers=self._auth_headers(session["token"]),
                                 params={"name": name}, timeout=15)
        response.raise_for_status()


auth_client = AuthClient()
