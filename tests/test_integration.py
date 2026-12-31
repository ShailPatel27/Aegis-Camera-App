"""Run against an isolated local Worker with python -m unittest discover -s tests."""
import os
import tempfile
import unittest
import uuid
from pathlib import Path

import cv2
import numpy as np
import requests

from app.services.auth_client import AuthClient


class CameraIntegration(unittest.TestCase):
    def setUp(self):
        self.client = AuthClient()
        self.client.base_url = os.getenv("AEGIS_TEST_URL", "http://127.0.0.1:8791/aegis")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.client.session_path = Path(self.tmp.name) / "session.json"
        self.email = f"aegis-{uuid.uuid4()}@example.com"
        self.password = uuid.uuid4().hex

    def test_camera_workflow(self):
        session = self.client.register("Test", self.email, self.password)
        self.assertTrue(session["needs_camera_name"])
        session = self.client.complete_camera_setup(session["token"],session["user"],"Test camera")
        cid = session["camera"]["id"]
        self.assertEqual(self.client.login(self.email,self.password)["camera"]["id"],cid)
        self.assertEqual(self.client.refresh_session(session)["camera"]["name"],"Test camera")
        self.assertEqual(self.client.update_selected_camera(session,1)["selected_camera"],1)
        self.assertTrue(self.client.update_ai_toggle(session,"motion",True)["config"]["ai_toggles"]["motion"])
        self.client.set_camera_stream_state(session,True)
        self.client.set_camera_paused(session,False)
        auth = self.client._auth_headers(session["token"])
        url = self.client.base_url + "/api"
        camera = url + "/cameras/" + cid
        monitor = url + "/v1/monitor"
        def get(path):
            res = requests.get(monitor+path,headers=auth,timeout=15)
            res.raise_for_status()
            return res.json()
        frame = np.full((144,256,3),128,dtype=np.uint8)
        self.client.sync_face_profile(session,"Test face",[0.01]*9216,image_url=self.client._jpeg(frame))
        self.assertEqual(get("/faces")["faces"][0]["name"],"Test face")
        self.client.delete_face(session,"Test face")
        self.assertEqual(get("/faces")["faces"],[])
        self.client.create_alert(session,"motion","Test motion",frame_bgr=frame)
        alert = get("/alerts")["alerts"][0]
        self.assertEqual(alert["camera_name"],"Test camera")
        image = requests.get(self.client.base_url.removesuffix("/aegis")+alert["image_url"],headers=auth,timeout=15)
        self.assertEqual(cv2.imdecode(np.frombuffer(image.content,np.uint8),1).shape,frame.shape)
        self.client.ingest_analytics(session,total_detections=3,unique_people_entries=2)
        self.assertEqual(get("/dashboard")["stats"]["total_detections_today"],3)
        stats = get("/analytics?days=1")["stats"]
        self.assertEqual(stats["total_detections"],3)
        self.assertEqual(stats["total_people_detected"],2)
        self.assertEqual(stats["active_alerts"],1)
        other = self.client.register("Other","other-"+self.email,self.password)
        other_headers = self.client._auth_headers(other["token"])
        self.assertEqual(requests.get(camera+"/chunks/latest",headers=other_headers,timeout=15).status_code,404)
        self.assertEqual(requests.get(monitor+"/alerts",headers=other_headers,timeout=15).json()["alerts"],[])
        self.assertEqual(requests.patch(camera+"/stream",headers=other_headers,json={"enabled":False},timeout=15).status_code,404)
        requests.delete(camera,headers=auth,timeout=15).raise_for_status()
        self.client._logout(session["token"])
        self.assertEqual(requests.get(monitor+"/dashboard",headers=auth,timeout=15).status_code,401)
