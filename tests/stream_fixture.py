"""Emit one synthetic video segment for the monitor browser integration test."""
import sys, os, json, time, tempfile
from pathlib import Path
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
import cv2, numpy as np, requests
with tempfile.TemporaryDirectory() as folder:
    os.chdir(folder)
    from app.services.auth_client import auth_client
    from app.services.recorder import ChunkRecorderService
    base,email,password=json.load(sys.stdin)
    auth_client.base_url=base
    first=auth_client.login(email,password)
    session=auth_client.complete_camera_setup(first["token"],first["user"],"Synthetic camera")
    auth_client.set_camera_stream_state(session,True)
    auth_client.ingest_analytics(session, total_detections=13,unique_people_entries=4)
    auth_client.sync_face_profile(session, "Test profile",[0.1]*9216)
    auth_client.create_alert(session,"motion","Synthetic movement",frame_bgr=np.zeros((256,320,3), dtype=np.uint8))
    errors=[]
    recorder=ChunkRecorderService(on_error=errors.append)
    recorder.start()
    for i in range(50):
        frame=np.zeros((360,640,3),dtype=np.uint8)
        cv2.putText(frame,"AEGIS TEST "+str(i),(100,170),cv2.FONT_HERSHEY_SIMPLEX,1.5,(255,200,30),3)
        cv2.circle(frame,(60+9*i,240),30,(255,120,55),-1)
        recorder.add_frame(frame)
        time.sleep(.102)
    recorder.frame_queue.join()
    recorder.task_queue.join()
    recorder.close()
    recorder.frame_queue.join()
    recorder.task_queue.join()
    if errors: raise Exception(errors)
    headers=auth_client._auth_headers(session['token'])
    response=requests.get(base+'/api/cameras/'+session['camera']['id']+'/chunks/latest',headers=headers,timeout=20)
    item=response.json()['chunks'][0]
    url=base.removesuffix('/aegis')+item['url']
    assert requests.get(url,timeout=20).status_code==401
    video=requests.get(url,headers={**headers,'Range':'bytes=0-1023'},timeout=20)
    assert video.status_code==206 and len(video.content)==1024,(video.status_code,len(video.content))
    print("Video upload / access / range passed")
    os.chdir(root)
