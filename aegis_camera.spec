# -*- mode: python ; coding: utf-8 -*-

from PyInstaller.utils.hooks import collect_all, collect_data_files
from cv2.data import haarcascades
from pathlib import Path

mp_datas, mp_binaries, hiddenimports = collect_all("mediapipe")
hiddenimports += ["lap", "ultralytics.trackers.bot_sort", "ultralytics.trackers.byte_tracker"]
datas = [
    (str(Path(haarcascades) / "haarcascade_frontalface_default.xml"), "cv2/data"),
    ("assets/icons/icon.ico", "assets/icons"),
    ("models/yolov8n.pt", "models"),
    ("models/hand_landmarker.task", "models"),
    ("bin/ffmpeg.exe", "bin"),
] + mp_datas + collect_data_files("ultralytics", includes=["**/*.yaml"])

a = Analysis(
    ["main.py"],
    pathex=[],
    binaries=mp_binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["supabase", "torchaudio", "tkinter"],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="AEGIS Camera",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon="assets/icons/icon.ico",
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="AEGIS Camera",
)
