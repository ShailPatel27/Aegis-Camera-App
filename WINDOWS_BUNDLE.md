# Windows release

## Publisher signing

For signed builds, install the Windows SDK signing tools and configure a publicly trusted code-signing certificate with private-key access in the current user's Personal certificate store. Select the publisher by thumbprint before running the build.

```powershell
Get-ChildItem Cert:\CurrentUser\My -CodeSigningCert | Select-Object Subject, Thumbprint, NotAfter
$env:AEGIS_SIGNING_THUMBPRINT = 'REPLACE_WITH_CERTIFICATE_THUMBPRINT'
.\build_windows.bat
```

The build signs and timestamps the app before packaging and the installer after compilation. It verifies both signatures and generates the checksum last. If signing is requested and fails, stop the release. Without a thumbprint the build produces unsigned files. Keep private keys out of the repository. [Microsoft explains how SmartScreen reputation affects new downloads](https://learn.microsoft.com/en-us/windows/apps/package-and-deploy/smartscreen-reputation).

## Packaging

Build on Windows x64 with Python 3.11 and Inno Setup 6. Follow the virtual environment setup in the README. Place the following release inputs in the project directory.

- `models/yolov8n.pt` from Ultralytics YOLOv8
- `models/hand_landmarker.task` from MediaPipe Tasks
- `bin/ffmpeg.exe` with the libx264 encoder

The spec copies the frontal-face classifier from the installed OpenCV package into `_internal/cv2/data`. The packaged self-test runs 20 synthetic frames through the detection worker and registration preview and fails if the classifier is missing.

Run `venv\Scripts\python.exe -m unittest discover -s tests -p test_continuous_feed.py -v` for the offline recording regression test. It checks the missing-model fallback and verifies two consecutive playable video segments without opening a webcam or uploading footage.

These binary inputs are bundled in the installer and excluded from Git. Use the corresponding upstream releases and review the distributions' license and source notices when packaging. The desktop runtime also includes PyQt5, PyTorch and OpenCV.

Run `build_windows.bat`. Set the `ISCC` environment variable to the compiler executable if installed in a custom directory. The build uses the tracked PyInstaller spec, runs the offline test, then writes `release\Aegis-Camera-Setup.exe`. The offline test exercises the login and dashboard windows, settings persistence, object tracking, the hand landmark model and FFmpeg without opening a webcam or using a real account.

Test the installer in a clean Windows profile. Check that a fresh launch shows sign-in and that uninstall removes the program. Publish the setup file with the exact filename above and a SHA-256 checksum on a GitHub release. The monitor links to the latest stable release. Windows may show an unknown publisher warning for an unsigned build.
