# Aegis Camera

[Download Aegis Camera for Windows](https://github.com/ShailPatel27/Aegis-Camera-App/releases/latest/download/Aegis-Camera-Setup.exe) ? [Open the web monitor](https://me.lenex.dev/aegis)

Install on the Windows 10 or 11 x64 computer connected to the camera. Sign in with the account you use in the monitor, give the device a name, select the correct input and press **Start Feed**. The camera is off at launch. On the web, open **Live Monitoring** after the first five-second segment has uploaded. Save a recovery key under **Settings** on the web.

- **Pause** releases the webcam until resumed. **Stop Feed** on the PC requires a local restart.
- The PC performs detection and sends video, counts and alerts through the authenticated API. Enroll faces only with permission. Alert snapshots are optional.
- Sign out before giving a PC to someone else. The installer keeps user data under `%LOCALAPPDATA%\Aegis Camera\data` across upgrades and uninstallation. Delete that folder if you want to remove local logs, configuration and session data.
- A session expires after 30 days. Sign in again to reconnect.

## Development

Use 64-bit Python 3.11. See [Windows build instructions](WINDOWS_BUNDLE.md) for the required local model files and encoder. No Supabase or server credentials belong in the desktop project.

```powershell
python -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
venv\Scripts\python.exe main.py --self-test
venv\Scripts\python.exe main.py
```

For the local [monitor Worker](https://github.com/ShailPatel27/Aegis), set `MONITOR_BACKEND_URL=http://127.0.0.1:8791/aegis` in a development-only `.env` file. Run `venv\Scripts\python.exe -m unittest discover -s tests -v` against that local server. Tests create synthetic accounts and do not open the webcam.
