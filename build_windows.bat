@echo off
setlocal
cd /d "%~dp0"
if not exist venv\Scripts\python.exe exit /b 1
venv\Scripts\python.exe -m pip install -r requirements-build.txt || exit /b 1
venv\Scripts\python.exe -m PyInstaller --noconfirm --clean aegis_camera.spec || exit /b 1
if defined AEGIS_SIGNING_THUMBPRINT (
  powershell.exe -NoProfile -File "%~dp0sign_windows.ps1" -Target Camera || exit /b 1
) else (
  echo WARNING: No signing certificate selected. Building unsigned files.
)
start "" /wait "dist\AEGIS Camera\AEGIS Camera.exe" --self-test
if errorlevel 1 exit /b 1
if not defined ISCC set "ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if not exist "%ISCC%" set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
"%ISCC%" installer.iss || exit /b 1
if defined AEGIS_SIGNING_THUMBPRINT (
  powershell.exe -NoProfile -File "%~dp0sign_windows.ps1" -Target Installer || exit /b 1
)
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $hash=(Get-FileHash -LiteralPath 'release\Aegis-Camera-Setup.exe' -Algorithm SHA256).Hash.ToLowerInvariant(); Set-Content -LiteralPath 'release\SHA256SUMS.txt' -Encoding ascii -Value ($hash+'  Aegis-Camera-Setup.exe')" || exit /b 1
echo Ready: release\Aegis-Camera-Setup.exe
