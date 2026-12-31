@echo off
REM Double-click launcher for Windows. Requires Python 3.10-3.12 (MediaPipe 0.10.21).
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo === First-time setup, takes 1-2 minutes ===
  py -3.11 -m venv .venv || (echo Install Python 3.11 from python.org first & pause & exit /b 1)
  .venv\Scripts\python -m pip install --upgrade pip || (echo pip upgrade failed & pause & exit /b 1)
  .venv\Scripts\python -m pip install -r requirements.txt || (echo Dependency install failed & pause & exit /b 1)
)
.venv\Scripts\python -c "import cv2, numpy, pygame, mediapipe" || (
  echo === Repairing incomplete environment ===
  .venv\Scripts\python -m pip install -r requirements.txt || (echo Repair failed & pause & exit /b 1)
)
.venv\Scripts\python air_guitar.py
pause
