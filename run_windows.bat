@echo off
REM Double-click launcher for Windows. First run sets everything up (1-2 minutes).
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo === First-time setup, takes 1-2 minutes ===
  py -3.11 -m venv .venv || (echo Install Python 3.11 from python.org first & pause & exit /b)
  .venv\Scripts\python -m pip install --upgrade pip
  .venv\Scripts\python -m pip install -r requirements.txt
)
.venv\Scripts\python air_guitar.py
pause
