#!/bin/bash
# Double-click launcher for macOS. First run sets everything up (1-2 minutes).
cd "$(dirname "$0")"
fail() { echo; echo "SETUP FAILED: $1"; read -p "Press Enter to close..."; exit 1; }

if [ ! -f .venv/.installed ]; then
  echo "=== Air Guitar Studio setup (first run takes 1-2 minutes) ==="
  PY=""
  for v in python3.12 python3.11 python3.10; do
    if command -v "$v" >/dev/null 2>&1; then PY=$v; break; fi
  done
  if [ ! -x .venv/bin/python ]; then
    if [ -n "$PY" ]; then
      echo "Using $PY"
      "$PY" -m venv .venv || fail "could not create venv"
    else
      echo "Getting Python 3.11 (your Python is too new for MediaPipe)..."
      if command -v uv >/dev/null 2>&1; then
        UV=uv
      else
        python3 -m venv .uvtool || fail "could not create helper venv"
        .uvtool/bin/python -m pip install --quiet uv || fail "could not install uv"
        UV=.uvtool/bin/uv
      fi
      "$UV" venv --seed --python 3.11 .venv || fail "could not get Python 3.11"
    fi
  fi
  .venv/bin/python -m pip install --upgrade pip || fail "could not upgrade pip"
  .venv/bin/python -m pip install -r requirements.txt || fail "could not install libraries"
  .venv/bin/python -c "import cv2, numpy, pygame, mediapipe" || fail "import verification failed"
  touch .venv/.installed
fi

echo "=== Starting Iron Man Air Guitar Studio (press Q to quit) ==="
.venv/bin/python air_guitar.py
echo
read -p "Finished. Press Enter to close this window..."
