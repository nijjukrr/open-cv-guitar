# 🎸 Iron Man Air Guitar Studio

A local-first **Python + OpenCV + MediaPipe + NumPy + pygame** virtual music studio. Draw guitar strings in the air, play floating Arc Drum pads, switch instruments per hand, and record & loop phrases with zero external audio files.

> 📖 See **[CODE_EXPLAINED.md](CODE_EXPLAINED.md)** for the full modular architecture and DSP walkthrough.

---

## ✨ Features

- **3 Tuned Synthesized Instruments + Dual-Hand Mode (`I`):**
  - `DUAL` *(default)*: **Left hand = Guitar** (Cyan) · **Right hand = Arc Synth** (Gold)
  - `GUITAR` — DC-free, fractional-delay tuned Karplus-Strong (`±2 cents` across MIDI 40–79)
  - `BASS` — warm octave-down Karplus-Strong + sub-fundamental
  - `SYNTH` — crisp FM harmonic pluck (`±0.1 cents`)
- **4 Floating Air Drum Pads (`D`):** `KICK`, `SNARE`, `HAT`, `TOM` synthesized in NumPy; triggered by downward fingertip velocity
- **Zero-Drift Loop Studio (`R` / `X`):** `IDLE → REC → LOOP → STOP` with monotonic timing, stable string IDs, event cap (`2000`), and live progress bar
- **Iron Man Visuals & Responsive Glass HUD:** Particle sparks, shockwave rings, rotating Arc Reactor palm reticles, quarter-res bloom glow, adaptive `1280×720` / `640×480` layout
- **Tracking & Reliability:** Speed-adaptive landmark smoothing, 3-frame gesture debounce, real mute toggle, silent fallback if audio device is missing, and `try/finally` resource cleanup
- **Privacy:** 100% local-first — no network calls, no telemetry, no saved webcam frames

---

## 🎮 Controls

### Hand Signs & Bottom HUD Cards
| Action | Hand Sign | Hold |
| --- | --- | --- |
| **Draw a string** | Pinch thumb + index, drag, release | — |
| **Play a string** | Swipe index or middle fingertip across it | — |
| **Hit an air drum** | Strike downward into KICK / SNARE / HAT / TOM | — |
| **Clear all strings** | Closed Fist | `0.9 s` |
| **Undo last string** | Rock-On (index + pinky up) | `0.6 s` |
| **Dark mode** | Open Palm (all 5 fingers) | `0.7 s` |
| **Switch scale** | 3 Fingers (index + middle + ring) | `0.7 s` |
| **Mute toggle** | Thumbs Up | `0.45 s` |
| **Toggle HUD** | Thumbs Down | `0.6 s` |
| **Quit** | Shaka (thumb + pinky out) | `1.2 s` |

### Keyboard Shortcuts
`R` Record/Loop/Stop · `X` Clear loop · `D` Air Drums · `I` Instrument Mode · `S` Scale · `B` Dark Mode · `M` Mute · `H` HUD · `U` Undo · `C` Clear strings · `Q`/`Esc` Quit

---

## 🚀 Setup & Run

Requires **Python 3.10–3.12** (MediaPipe `0.10.21` does not support Python 3.13+).

### Windows
Double-click **`run_windows.bat`**, or run manually:
```bat
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python air_guitar.py
```

### macOS
Double-click **`run_mac.command`**, or run manually:
```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python air_guitar.py
```

### Automated Tests
```powershell
python -m unittest discover -s tests -v
```

---

## 📊 Verified Performance Improvements

| Metric | Before | After |
| --- | --- | --- |
| `GUITAR` MIDI 40 pitch error | `+3602¢` (harmonic) | **`+2.0¢`** |
| `GUITAR` MIDI 57 pitch error | `0.00 Hz` (DC offset) | **`+0.0¢`** |
| `GUITAR` MIDI 79 pitch error | `+22.9¢` | **`-0.5¢`** |
| Audio bank startup synthesis | `12,590 ms` | **`5,628 ms`** (**2.2× faster**) |
| `1280×720` render avg | `49.29 ms` (`20.3 FPS` max) | **`14.15 ms`** (**`70.7 FPS` max, 3.5× faster**) |
| Automated tests | `0` | **`19 passed`** |

---

## Known Limitations
- Real webcam tracking quality, lighting sensitivity, and physical speaker latency must be validated on a device with Python 3.10–3.12, `mediapipe==0.10.21`, a webcam, and an audio output device.
- Automated tests use synthetic hand landmarks and headless rendering.
