# 🎸 Iron Man Air Guitar Studio (Python + Hand Tracking)

Draw guitar strings **in the air**, play **floating Arc Drum pads**, switch **instruments per hand**, and **record & loop** full phrases — all with your webcam and **zero external audio files**.

> 📖 For a beginner-friendly breakdown of the original core pipeline, see **[CODE_EXPLAINED.md](CODE_EXPLAINED.md)**.

---

## ✨ What's New

- **3 Synthesized Instruments + Dual-Hand Mode** (`I` key):
  - **DUAL** *(default)*: **Left hand = Guitar** (Cyan) · **Right hand = Arc Synth** (Gold)
  - **GUITAR** (Karplus-Strong plucked string)
  - **BASS** (warm octave-down Karplus-Strong bass + sub)
  - **SYNTH** (FM-pluck harmonic lead)
- **4 Floating Air Drum Pads** (`D` key to toggle):
  - **KICK**, **SNARE**, **HAT** (hi-hat), and **TOM** — all synthesized purely in NumPy
  - Triggered by a downward fingertip strike with velocity sensitivity & cooldown
- **Record & Loop Engine** (`R` key to cycle `REC → LOOP → STOP`, `X` to clear):
  - Captures exact timing, hand/instrument, velocity, string hits, and drum strikes
  - Loops seamlessly with live sound, string vibration, particle sparks, and a top-right progress bar
- **Particle Sparks & Arc Shockwave Rings**:
  - Velocity-scaled glowing sparks burst from the **exact intersection point** on every pluck or drum hit
  - Expanding shockwave rings + rotating **Arc Reactor** palm reticles
- **Iron Man Gold / Red / Cyan Glass HUD**:
  - Translucent obsidian glass panels with gold corner ticks
  - Live **FPS**, string count, active scale, instrument mode, `MUTED` badge, and loop timer
- **Bug Fixes & Speed Upgrades**:
  - **Real Mute Toggle**: Mute now silences playback until toggled back on (fixes the one-shot stop bug)
  - **Keyboard Shortcuts Restored & Expanded** (`C`, `U`, `B`, `S`, `M`, `H`, `D`, `R`, `X`, `I`, `Q`/`Esc`)
  - **Lower Audio Latency**: Reduced mixer buffer (`256` samples) with stereo panning support
  - **Faster Bloom Glow**: Half-resolution Gaussian blur + read-only RGB buffer for MediaPipe inference

---

## 🎮 Controls

### Hand Signs & Bottom HUD Cards
Hold a hand sign anywhere on screen **or** hover your index fingertip over its bottom HUD card:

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

| Key | Action |
| --- | --- |
| `R` | Cycle Loop: **REC → LOOP → STOP** |
| `X` | Clear recorded loop |
| `D` | Toggle floating **Air Drums** |
| `I` | Cycle **Instrument Mode** (`DUAL` / `GUITAR` / `BASS` / `SYNTH`) |
| `S` | Cycle **Scale** (`C Pentatonic`, `A Minor Blues`, `D Dorian`, `Hirajoshi`) |
| `B` | Toggle **Dark Mode** |
| `M` | Toggle **Mute** |
| `H` | Toggle **HUD** |
| `U` | Undo last string |
| `C` | Clear all strings |
| `Q` / `Esc` | Quit |

---

## 🚀 How to run

### Windows
Double-click **`run_windows.bat`**, or run manually with **Python 3.10–3.12** (MediaPipe requires `<3.13`):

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

### Linux
```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python air_guitar.py
```

---

## 🧰 Tech Stack

| Package | Role |
| --- | --- |
| **Python 3.10–3.12** | Runtime (`mediapipe==0.10.21`) |
| **OpenCV** (`opencv-python`) | Webcam capture, glass HUD, particles, half-res bloom glow |
| **MediaPipe** | 21-point dual-hand landmark tracking |
| **NumPy** | Karplus-Strong, FM synth, bass, and drum waveform generation |
| **pygame** | Low-latency multi-channel stereo audio playback |

---

## 📁 Project Files

```text
open-cv-guitar/
├── air_guitar.py        # Full studio app (strings, drums, loop, FX, HUD)
├── CODE_EXPLAINED.md    # Beginner walkthrough of the core algorithms
├── requirements.txt     # Python dependencies
├── run_windows.bat      # Double-click Windows launcher
├── run_mac.command      # Double-click macOS launcher
└── README.md
```
