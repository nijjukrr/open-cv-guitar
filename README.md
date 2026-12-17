# 🎸 Iron Man Air Guitar (Python + Hand Tracking)

Draw guitar strings **in the air** with your fingers and play them with your webcam.  
The program tracks your hands, draws an Iron Man-style glowing hand skeleton, and makes a real plucked-string sound whenever a fingertip crosses a string.

> 📖 Want to understand every line? Read **[CODE_EXPLAINED.md](CODE_EXPLAINED.md)**.

---

## ✨ Features

- ✋ **Hand tracking**: 21 glowing points per hand (MediaPipe)
- 🤏 **Pinch to draw strings**: pinch thumb + index, drag, release
- 🎵 **Length = pitch**: long strings play low notes, short strings play high notes
- 🎸 **Strum with 2 fingers**: index and middle fingertips of either hand
- 🔊 **No audio files**: the guitar sound is generated in code (Karplus-Strong algorithm)
- 🌟 **Iron Man glow**: bloom effect plus vibrating strings when plucked

---

## 🧰 Tech Stack

| Package | What it does |
|---|---|
| **Python 3.10–3.12** | The language (MediaPipe does **not** support 3.13+ yet) |
| **OpenCV** (`opencv-python`) | Reads the webcam, draws lines, dots, text and glow |
| **MediaPipe** | Google's ML model that finds 21 points on each hand |
| **NumPy** | Fast maths for sound waves and images |
| **pygame** | Plays the guitar notes (many at once) |

## 🧠 Algorithms used

| Algorithm | One-liner |
|---|---|
| Hand landmark detection | A neural network finds 21 points on each hand in every frame |
| Karplus-Strong synthesis | Averaging random noise again and again turns it into a plucked-string sound |
| Pentatonic scale | Only 5 notes that always sound good together, so any drawing sounds musical |
| Pinch detection | Thumb tip close to index tip (relative to hand size) = drawing |
| Hysteresis thresholds | Start pinch < 0.30, end pinch > 0.45, so the line doesn't flicker |
| Line-segment intersection | If the fingertip's path between two frames crosses a string, it plays |
| Cooldown / debounce | Stops one swipe from playing the same string twice (0.15 s) |
| Bloom effect | Thick lines on a black layer → blur → add on top = glow |
| Damped sine wave | A plucked string wobbles, then settles |

**The whole project in one line:**  
Webcam → MediaPipe finds fingers → pinch draws strings → fingertip crossing a string plays a Karplus-Strong sound → OpenCV adds the glow, 30 times a second.

```
Webcam frame → MediaPipe (find hands) → Logic (pinch? crossing?) → Draw glow + Play sound → repeat
```

---

## 🚀 How to run

### 🍎 Mac

**Easy way:** double-click **`run_mac.command`**. The first run installs everything (1–2 min).

> If macOS blocks it: right-click → **Open** → **Open**.  
> If needed, make it executable first: `chmod +x run_mac.command`

**Manual way:**
```bash
# 1. Get Python 3.11 (if you don't have 3.10–3.12)
brew install python@3.11

# 2. Create a virtual environment and install packages
cd iron-man-air-guitar
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# 3. Run
.venv/bin/python air_guitar.py
```

**Camera permission:** when asked, click **Allow** for Terminal.  
If no popup appears: **System Settings → Privacy & Security → Camera → turn ON Terminal**, then quit Terminal (Cmd+Q) and run again.

### 🪟 Windows

**Easy way:** double-click **`run_windows.bat`**. The first run installs everything.

**Manual way:**
1. Install **Python 3.11** from [python.org](https://www.python.org/downloads/) and tick **"Add python.exe to PATH"**.
2. Open Command Prompt in the project folder:
```bat
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python air_guitar.py
```

**Camera permission:** **Settings → Privacy & security → Camera** → turn on *Camera access* and *Let desktop apps access your camera*. Close Zoom/Teams if they are using the camera.

### 🐧 Linux
```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python air_guitar.py
```

---

## 🎮 How to play

| Action | How |
|---|---|
| **Draw a string** | Pinch thumb + index together → drag → release |
| **Play** | Swipe your **index** or **middle** fingertip through a string |
| **Clear all strings** | Hold a **Closed Fist** ✊ (`0.9 s`) or tap **CLEAR** |
| **Undo last string** | Hold **Rock-On** 🤘 — index + pinky up (`0.6 s`) or tap **UNDO** |
| **Clear / dark video** | Hold **Open Palm** 🖐️ — all 5 fingers open (`0.7 s`) or tap **DARK** |
| **Switch scale** | Hold **3 Fingers** 3️⃣ — index + middle + ring up (`0.7 s`) or tap **SCALE** |
| **Mute all sound** | Hold **Thumbs Up** 👍 (`0.45 s`) or tap **MUTE** |
| **Toggle HUD cards** | Hold **Thumbs Down** 👎 (`0.6 s`) or tap **HUD** |
| **Quit** | Hold **Shaka** 🤙 — thumb + pinky out (`1.2 s`), tap **QUIT**, or close the window |

**Tips:**
- Trigger any control either by holding its **hand sign** anywhere on screen or by pointing your **index fingertip** over its bottom HUD card.
- Use good light on your hands and a plain background for smooth tracking.
- Draw 4–5 strings of different lengths (like a harp), then sweep through them all.
- Sit about an arm's length from the camera so both hands are visible.

---

## 🛠 Troubleshooting

| Problem | Fix |
|---|---|
| `No matching distribution found for mediapipe` | Your Python is too new. Use Python **3.10, 3.11 or 3.12** |
| `externally-managed-environment` (Mac Homebrew) | Use a virtual environment (`.venv`) as shown above, or the launcher |
| `camera failed to properly initialize` / black window | Give camera permission to your terminal app and restart it |
| No sound | Check volume and output device |
| Tracking is jumpy | Better lighting, plain background, hands fully in frame |

---

## 🤖 Build it yourself with Claude (prompts)

This project was built with **Claude**. If you want to recreate or extend it, copy these prompts.

**Prompt 1: build the base version**
```text
Write a Python script for an "Iron Man style air guitar" using my webcam.
- Use MediaPipe Hands to track up to 2 hands and OpenCV to show the camera (mirrored).
- Draw the 21 hand landmarks as glowing cyan dots connected with lines on a darkened
  video, with a bloom/glow effect (draw on a separate layer, Gaussian blur, add back).
- Let me DRAW my own guitar strings: pinch thumb and index finger together, drag,
  and release to create a string between the start and end points. Use hysteresis
  thresholds relative to hand size so the pinch doesn't flicker. Ignore very short strings.
- The string length sets the pitch (longer = lower), using a pentatonic scale so
  everything sounds good together.
- Play a string when the index OR middle fingertip of either hand crosses it
  (line-segment intersection between the fingertip's previous and current position),
  with a short cooldown so one swipe plays once.
- Generate the guitar sound in code with the Karplus-Strong algorithm (NumPy) and play
  it with pygame. No audio files.
- Make plucked strings vibrate visually with a fading sine wave.
- Keys: C = clear strings, U = undo, B = toggle dark video, Q = quit. Show help text on screen.
- If the camera isn't ready yet (macOS permission), retry for about 60 seconds.
- Use Python 3.11 and pin mediapipe==0.10.21. Give me install and run steps
  for Mac and Windows.
```

**Prompt 2: explain the code**
```text
Explain this air guitar code line by line for a beginner. Group it into blocks
(sound, hand tracking, pinch drawing, strum detection, glow effect, main loop) and
give a one-line summary of each algorithm used.
```

**Prompt 3: extend it**
```text
Extend my air guitar project: [add drums when I tap in the air / different instrument
per hand / record and loop what I play / particle sparks when a string is hit].
Keep the same Iron Man glow style.
```

**Prompt 4: make a reel or YouTube script**
```text
Write a 30-second Instagram reel script and an 8-minute YouTube walkthrough outline
for my Python air guitar project (MediaPipe + OpenCV + Karplus-Strong sound).
Include the hook, on-screen text, caption and hashtags.
```

---

## 📁 Project files

```
iron-man-air-guitar/
├── air_guitar.py        # the full program (commented)
├── CODE_EXPLAINED.md    # line-by-line explanation
├── requirements.txt     # Python packages
├── run_mac.command      # double-click launcher for Mac
├── run_windows.bat      # double-click launcher for Windows
└── README.md
```

---

## 💡 Ideas to extend

- 🥁 Air drums (tap downward to hit)
- 🎹 A different instrument for each hand
- 🔁 Record and loop what you play
- ✨ Particle sparks when a string is plucked
- 🌐 A browser version with MediaPipe JS

If you build something cool with this, tag me! ⭐ Star the repo if you liked it.
