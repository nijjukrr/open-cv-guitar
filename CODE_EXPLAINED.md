# 📖 Code Explained — Modular Studio Architecture

This guide matches the current modular **Iron Man Air Guitar Studio** codebase.

```text
open-cv-guitar/
├── main.py / air_guitar.py        # Thin entry points (launch AirGuitarStudio)
├── core/
│   ├── configuration.py           # StudioConfig + Iron Man BGR palette
│   └── application.py             # Main loop, event routing, try/finally cleanup
├── audio/
│   ├── synthesizers.py            # DC-free tuned Karplus-Strong, Bass, FM Synth, Drums
│   └── audio_engine.py            # pygame mixer wrapper, mute, panning, silent fallback
├── music/
│   ├── scales.py                  # MIDI↔Hz, note naming, 4 scales, safe length mapping
│   └── recording.py               # LoopEngine (IDLE → REC → LOOP → STOP, monotonic clock)
├── vision/
│   ├── geometry.py                # dist(), crosses(), intersection_point()
│   └── gesture_recognition.py     # detect_sign(), SignTracker (debounce), LandmarkSmoother
├── graphics/
│   ├── fx.py                      # ParticleSystem, shockwaves, arc reticle, drums, strings
│   └── hud.py                     # Responsive Glass HUD (1280×720 & 640×480) + ¼-res bloom
└── tests/                         # 19 automated unit, DSP, gesture, loop & integration tests
```

---

## 1. Execution Flow

```text
Webcam → Flip & RGB (writeable=False) → MediaPipe Hands
       → LandmarkSmoother (adaptive EMA)
       → SignTracker (3-frame debounce + hold timer) / Pinch hysteresis
       → Segment crossing (strings) & downward strike (drums)
       → AudioEngine (stereo panned pre-synthesized banks) + LoopEngine record
       → ParticleSystem + Quarter-res Bloom + Responsive Glass HUD
       → try/finally cleanup (camera, MediaPipe, audio, OpenCV windows)
```

---

## 2. Key Technical Improvements

### Tuned Karplus-Strong Synthesis (`audio/synthesizers.py`)
- Removes the random excitation mean (`buf -= np.mean(buf)`) so strings never carry a DC offset.
- Compensates for the `0.5`-sample phase delay of the 2-point loop filter using fractional-delay linear interpolation (`exact_delay = SR / freq - 0.5`).
- Normalizes decay per second (`0.001 ** ((period / SR) / t60_s)`) so bass and treble strings ring naturally.
- Verified by FFT across MIDI `40`–`79`: Guitar `±2.0 cents`, Arc Synth `±0.1 cents`.

### Audio Engine Safety (`audio/audio_engine.py`)
- Uses a `256`-sample stereo buffer for low playback latency.
- Supports master volume, per-instrument volume, stereo panning (`Left`/`Right` hands), and a true `muted` state toggle.
- If `pygame.mixer` cannot initialize (missing audio device), falls back cleanly to visual-only mode instead of crashing.

### Computer Vision Stability (`vision/`)
- **`LandmarkSmoother`**: Speed-adaptive exponential moving average — dampens small jitter when holding still while jumping immediately during fast strums.
- **`SignTracker`**: Requires `3` consecutive matching frames before starting the hold timer, preventing accidental flickers from resetting progress or firing actions.
- **Pinch Hysteresis**: Starts drawing below `0.30 × hand_size` and releases above `0.45 × hand_size`.

### Zero-Drift Recording & Looping (`music/recording.py`)
- Uses `time.monotonic()` everywhere so system clock changes cannot break cooldowns or loop sync.
- Each string receives a stable monotonic `id` so deleting/undoing strings never redirects loop hits to the wrong string.
- Bounded by `max_loop_events` (`2000`) to prevent unbounded memory growth.
- Wraps elapsed time with subtraction (`start_time += duration_s`) to avoid cumulative timing drift across repeated loops.

### Performance & HUD (`graphics/`)
- **Quarter-resolution Gaussian bloom** (`apply_bloom`) cuts bloom cost dramatically compared to full-resolution blur.
- **In-place ROI darkening** in `draw_glass_panel` avoids allocating temporary full-size buffers every frame.
- **`ParticleSystem`** reuses a single NumPy RNG and compacts arrays in `O(n)`.
- **Responsive HUD** adapts cleanly to both `1280×720` and `640×480` webcams without overlapping cards.

---

## 3. Running Tests

```powershell
python -m unittest discover -s tests -v
```
