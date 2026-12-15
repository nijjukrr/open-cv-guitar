# 📖 Code Explained: Line by Line

This file walks through every part of [`air_guitar.py`](air_guitar.py), from top to bottom.
The program has **5 building blocks**:

1. **Sound**: make guitar notes from maths
2. **Helper maths**: distance, pitch from length, line crossing
3. **Hand tracking + camera setup**
4. **Drawing a string**: straight or vibrating
5. **Main loop**: read a frame → find hands → pinch/strum logic → glow → show (about 30×/sec)

---

## 0. Imports

```python
import time
import math
import cv2
import numpy as np
import pygame
import mediapipe as mp
```

| Line | Meaning |
|---|---|
| `import time` | Gives the current time, used for the cooldown and the vibration animation |
| `import math` | `math.hypot` (distance), `math.pi`, `math.sin` |
| `import cv2` | OpenCV: opens the webcam, draws shapes and text, shows the window |
| `import numpy as np` | Fast maths on arrays: sound samples and image pixels |
| `import pygame` | Plays sounds. Several notes can ring at once |
| `import mediapipe as mp` | Google's hand-tracking model |

```python
SR = 44100
```
The **sample rate**: 44,100 audio samples per second (CD quality). One second of sound is 44,100 numbers.

---

## 1. Guitar sound: Karplus-Strong synthesis

```python
def pluck(freq, dur=2.0, decay=0.996):
```
A function that builds one guitar note at frequency `freq` (Hz), `dur` seconds long. `decay` controls how quickly the note fades.

```python
    n = int(SR * dur)
```
The total number of samples. 2 seconds × 44,100 = 88,200 numbers.

```python
    period = max(2, int(SR / freq))
```
How many samples one vibration takes. A 110 Hz note repeats every 44100/110 ≈ 400 samples. A shorter period gives a higher pitch.

```python
    buf = np.random.uniform(-1, 1, period)
```
Fill one period with **random noise**. This is the "pluck": a burst of energy, like a pick hitting a string.

```python
    out = np.empty(n)
    i = 0
```
An empty output array, and a position counter.

```python
    while i < n:
        k = min(period, n - i)
        out[i:i + k] = buf[:k]
        i += k
```
Copy the current period into the output, one period at a time, until the output is full. The last chunk can be shorter.

```python
        buf = decay * 0.5 * (buf + np.roll(buf, -1))
```
**This one line is the Karplus-Strong algorithm.** Each sample becomes the average of itself and its neighbour (`np.roll` shifts the array by one). Averaging removes the harsh high frequencies, so the noise becomes a smooth tone. Multiplying by `decay` (0.996) makes it a little quieter each cycle, like a real string fading out.

```python
    a = (out * 0.35 * 32767).astype(np.int16)
```
Lower the volume (×0.35) and convert to 16-bit integers (−32768…32767), the format sound cards use.

```python
    stereo = np.column_stack([a, a])
    return pygame.sndarray.make_sound(np.ascontiguousarray(stereo))
```
Put the same sound in the left and right channels, then turn the array into a pygame `Sound` that can be played.

```python
def midi_hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)
```
Converts a **MIDI note number** to a frequency. Note 69 is A4 = 440 Hz. Each step up multiplies the frequency by 2^(1/12) (one semitone), and +12 doubles it (one octave).

```python
SCALE = [o + s for o in (36, 48, 60, 72) for s in (0, 2, 4, 7, 9)]
SCALE = [m for m in SCALE if 40 <= m <= 79]
```
Builds the **C major pentatonic scale** (C, D, E, G, A) across 4 octaves, then keeps a guitar-like range (E2 to G5). Pentatonic notes never clash, so **any strings you draw sound good together**.

```python
NOTE_NAMES = ["C", "C#", "D", ...]
```
Used to print note names such as "G3" next to each string.

```python
pygame.mixer.pre_init(SR, -16, 2, 512)
pygame.mixer.init()
pygame.mixer.set_num_channels(32)
```
Starts the audio system: 44.1 kHz, signed 16-bit, stereo, and a **small 512-sample buffer for low delay** (the sound plays as soon as you hit the string). 32 channels means up to 32 notes can ring at once.

```python
SOUNDS = [pluck(midi_hz(m)) for m in SCALE]
```
Builds every note **once at startup**, so playing a note later is instant.

---

## 2. Helper maths

```python
def note_for_length(length):
    t = (min(max(length, 80), 900) - 80) / 820
    return int(round((1 - t) * (len(SCALE) - 1)))
```
Turns a string's length in pixels into a note:
- clamp the length between 80 and 900 px
- scale it to 0…1 (`t`)
- `1 - t` flips it, so a **long string gives a low note** and a short string a high one, like a real guitar
- multiply by the number of notes to get an index into `SCALE`

```python
def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])
```
The straight-line (Pythagoras) distance between two points.

```python
def _ccw(a, b, c):
    return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])
```
Checks whether three points turn **counter-clockwise**. This is a building block for the next function.

```python
def crosses(p1, p2, a, b):
    return _ccw(p1, a, b) != _ccw(p2, a, b) and _ccw(p1, p2, a) != _ccw(p1, p2, b)
```
**Line-segment intersection.** Does the fingertip path `p1 → p2` cross the string `a → b`?
- The first check asks whether p1 and p2 are on **opposite sides** of the string.
- The second asks whether a and b are on **opposite sides** of the finger's path.
- If both are true, the two segments cross, so the string is played.

---

## 3. Hand tracking + camera setup

```python
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2,
                       min_detection_confidence=0.6,
                       min_tracking_confidence=0.5)
```
Creates the MediaPipe hand tracker:
- `max_num_hands=2` tracks both hands
- `min_detection_confidence=0.6` sets how sure the model must be before it says "this is a hand"
- `min_tracking_confidence=0.5` sets how sure it must be to keep following a hand between frames

```python
CONNECTIONS = mp_hands.HAND_CONNECTIONS
```
The list of which of the 21 points join together (wrist→thumb, knuckle→knuckle and so on). It's used to draw the skeleton.

**The 21 hand points (landmarks)** used in this code:

| # | Point |
|---|---|
| 0 | Wrist |
| 4 | Thumb tip |
| 8 | Index fingertip |
| 9 | Middle finger base knuckle |
| 12 | Middle fingertip |

```python
for attempt in range(30):
    cap = cv2.VideoCapture(0)
    if cap.isOpened() and cap.read()[0]:
        break
    cap.release()
    time.sleep(2)
else:
    print("Camera not available...")
    raise SystemExit(1)
```
Opens webcam `0` (the default one). On a Mac the first try often fails while the **camera permission popup** is showing, so the code retries every 2 seconds for about a minute. Python's `for … else` runs the `else` only if the loop finished **without** `break`, meaning the camera never worked.

```python
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
```
Asks the camera for HD 1280×720.

```python
CYAN = (255, 200, 0)
ORANGE = (0, 140, 255)
WHITE = (255, 255, 230)
```
Colours. **OpenCV uses BGR** (Blue, Green, Red), not RGB.

```python
strings = []
drawing = {}
last_pinch = {}
prev_tip = {}
```
The program's memory:
- `strings`: every string you drew, holding its start `a`, end `b`, `note`, and `last` (the time it was last played)
- `drawing`: for each hand that is pinching, where the pinch started
- `last_pinch`: the latest pinch position, which becomes the string's end point
- `prev_tip`: where each fingertip was **in the previous frame**, needed to detect crossing

---

## 4. Drawing a string

```python
def draw_string(img_glow, img, s, now):
    a, b = np.array(s["a"], float), np.array(s["b"], float)
    age = now - s["last"]
```
Draws one string. `age` is how many seconds ago it was plucked.

```python
    if age < 0.8:
        amp = 14 * (1 - age / 0.8)
```
For 0.8 s after a pluck the string **vibrates**. `amp` (the wobble size) starts at 14 px and shrinks to 0.

```python
        d = b - a
        normal = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-6)
```
`d` is the string's direction. `normal` points **at 90°** to it, the direction the string wobbles in. `1e-6` avoids dividing by zero.

```python
        t = np.linspace(0, 1, 40)[:, None]
        wave = np.sin(t * math.pi) * np.sin(t * math.pi * 6 + now * 60) * amp
```
40 points along the string:
- `sin(t·π)` is 0 at both ends and largest in the middle, so **the ends stay fixed** like a real string
- `sin(t·π·6 + now·60)` is a wave that **moves over time**
- `× amp` makes it fade out

```python
        pts = (a + d * t + normal * wave).astype(np.int32)
        cv2.polylines(img_glow, [pts], False, ORANGE, 10)
        cv2.polylines(img, [pts], False, WHITE, 2)
```
Each point is its position on the string plus a sideways wobble. It's drawn twice: **thick orange on the glow layer** and **thin white on the image** (the bright core).

```python
    else:
        cv2.line(img_glow, s["a"], s["b"], CYAN, 6)
        cv2.line(img, s["a"], s["b"], WHITE, 2)
```
When the string isn't vibrating, it's a straight cyan line.

```python
    for p in (s["a"], s["b"]):
        cv2.circle(img_glow, p, 10, CYAN, -1)
```
Glowing dots at both ends. `-1` means a filled circle.

```python
    m = SCALE[s["note"]]
    cv2.putText(img, f"{NOTE_NAMES[m % 12]}{m // 12 - 1}", ...)
```
Writes the note name, for example `G3`. `m % 12` gives the note letter and `m // 12 - 1` the octave.

---

## 5. Main loop

```python
while True:
    ok, frame = cap.read()
    if not ok:
        break
```
Grabs one frame from the webcam. Stops if the camera disconnects.

```python
    frame = cv2.flip(frame, 1)
```
Mirrors the image, so moving your right hand moves the right side of the screen, like a selfie.

```python
    H, W = frame.shape[:2]
    res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
```
Gets the image size, then runs **MediaPipe**. It needs RGB, but OpenCV gives BGR, so the frame is converted.

```python
    if DARK_MODE:
        frame = (frame * 0.45).astype(np.uint8)
    glow = np.zeros_like(frame)
```
- If **dark mode** is on (press **B**), dim the video to 45% so the glowing lines stand out more. By default the video stays **clear**
- `glow`: a separate **black image** where everything that should glow is drawn

```python
    now = time.time()
    seen = set()
```
The current time, and the hands seen in this frame.

### 5a. For each detected hand

```python
    if res.multi_hand_landmarks:
        for hi, lm in enumerate(res.multi_hand_landmarks):
            label = res.multi_handedness[hi].classification[0].label
            if label in seen:
                label += "2"
            seen.add(label)
```
Loop over the found hands. `label` is "Left" or "Right", used to tell the hands apart. If both get the same label (it happens sometimes), the second one becomes "Left2" or "Right2".

```python
            pts = [(int(p.x * W), int(p.y * H)) for p in lm.landmark]
```
MediaPipe gives positions as **fractions from 0 to 1**. Multiplying by the width and height gives **pixel coordinates**. `pts` now holds the 21 points.

```python
            for a, b in CONNECTIONS:
                cv2.line(glow, pts[a], pts[b], CYAN, 8)
                cv2.line(frame, pts[a], pts[b], WHITE, 2)
            for p in pts:
                cv2.circle(glow, p, 12, CYAN, -1)
                cv2.circle(frame, p, 4, (255, 255, 255), -1)
```
**The Iron Man hand.** Join the points with lines and draw dots: thick cyan on the glow layer and thin white on top.

### 5b. Pinch = draw a string

```python
            size = dist(pts[0], pts[9]) + 1e-6
            pinch_d = dist(pts[4], pts[8])
            pinch_pt = ((pts[4][0] + pts[8][0]) // 2, (pts[4][1] + pts[8][1]) // 2)
```
- `size`: hand size (wrist to middle knuckle). The pinch is measured against this, so it works **whether your hand is near the camera or far away**.
- `pinch_d`: the gap between the thumb tip and index tip.
- `pinch_pt`: the point halfway between them, which acts as the pen tip.

```python
            if drawing.get(label) is None:
                if pinch_d < 0.30 * size:
                    drawing[label] = pinch_pt
                    last_pinch[label] = pinch_pt
```
If this hand isn't drawing yet and the fingers are **closer than 30%** of the hand size, **drawing starts** here.

```python
            else:
                if pinch_d > 0.45 * size:
                    start, end = drawing[label], last_pinch[label]
                    drawing[label] = None
                    if dist(start, end) >= 60:
                        strings.append({...})
                else:
                    last_pinch[label] = pinch_pt
```
While drawing:
- if the fingers open **wider than 45%**, the pinch is released and a string is created from start to end, unless it's shorter than 60 px (accidental)
- otherwise the end point keeps following your hand

**Why 0.30 to start but 0.45 to stop?** This is called **hysteresis**. With a single threshold, small jitter around that value would start and stop drawing constantly. The gap between the two values prevents that.

```python
            if drawing.get(label) is not None:
                cv2.line(glow, drawing[label], last_pinch[label], ORANGE, 6)
                ...
                for f in (8, 12):
                    prev_tip.pop((label, f), None)
                continue
```
While pinching, the line being drawn is shown in orange. That hand's fingertip history is erased so it **doesn't accidentally play strings while drawing**. `continue` skips the play step for this hand.

### 5c. Play: strum detection

```python
            for f in (8, 12):
                cur = pts[f]
                p = prev_tip.get((label, f))
```
For the **index (8)** and **middle (12)** fingertips: `cur` is where the tip is now and `p` is where it was last frame.

```python
                if p is not None:
                    for s in strings:
                        if now - s["last"] > 0.15 and crosses(p, cur, s["a"], s["b"]):
                            SOUNDS[s["note"]].play()
                            s["last"] = now
```
For every string: if the fingertip's movement **crossed** it, and it wasn't played in the last **0.15 s** (the cooldown), **play its note** and save the time. Saving the time also starts the vibration animation.

```python
                prev_tip[(label, f)] = cur
                cv2.circle(glow, cur, 16, ORANGE, -1)
```
Remember this position for the next frame, and draw an orange dot on the playing fingertip.

### 5d. Clean-up, glow and display

```python
    for key in list(prev_tip):
        if key[0] not in seen:
            prev_tip.pop(key)
    for label in list(drawing):
        if label not in seen:
            drawing[label] = None
```
If a hand **left the camera view**, forget its history. Otherwise, when it comes back, the jump from the old position could fake a strum across every string.

```python
    for s in strings:
        draw_string(glow, frame, s, now)
```
Draw all the strings.

```python
    glow = cv2.GaussianBlur(glow, (0, 0), 12)
    frame = cv2.add(frame, glow)
    frame = cv2.add(frame, glow)
```
**The bloom (glow) effect:**
1. Blur the glow layer heavily, so the thick lines spread into a soft halo.
2. Add it on top of the image. `cv2.add` caps values at 255, so they don't overflow.
3. In dark mode, add it a second time for a brighter glow.

```python
    cv2.putText(frame, f"STRINGS: {len(strings)}", ...)
    cv2.putText(frame, "PINCH + DRAG = draw string | ...", ...)
    cv2.putText(frame, "C = clear   U = undo   Q = quit", ...)
```
Help text shown on screen.

```python
    cv2.imshow("Air Guitar", frame)
    k = cv2.waitKey(1) & 0xFF
```
Show the frame. `waitKey(1)` waits 1 ms for a key press (and lets the window refresh). `& 0xFF` keeps only the key code.

```python
    if k == ord("q"):
        break
    elif k == ord("c"):
        strings.clear()
    elif k == ord("u") and strings:
        strings.pop()
```
- **Q** quits the loop
- **C** deletes all strings
- **U** removes the last string
- **B** switches between clear video and dark (glow-heavy) video

```python
cap.release()
cv2.destroyAllWindows()
```
Free the webcam and close the window.

---

## 🧩 Summary

| Block | Key idea |
|---|---|
| Sound | Random noise + repeated averaging = plucked string (Karplus-Strong) |
| Scale | Pentatonic, so any combination sounds good |
| Tracking | MediaPipe gives 21 points per hand, converted to pixels |
| Drawing | Pinch distance relative to hand size, with two thresholds (hysteresis) |
| Playing | The fingertip's path between frames crosses a string (segment intersection) + cooldown |
| Visuals | Clear (or dark, with B) video + blurred glow layer + vibrating sine-wave strings |
| Loop | All of the above about 30 times per second |
