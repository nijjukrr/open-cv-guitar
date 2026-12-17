"""
Iron-Man style AIR GUITAR  -  draw your own strings in the air and play them!

DRAW : PINCH thumb + index together, drag, then release  -> a new string appears
       (longer string = lower note, shorter = higher note)
PLAY : swipe your INDEX or MIDDLE fingertip (either hand) through a string
SIGNS: FIST = clear  |  ROCK-ON = undo  |  PALM = dark  |  3-FINGERS = scale
       THUMB UP = mute  |  THUMB DOWN = hud  |  SHAKA/PINKY = quit

Tech: Python + OpenCV (camera & drawing) + MediaPipe (hand tracking)
      + NumPy (maths) + pygame (sound)
See CODE_EXPLAINED.md for a full walkthrough.
"""
import os                   # platform check for camera backend
import time                 # timestamps for cooldowns and animations
import math                 # hypot (distance), pi, sin
import cv2                  # OpenCV: webcam, drawing, window
import numpy as np          # fast array maths for sound + images
import pygame               # plays the generated guitar sounds
import mediapipe as mp      # Google's hand-tracking model

SR = 44100                  # audio sample rate (samples per second, CD quality)
DARK_MODE = False           # True = dim the video so the glow pops more (toggle with B)


# =====================================================================
# 1) GUITAR SOUND  -  Karplus-Strong plucked-string synthesis
# =====================================================================
def pluck(freq, dur=2.0, decay=0.996):
    """Create a plucked-string sound at `freq` Hz lasting `dur` seconds."""
    n = int(SR * dur)                          # total samples in the sound
    period = max(2, int(SR / freq))            # samples in one vibration cycle
    buf = np.random.uniform(-1, 1, period)     # start with random noise ("the pluck")
    out = np.empty(n)                          # output buffer
    i = 0
    while i < n:                               # fill output one cycle at a time
        k = min(period, n - i)                 # last chunk may be shorter
        out[i:i + k] = buf[:k]                 # copy the current cycle out
        i += k
        # average each sample with its neighbour (low-pass filter) and fade a bit
        # -> noise slowly turns into a smooth, decaying string tone
        buf = decay * 0.5 * (buf + np.roll(buf, -1))
    a = (out * 0.35 * 32767).astype(np.int16)  # scale to 16-bit audio, lower volume
    stereo = np.column_stack([a, a])           # same sound in left + right speaker
    return pygame.sndarray.make_sound(np.ascontiguousarray(stereo))


def midi_hz(m):
    """Convert a MIDI note number (69 = A4) to frequency in Hz."""
    return 440.0 * 2 ** ((m - 69) / 12)


# Musical scales across guitar range (E2..G5, MIDI 40..79)
SCALES = [
    ("C PENTATONIC", [o + s for o in (36, 48, 60, 72) for s in (0, 2, 4, 7, 9)]),
    ("A MINOR BLUES", [o + s for o in (33, 45, 57, 69) for s in (0, 3, 5, 6, 7, 10)]),
    ("D DORIAN", [o + s for o in (38, 50, 62, 74) for s in (0, 2, 3, 5, 7, 9, 10)]),
    ("HIRAJOSHI", [o + s for o in (36, 48, 60, 72) for s in (0, 2, 3, 7, 8)]),
]
SCALES = [(name, sorted({m for m in notes if 40 <= m <= 79})) for name, notes in SCALES]
scale_idx = 0
SCALE_NAME, SCALE = SCALES[scale_idx]
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

pygame.mixer.pre_init(SR, -16, 2, 512)         # 44.1 kHz, 16-bit, stereo, small buffer = low lag
pygame.mixer.init()
pygame.mixer.set_num_channels(32)              # up to 32 notes ringing at the same time
print("Generating guitar sounds...")
NOTE_SOUNDS = {m: pluck(midi_hz(m)) for m in range(40, 80)}  # pre-build all notes once at startup


# =====================================================================
# 2) HELPER MATHS
# =====================================================================
def note_for_length(length):
    """Map string length in pixels to a note: long = low, short = high."""
    t = (min(max(length, 80), 900) - 80) / 820     # clamp to 80..900 px, scale to 0..1
    return int(round((1 - t) * (len(SCALE) - 1)))  # invert so longer -> lower index


def dist(a, b):
    """Straight-line distance between two (x, y) points."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _ccw(a, b, c):
    """True if points a -> b -> c turn counter-clockwise."""
    return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])


def crosses(p1, p2, a, b):
    """True if the finger's movement p1->p2 crosses the string a-b
    (classic line-segment intersection test)."""
    return _ccw(p1, a, b) != _ccw(p2, a, b) and _ccw(p1, p2, a) != _ccw(p1, p2, b)


def detect_sign(pts, size):
    """Classify static hand sign from landmarks without keyboard input."""
    wrist = pts[0]
    index_up, middle_up, ring_up, pinky_up = (
        dist(wrist, pts[tip]) > dist(wrist, pts[pip]) * 1.12
        for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18))
    )
    thumb_out = (
        dist(pts[4], pts[17]) > dist(pts[3], pts[17]) * 1.08
        and dist(pts[4], pts[5]) > 0.45 * size
    )
    fingers = (index_up, middle_up, ring_up, pinky_up)
    if fingers == (False, False, False, False):
        if dist(pts[4], pts[9]) > 0.60 * size:
            if pts[4][1] < pts[3][1] < pts[2][1] and pts[2][1] - pts[4][1] > 0.35 * size:
                return "MUTE"
            if pts[4][1] > pts[3][1] > pts[2][1] and pts[4][1] - pts[2][1] > 0.35 * size:
                return "HUD"
        if not thumb_out:
            return "CLEAR"
        return None
    if fingers == (True, False, False, True):
        return "UNDO"
    if fingers == (True, True, True, True) and thumb_out:
        return "DARK"
    if fingers == (True, True, True, False):
        return "SCALE"
    if fingers == (False, False, False, True):
        return "QUIT"
    return None


# =====================================================================
# 3) HAND TRACKING + CAMERA SETUP
# =====================================================================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2,                # track both hands
                       min_detection_confidence=0.6,   # how sure before "found a hand"
                       min_tracking_confidence=0.5)    # how sure to keep following it
CONNECTIONS = mp_hands.HAND_CONNECTIONS                # which of the 21 points to join with lines

cap = None
print("Opening camera... if your OS asks, click ALLOW.")
backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
for attempt in range(30):                     # retry for ~60 s (gives time to grant permission)
    cap = cv2.VideoCapture(0, backend)        # 0 = default webcam (DirectShow on Windows avoids MSMF stride error)
    if cap.isOpened() and cap.read()[0]:      # opened AND delivered a frame -> ready
        break
    cap.release()
    time.sleep(2)
else:                                         # loop finished without break -> no camera
    print("\nCamera not available. Allow camera access for your terminal app and run again.")
    raise SystemExit(1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)       # ask for 1280x720 (HD)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
print("Camera ready - pinch and drag to draw strings!")

# colours are BGR in OpenCV (Blue, Green, Red)
CYAN = (255, 200, 0)
ORANGE = (0, 140, 255)
WHITE = (255, 255, 230)

strings = []        # every drawn string: {"a": start, "b": end, "note": index, "last": time played}
drawing = {}        # hand label -> start point while that hand is pinching
last_pinch = {}     # hand label -> latest pinch point (used as the string's end)
prev_tip = {}       # (hand label, finger id) -> fingertip position in the previous frame
sign_state = {}     # hand label -> {"sign": name, "start": time, "latched": bool}
status_msg = ""     # short HUD feedback toast when a sign action fires
status_until = 0.0
show_hud = True
should_quit = False

SIGN_ORDER = ("CLEAR", "UNDO", "DARK", "SCALE", "MUTE", "HUD", "QUIT")
SIGNS = {
    "CLEAR": {"title": "CLEAR", "pose": "Fist",      "label": "FIST: CLEAR",       "hold": 1.0,  "color": ORANGE,         "fingers": (0, 0, 0, 0), "thumb": "tucked"},
    "UNDO":  {"title": "UNDO",  "pose": "Rock-On",   "label": "ROCK-ON: UNDO",     "hold": 0.7,  "color": CYAN,           "fingers": (1, 0, 0, 1), "thumb": "tucked"},
    "DARK":  {"title": "DARK",  "pose": "Open Palm", "label": "PALM: DARK/CLEAR",  "hold": 0.8,  "color": CYAN,           "fingers": (1, 1, 1, 1), "thumb": "out"},
    "SCALE": {"title": "SCALE", "pose": "3 Fingers", "label": "3-FINGERS: SCALE",  "hold": 0.8,  "color": (120, 255, 160), "fingers": (1, 1, 1, 0), "thumb": "tucked"},
    "MUTE":  {"title": "MUTE",  "pose": "Thumb Up",  "label": "THUMB UP: MUTE",    "hold": 0.45, "color": (0, 220, 255),  "fingers": (0, 0, 0, 0), "thumb": "up"},
    "HUD":   {"title": "HUD",   "pose": "Thumb Dn",  "label": "THUMB DN: HUD",     "hold": 0.7,  "color": CYAN,           "fingers": (0, 0, 0, 0), "thumb": "down"},
    "QUIT":  {"title": "QUIT",  "pose": "Shaka",     "label": "SHAKA/PINKY: QUIT", "hold": 1.4,  "color": (80, 80, 255),  "fingers": (0, 0, 0, 1), "thumb": "out"},
}


def draw_hand_icon(img, cx, cy, cfg, active):
    """Draw a mini stylized hand icon inside an OpenCV HUD card."""
    fg = cfg["color"] if active else WHITE
    dim = (90, 100, 110)
    # Palm base
    cv2.rectangle(img, (cx - 11, cy - 2), (cx + 12, cy + 13), fg if active else CYAN, 1)
    cv2.circle(img, (cx, cy + 6), 8, (40, 55, 65), -1)

    # Four fingers (index, middle, ring, pinky)
    for dx, up in zip((-9, -3, 3, 9), cfg["fingers"]):
        if up:
            cv2.line(img, (cx + dx, cy), (cx + int(dx * 1.2), cy - 17), fg, 2)
            cv2.circle(img, (cx + int(dx * 1.2), cy - 17), 2, fg, -1)
        else:
            cv2.line(img, (cx + dx, cy), (cx + dx, cy + 6), dim, 2)

    # Thumb orientation
    thumb = cfg["thumb"]
    if thumb == "up":
        cv2.line(img, (cx - 9, cy + 3), (cx - 15, cy - 16), fg, 2)
        cv2.circle(img, (cx - 15, cy - 16), 2, fg, -1)
    elif thumb == "down":
        cv2.line(img, (cx - 9, cy + 5), (cx - 15, cy + 21), fg, 2)
        cv2.circle(img, (cx - 15, cy + 21), 2, fg, -1)
    elif thumb == "out":
        cv2.line(img, (cx - 10, cy + 6), (cx - 19, cy - 4), fg, 2)
        cv2.circle(img, (cx - 19, cy - 4), 2, fg, -1)
    else:
        cv2.line(img, (cx - 9, cy + 6), (cx + 2, cy + 6), dim, 2)


def draw_hud_cards(frame, active_progress):
    """Render visual sign legend cards along the bottom of the OpenCV frame."""
    H, W = frame.shape[:2]
    n = len(SIGN_ORDER)
    margin = max(12, W // 64)
    gap = max(6, W // 128)
    card_h = 56 if W >= 900 else 46
    card_w = (W - 2 * margin - (n - 1) * gap) // n
    y1 = H - card_h - 14
    y2 = H - 14

    # Translucent dark bar behind all cards
    roi = frame[y1 - 6:H, 0:W]
    dark = np.zeros_like(roi)
    frame[y1 - 6:H, 0:W] = cv2.addWeighted(roi, 0.45, dark, 0.55, 0)

    for i, key in enumerate(SIGN_ORDER):
        cfg = SIGNS[key]
        x1 = margin + i * (card_w + gap)
        x2 = x1 + card_w
        prog = active_progress.get(key)
        active = prog is not None
        border_col = cfg["color"] if active else (110, 140, 155)

        cv2.rectangle(frame, (x1, y1), (x2, y2), border_col, 2 if active else 1)
        icon_cx = x1 + min(30, card_w // 4)
        icon_cy = (y1 + y2) // 2
        draw_hand_icon(frame, icon_cx, icon_cy, cfg, active)

        tx = icon_cx + 22
        font_scale = 0.48 if W >= 900 else 0.36
        cv2.putText(frame, cfg["title"], (tx, y1 + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, cfg["color"] if active else WHITE, 2 if active else 1)
        cv2.putText(frame, cfg["pose"], (tx, y1 + 42),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.82, CYAN, 1)

        if active:
            fill_w = max(2, int((card_w - 4) * prog))
            cv2.rectangle(frame, (x1 + 2, y2 - 5), (x1 + 2 + fill_w, y2 - 2), cfg["color"], -1)


# =====================================================================
# 4) DRAWING A STRING (straight when calm, wobbly when just plucked)
# =====================================================================
def draw_string(img_glow, img, s, now):
    a, b = np.array(s["a"], float), np.array(s["b"], float)
    age = now - s["last"]                                  # seconds since last pluck
    if age < 0.8:                                          # recently plucked -> vibrate
        amp = 14 * (1 - age / 0.8)                         # wobble size fades to 0
        d = b - a                                          # string direction
        normal = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-6)  # perpendicular
        t = np.linspace(0, 1, 40)[:, None]                 # 40 points along the string
        # sin(t*pi) keeps the ends fixed; sin(... + now*60) makes it move over time
        wave = np.sin(t * math.pi) * np.sin(t * math.pi * 6 + now * 60) * amp
        pts = (a + d * t + normal * wave).astype(np.int32)
        cv2.polylines(img_glow, [pts], False, ORANGE, 10)  # thick line on glow layer
        cv2.polylines(img, [pts], False, WHITE, 2)         # thin sharp core
    else:
        cv2.line(img_glow, s["a"], s["b"], CYAN, 6)
        cv2.line(img, s["a"], s["b"], WHITE, 2)
    for p in (s["a"], s["b"]):                             # glowing end points
        cv2.circle(img_glow, p, 10, CYAN, -1)
    m = SCALE[s["note"]]                                   # note name label, e.g. "G3"
    cv2.putText(img, f"{NOTE_NAMES[m % 12]}{m // 12 - 1}", (s["b"][0] + 10, s["b"][1]),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, CYAN, 2)


# =====================================================================
# 5) MAIN LOOP  -  runs ~30 times per second
# =====================================================================
while True:
    ok, frame = cap.read()                        # grab one webcam frame
    if not ok:
        break
    frame = cv2.flip(frame, 1)                    # mirror it, like a selfie
    H, W = frame.shape[:2]
    res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))  # MediaPipe wants RGB
    if DARK_MODE:                                 # optional: dim video so the glow pops
        frame = (frame * 0.45).astype(np.uint8)
    glow = np.zeros_like(frame)                   # separate black layer for glowing things
    now = time.time()
    seen = set()                                  # hands visible in this frame
    active_progress = {}                          # sign_key -> max hold progress across hands

    if res.multi_hand_landmarks:
        for hi, lm in enumerate(res.multi_hand_landmarks):
            label = res.multi_handedness[hi].classification[0].label   # "Left" / "Right"
            if label in seen:                     # rare: both hands got the same label
                label += "2"
            seen.add(label)
            # MediaPipe gives 0..1 positions -> convert to pixel coordinates
            pts = [(int(p.x * W), int(p.y * H)) for p in lm.landmark]

            # --- the "Iron Man" hand skeleton: dots + connecting lines ---
            for a, b in CONNECTIONS:
                cv2.line(glow, pts[a], pts[b], CYAN, 8)
                cv2.line(frame, pts[a], pts[b], WHITE, 2)
            for p in pts:
                cv2.circle(glow, p, 12, CYAN, -1)
                cv2.circle(frame, p, 4, (255, 255, 255), -1)

            # --- PINCH = draw a string, OR hold a hand sign for controls ---
            size = dist(pts[0], pts[9]) + 1e-6            # hand size: wrist -> middle knuckle
            pinch_d = dist(pts[4], pts[8])                # thumb tip <-> index tip
            pinch_pt = ((pts[4][0] + pts[8][0]) // 2,     # point between the two tips
                        (pts[4][1] + pts[8][1]) // 2)
            sign = detect_sign(pts, size) if drawing.get(label) is None else None

            if drawing.get(label) is None:                # not drawing yet
                if sign is None and pinch_d < 0.30 * size:  # fingers close -> start drawing
                    drawing[label] = pinch_pt
                    last_pinch[label] = pinch_pt
            else:                                         # currently drawing
                if pinch_d > 0.45 * size:                 # fingers opened -> finish string
                    start, end = drawing[label], last_pinch[label]
                    drawing[label] = None
                    if dist(start, end) >= 60:            # ignore tiny accidental pinches
                        length = dist(start, end)
                        strings.append({"a": start, "b": end,
                                        "length": length,
                                        "note": note_for_length(length),
                                        "last": 0})
                else:
                    last_pinch[label] = pinch_pt          # still pinching -> follow the hand

            if drawing.get(label) is not None:            # show the string being drawn
                sign_state.pop(label, None)
                cv2.line(glow, drawing[label], last_pinch[label], ORANGE, 6)
                cv2.line(frame, drawing[label], last_pinch[label], WHITE, 1)
                cv2.circle(glow, last_pinch[label], 18, ORANGE, -1)
                for f in (8, 12):                         # this hand can't play while drawing
                    prev_tip.pop((label, f), None)
                continue

            if sign is not None:
                st = sign_state.get(label)
                if st is None or st["sign"] != sign:
                    st = {"sign": sign, "start": now, "latched": False}
                    sign_state[label] = st

                cfg = SIGNS[sign]
                if not st["latched"]:
                    progress = min(1.0, (now - st["start"]) / cfg["hold"])
                    active_progress[sign] = max(active_progress.get(sign, 0.0), progress)
                    center = pts[9]
                    radius = max(28, int(size * 0.42))
                    cv2.ellipse(glow, center, (radius, radius), -90, 0, int(360 * progress), cfg["color"], 8)
                    cv2.ellipse(frame, center, (radius, radius), -90, 0, int(360 * progress), WHITE, 2)
                    cv2.putText(frame, f"{cfg['label']} ({int(progress * 100)}%)",
                                (center[0] - 90, max(30, center[1] - radius - 14)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, cfg["color"], 2)

                    if progress >= 1.0:
                        st["latched"] = True
                        status_until = now + 1.5
                        if sign == "CLEAR":
                            strings.clear()
                            status_msg = "CLEARED ALL STRINGS"
                        elif sign == "UNDO":
                            if strings:
                                strings.pop()
                                status_msg = "UNDID LAST STRING"
                            else:
                                status_msg = "NO STRINGS TO UNDO"
                        elif sign == "DARK":
                            DARK_MODE = not DARK_MODE
                            status_msg = f"DARK MODE {'ON' if DARK_MODE else 'OFF'}"
                        elif sign == "SCALE":
                            scale_idx = (scale_idx + 1) % len(SCALES)
                            SCALE_NAME, SCALE = SCALES[scale_idx]
                            for s in strings:
                                s["note"] = note_for_length(s["length"])
                            status_msg = f"SCALE: {SCALE_NAME}"
                        elif sign == "MUTE":
                            pygame.mixer.stop()
                            status_msg = "MUTED ALL SOUND"
                        elif sign == "HUD":
                            show_hud = not show_hud
                            status_msg = f"HUD {'ON' if show_hud else 'OFF'}"
                        elif sign == "QUIT":
                            status_msg = "QUITTING..."
                            should_quit = True
                else:
                    cv2.putText(frame, f"{cfg['label']} - RELEASE HAND",
                                (pts[9][0] - 110, max(30, pts[9][1] - 40)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 2)

                for f in (8, 12):                         # prevent strums while holding a control sign
                    prev_tip.pop((label, f), None)
                continue

            sign_state.pop(label, None)

            # --- PLAY: index (8) and middle (12) fingertips strum ---
            for f in (8, 12):
                cur = pts[f]
                p = prev_tip.get((label, f))              # where the tip was last frame
                if p is not None:
                    for s in strings:
                        # moved through the string AND not played in the last 0.15 s
                        if now - s["last"] > 0.15 and crosses(p, cur, s["a"], s["b"]):
                            NOTE_SOUNDS[SCALE[s["note"]]].play()
                            s["last"] = now               # also starts the wobble animation
                prev_tip[(label, f)] = cur
                cv2.circle(glow, cur, 16, ORANGE, -1)     # orange dot = "playing" fingertip

    # forget hands that left the camera view (avoids fake strums when they come back)
    for key in list(prev_tip):
        if key[0] not in seen:
            prev_tip.pop(key)
    for label in list(drawing):
        if label not in seen:
            drawing[label] = None
    for label in list(sign_state):
        if label not in seen:
            sign_state.pop(label)

    for s in strings:
        draw_string(glow, frame, s, now)

    # --- bloom / glow effect: blur the glow layer and add it on top (twice = brighter) ---
    glow = cv2.GaussianBlur(glow, (0, 0), 12)
    frame = cv2.add(frame, glow)
    if DARK_MODE:                                 # extra glow pass only in dark mode
        frame = cv2.add(frame, glow)

    # --- on-screen HUD & visual sign legend ---
    if show_hud:
        cv2.putText(frame, f"STRINGS: {len(strings)}", (40, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.15, WHITE, 3)
        cv2.putText(frame, f"SCALE: {SCALE_NAME}", (40, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.65, CYAN, 2)
        cv2.putText(frame, "PINCH + DRAG = draw string  |  swipe index/middle finger = play",
                    (40, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1)
        draw_hud_cards(frame, active_progress)

    if now < status_until and status_msg:
        cv2.putText(frame, status_msg, (320, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.95, ORANGE, 3)

    cv2.imshow("Air Guitar", frame)
    cv2.waitKey(1)                                # pump OpenCV GUI events (no keyboard controls)
    if should_quit or cv2.getWindowProperty("Air Guitar", cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()                                     # free the webcam
cv2.destroyAllWindows()
