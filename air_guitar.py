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
    """Classify static hand sign cleanly without colliding with pinch or strum."""
    wrist = pts[0]
    up = []
    curled = []
    for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
        w_tip, w_pip = dist(wrist, pts[tip]), dist(wrist, pts[pip])
        m_tip, m_pip = dist(pts[mcp], pts[tip]), dist(pts[mcp], pts[pip])
        up.append(w_tip > w_pip * 1.15 and m_tip > m_pip * 1.35)
        curled.append(w_tip < w_pip * 1.12 or m_tip < m_pip * 1.30)

    idx_up, mid_up, ring_up, pinky_up = up
    idx_dn, mid_dn, ring_dn, pinky_dn = curled
    thumb_out = (
        dist(pts[4], pts[17]) > dist(pts[3], pts[17]) * 1.05
        and dist(pts[4], pts[5]) > 0.38 * size
    )

    # Thumbs up / down (fingers curled, thumb vertical & far from middle knuckle)
    if not idx_up and mid_dn and ring_dn and pinky_dn and dist(pts[4], pts[9]) > 0.55 * size:
        if pts[4][1] < pts[3][1] < pts[2][1] and pts[2][1] - pts[4][1] > 0.32 * size:
            return "MUTE"
        if pts[4][1] > pts[3][1] > pts[2][1] and pts[4][1] - pts[2][1] > 0.32 * size:
            return "HUD"

    # Closed fist (all 4 fingers curled tightly into palm, never triggered on extended pinch)
    if idx_dn and mid_dn and ring_dn and pinky_dn:
        if dist(wrist, pts[8]) < dist(wrist, pts[5]) * 1.30 and not thumb_out:
            return "CLEAR"
        return None

    if idx_up and mid_dn and ring_dn and pinky_up:
        return "UNDO"
    if idx_up and mid_up and ring_up and pinky_up and thumb_out:
        return "DARK"
    if idx_up and mid_up and ring_up and pinky_dn:
        return "SCALE"
    if idx_dn and mid_dn and ring_dn and pinky_up and dist(pts[4], pts[5]) > 0.38 * size:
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
    "CLEAR": {"title": "CLEAR", "pose": "Fist",      "label": "FIST: CLEAR",      "hold": 0.9,  "color": ORANGE,          "fingers": (0, 0, 0, 0), "thumb": "tucked"},
    "UNDO":  {"title": "UNDO",  "pose": "Rock-On",   "label": "ROCK-ON: UNDO",    "hold": 0.6,  "color": CYAN,            "fingers": (1, 0, 0, 1), "thumb": "tucked"},
    "DARK":  {"title": "DARK",  "pose": "Palm",      "label": "PALM: DARK MODE",  "hold": 0.7,  "color": CYAN,            "fingers": (1, 1, 1, 1), "thumb": "out"},
    "SCALE": {"title": "SCALE", "pose": "3 Fingers", "label": "3-FINGERS: SCALE", "hold": 0.7,  "color": (120, 255, 160), "fingers": (1, 1, 1, 0), "thumb": "tucked"},
    "MUTE":  {"title": "MUTE",  "pose": "Thumb Up",  "label": "THUMB UP: MUTE",   "hold": 0.45, "color": (0, 220, 255),   "fingers": (0, 0, 0, 0), "thumb": "up"},
    "HUD":   {"title": "HUD",   "pose": "Thumb Dn",  "label": "THUMB DN: HUD",    "hold": 0.6,  "color": CYAN,            "fingers": (0, 0, 0, 0), "thumb": "down"},
    "QUIT":  {"title": "QUIT",  "pose": "Shaka",     "label": "SHAKA: QUIT",      "hold": 1.2,  "color": (90, 90, 255),   "fingers": (0, 0, 0, 1), "thumb": "out"},
}


def draw_glass_panel(img, x1, y1, x2, y2, border_col, border_w=1, alpha=0.58):
    """Draw a translucent dark HUD panel with crisp corner accents."""
    H, W = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    dark = np.full_like(roi, (18, 22, 28))
    img[y1:y2, x1:x2] = cv2.addWeighted(roi, 1 - alpha, dark, alpha, 0)
    cv2.rectangle(img, (x1, y1), (x2, y2), border_col, border_w, cv2.LINE_AA)
    tick = min(8, (x2 - x1) // 4, (y2 - y1) // 4)
    for cx, cy, sx, sy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (cx, cy), (cx + sx * tick, cy), WHITE, 2, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + sy * tick), WHITE, 2, cv2.LINE_AA)


def draw_hand_icon(img, cx, cy, cfg, active):
    """Draw a clean, self-contained stylized hand icon inside a 48x48 badge."""
    fg = cfg["color"] if active else WHITE
    dim = (95, 110, 125)
    thumb = cfg["thumb"]

    if thumb in ("up", "down"):
        # Side-view fist with vertical thumb strictly inside +/-16 px
        palm = np.array([[cx - 4, cy - 3], [cx + 10, cy - 3], [cx + 10, cy + 9], [cx - 4, cy + 9]], np.int32)
        cv2.fillPoly(img, [palm], (55, 72, 84))
        cv2.polylines(img, [palm], True, CYAN if not active else fg, 1, cv2.LINE_AA)
        for ky in (-1, 3, 7):
            cv2.line(img, (cx + 1, cy + ky), (cx + 9, cy + ky), dim, 2, cv2.LINE_AA)
        ty = cy - 16 if thumb == "up" else cy + 16
        base_y = cy - 2 if thumb == "up" else cy + 8
        cv2.line(img, (cx - 2, base_y), (cx - 6, ty), fg, 3, cv2.LINE_AA)
        cv2.circle(img, (cx - 6, ty), 2, fg, -1, cv2.LINE_AA)
        return

    # Front-view tapered palm polygon strictly inside +/-16 px
    y_off = 5 if not any(cfg["fingers"]) and thumb == "tucked" else 0
    palm = np.array([
        [cx - 9, cy + 2 - y_off], [cx + 9, cy + 2 - y_off],
        [cx + 7, cy + 14 - y_off], [cx - 7, cy + 14 - y_off]
    ], np.int32)
    cv2.fillPoly(img, [palm], (55, 72, 84))
    cv2.polylines(img, [palm], True, CYAN if not active else fg, 1, cv2.LINE_AA)

    for (bx, tx), up in zip(((-7, -9), (-2, -2), (3, 4), (8, 10)), cfg["fingers"]):
        if up:
            cv2.line(img, (cx + bx, cy + 2 - y_off), (cx + tx, cy - 15 - y_off), fg, 2, cv2.LINE_AA)
            cv2.circle(img, (cx + tx, cy - 15 - y_off), 2, fg, -1, cv2.LINE_AA)
        else:
            cv2.circle(img, (cx + bx, cy + 4 - y_off), 2, fg if y_off else dim, -1, cv2.LINE_AA)

    if thumb == "out":
        cv2.line(img, (cx - 7, cy + 9), (cx - 16, cy - 1), fg, 2, cv2.LINE_AA)
        cv2.circle(img, (cx - 16, cy - 1), 2, fg, -1, cv2.LINE_AA)
    else:
        cv2.line(img, (cx - 7, cy + 8 - y_off), (cx + 3, cy + 8 - y_off), fg if y_off else dim, 2, cv2.LINE_AA)


def hud_card_rects(W, H):
    """Return list of (sign_key, x1, y1, x2, y2) for the bottom sign dock."""
    n = len(SIGN_ORDER)
    margin = max(18, W // 48)
    gap = max(8, W // 110)
    card_h = 70 if W >= 900 else 56
    card_w = (W - 2 * margin - (n - 1) * gap) // n
    y1 = H - card_h - 14
    y2 = H - 14
    return [(key, margin + i * (card_w + gap), y1, margin + i * (card_w + gap) + card_w, y2)
            for i, key in enumerate(SIGN_ORDER)]


def draw_hud_cards(frame, active_progress):
    """Render sleek visual sign legend cards along the bottom of the OpenCV frame."""
    H, W = frame.shape[:2]
    for key, x1, y1, x2, y2 in hud_card_rects(W, H):
        cfg = SIGNS[key]
        prog = active_progress.get(key)
        active = prog is not None
        border_col = cfg["color"] if active else (85, 115, 130)
        draw_glass_panel(frame, x1, y1, x2, y2, border_col, 2 if active else 1, alpha=0.68 if active else 0.58)

        badge_pad = 9
        badge_sz = (y2 - y1) - 2 * badge_pad
        bx1, by1 = x1 + badge_pad, y1 + badge_pad
        bx2, by2 = bx1 + badge_sz, by1 + badge_sz
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (45, 65, 78), -1)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), cfg["color"] if active else (90, 120, 135), 1, cv2.LINE_AA)
        draw_hand_icon(frame, (bx1 + bx2) // 2, (by1 + by2) // 2, cfg, active)

        tx = bx2 + 10
        font_scale = 0.50 if W >= 900 else 0.36
        cv2.putText(frame, cfg["title"], (tx, y1 + 27),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, cfg["color"] if active else WHITE, 2 if active else 1, cv2.LINE_AA)
        cv2.putText(frame, cfg["pose"], (tx, y1 + 49),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.80, CYAN, 1, cv2.LINE_AA)

        if active:
            fill_w = max(2, int((x2 - x1 - 6) * prog))
            cv2.rectangle(frame, (x1 + 3, y2 - 5), (x1 + 3 + fill_w, y2 - 2), cfg["color"], -1)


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

            # --- PINCH = draw a string, OR hold a hand sign / touch a HUD card ---
            size = dist(pts[0], pts[9]) + 1e-6            # hand size: wrist -> middle knuckle
            pinch_d = dist(pts[4], pts[8])                # thumb tip <-> index tip
            pinch_pt = ((pts[4][0] + pts[8][0]) // 2,     # point between the two tips
                        (pts[4][1] + pts[8][1]) // 2)
            tip_idx = pts[8]

            # Allow touching a bottom HUD card with index tip (when HUD is visible)
            hover_sign = None
            if show_hud and drawing.get(label) is None:
                for key, x1, y1, x2, y2 in hud_card_rects(W, H):
                    if x1 <= tip_idx[0] <= x2 and y1 <= tip_idx[1] <= y2:
                        hover_sign = key
                        break

            sign = hover_sign or (detect_sign(pts, size) if drawing.get(label) is None else None)
            index_extended = dist(pts[0], pts[8]) > dist(pts[0], pts[5]) * 1.15

            if drawing.get(label) is None:                # not drawing yet
                if hover_sign is None and index_extended and pinch_d < 0.30 * size:
                    drawing[label] = pinch_pt
                    last_pinch[label] = pinch_pt
                    sign = None                           # pinch takes priority over fist/etc.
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
        draw_glass_panel(frame, 18, 14, 340, 82, CYAN)
        cv2.putText(frame, f"STRINGS: {len(strings)}", (34, 46),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.90, WHITE, 2, cv2.LINE_AA)
        cv2.putText(frame, f"SCALE: {SCALE_NAME}", (34, 71),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, CYAN, 1, cv2.LINE_AA)

        hint = "PINCH: Draw  |  SWIPE: Play  |  SIGN or TAP"
        (hw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        hint_x1 = max(360, W - hw - 46)
        draw_glass_panel(frame, hint_x1, 14, W - 18, 54, (90, 125, 140))
        cv2.putText(frame, hint, (hint_x1 + 14, 39),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, WHITE, 1, cv2.LINE_AA)
        draw_hud_cards(frame, active_progress)

    if now < status_until and status_msg:
        (tw, _), _ = cv2.getTextSize(status_msg, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
        tx1 = max(20, W // 2 - tw // 2 - 24)
        tx2 = min(W - 20, W // 2 + tw // 2 + 24)
        draw_glass_panel(frame, tx1, 14, tx2, 58, ORANGE, 2, alpha=0.72)
        cv2.putText(frame, status_msg, (tx1 + 24, 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, ORANGE, 2, cv2.LINE_AA)

    cv2.imshow("Air Guitar", frame)
    cv2.waitKey(1)                                # pump OpenCV GUI events (no keyboard controls)
    if should_quit or cv2.getWindowProperty("Air Guitar", cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()                                     # free the webcam
cv2.destroyAllWindows()
