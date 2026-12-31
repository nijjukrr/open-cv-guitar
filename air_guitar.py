"""
Iron-Man style AIR GUITAR STUDIO  -  draw strings in the air, play drums, loop phrases!

DRAW : PINCH thumb + index together, drag, release  -> create a glowing string
       (longer string = lower note, shorter = higher note)
PLAY : swipe INDEX or MIDDLE fingertip through any string (velocity-sensitive!)
DRUMS: tap downward into the floating Arc Drum pads (KICK / SNARE / HI-HAT / TOM)
LOOP : press R (or tap LOOP) to REC -> LOOP -> STOP  |  press X to clear loop
INST : press I (or tap INST) to cycle DUAL (L=Guitar, R=Synth) / GUITAR / BASS / SYNTH
SIGNS: FIST = clear | ROCK-ON = undo | PALM = dark | 3-FINGERS = scale
       THUMB UP = mute toggle | THUMB DOWN = hud | SHAKA = quit
KEYS : C=clear  U=undo  B=dark  S=scale  M=mute  H=hud  D=drums  R=loop  X=clear loop  I=inst  Q=quit

Tech : Python 3.10-3.12 + OpenCV + MediaPipe Hands + NumPy + pygame (zero audio files!)
"""
import math
import os
import time
import cv2
import mediapipe as mp
import numpy as np
import pygame

SR = 44100                  # CD-quality audio sample rate
DARK_MODE = False           # dim webcam so the Iron Man glow pops (toggle: B or Palm sign)

# =====================================================================
# IRON MAN PALETTE (OpenCV uses BGR ordering)
# =====================================================================
CYAN = (255, 220, 60)       # Arc-reactor cyan
GOLD = (50, 198, 255)       # Iron Man gold
RED = (68, 68, 245)         # Mark armor crimson
EMERALD = (120, 235, 110)   # Active loop / scale green
WHITE = (245, 250, 255)
GLASS_BG = (16, 18, 26)
DIM = (95, 110, 128)


# =====================================================================
# 1) SYNTHESIZED AUDIO ENGINE  -  Zero audio files!
#    3 String Instruments (Guitar / Bass / Arc Synth) + 4 Air Drums
# =====================================================================
def _to_stereo_sound(samples, pan=0.0, gain=0.38):
    """Convert mono float array in [-1, 1] to a stereo pygame Sound with panning."""
    peak = float(np.max(np.abs(samples))) + 1e-6
    norm = samples / max(1.0, peak)
    left_g = gain * math.sqrt(0.5 * (1.0 - max(-1.0, min(1.0, pan))))
    right_g = gain * math.sqrt(0.5 * (1.0 + max(-1.0, min(1.0, pan))))
    left = np.clip(norm * left_g * 32767.0, -32767, 32767).astype(np.int16)
    right = np.clip(norm * right_g * 32767.0, -32767, 32767).astype(np.int16)
    return pygame.sndarray.make_sound(np.ascontiguousarray(np.column_stack([left, right])))


def synth_guitar(freq, dur=1.8, decay=0.996):
    """Bright Karplus-Strong plucked electric/acoustic string."""
    n = int(SR * dur)
    period = max(2, int(SR / freq))
    buf = np.random.uniform(-1.0, 1.0, period).astype(np.float32)
    out = np.empty(n, dtype=np.float32)
    i = 0
    while i < n:
        k = min(period, n - i)
        out[i:i + k] = buf[:k]
        i += k
        buf = decay * 0.5 * (buf + np.roll(buf, -1))
    # Tiny gentle fade-out prevents clicks
    fade = min(n, int(SR * 0.04))
    out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return _to_stereo_sound(out, gain=0.45)


def synth_bass(freq, dur=1.9, decay=0.998):
    """Warm, deep octave-down Karplus-Strong bass tone."""
    bass_freq = max(41.2, freq * 0.5)
    n = int(SR * dur)
    period = max(2, int(SR / bass_freq))
    rng = np.random.default_rng(int(freq * 10))
    buf = rng.uniform(-1.0, 1.0, period).astype(np.float32)
    # Pre-smooth the excitation noise for a rounder finger-bass pluck
    buf = 0.25 * np.roll(buf, 1) + 0.5 * buf + 0.25 * np.roll(buf, -1)
    out = np.empty(n, dtype=np.float32)
    i = 0
    while i < n:
        k = min(period, n - i)
        out[i:i + k] = buf[:k]
        i += k
        buf = decay * 0.5 * (buf + np.roll(buf, -1))
    t = np.arange(n, dtype=np.float32) / SR
    sub = 0.35 * np.sin(2.0 * np.pi * bass_freq * t) * np.exp(-2.2 * t)
    mix = out * 0.85 + sub
    fade = min(n, int(SR * 0.05))
    mix[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return _to_stereo_sound(mix, gain=0.52)


def synth_arc_synth(freq, dur=1.3):
    """Crisp futuristic FM-pluck synth (Iron Man Arc harmonic lead)."""
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float32) / SR
    mod_env = np.exp(-8.5 * t)
    amp_env = (1.0 - np.exp(-160.0 * t)) * np.exp(-3.2 * t)
    mod = 1.8 * mod_env * np.sin(2.0 * np.pi * (freq * 2.0) * t)
    carrier = (
        0.72 * np.sin(2.0 * np.pi * freq * t + mod)
        + 0.28 * np.sin(2.0 * np.pi * (freq * 1.5) * t) * np.exp(-5.0 * t)
    )
    out = carrier * amp_env
    return _to_stereo_sound(out, gain=0.40)


def synth_kick():
    """Punchy synthesized kick drum (pitch-dropped sine)."""
    dur = 0.38
    t = np.arange(int(SR * dur), dtype=np.float32) / SR
    freq_env = 148.0 * np.exp(-19.0 * t) + 46.0
    phase = 2.0 * np.pi * np.cumsum(freq_env) / SR
    body = np.sin(phase) * np.exp(-7.5 * t)
    click = np.random.uniform(-1, 1, len(t)).astype(np.float32) * np.exp(-90.0 * t) * 0.25
    return _to_stereo_sound(np.tanh((body + click) * 1.4), gain=0.65)


def synth_snare():
    """Crisp synthesized snare drum (body tone + noise snap)."""
    dur = 0.26
    t = np.arange(int(SR * dur), dtype=np.float32) / SR
    noise = np.random.uniform(-1.0, 1.0, len(t)).astype(np.float32)
    # Simple high-pass feel via difference filter
    noise = noise - np.roll(noise, 1) * 0.7
    snap = noise * np.exp(-16.0 * t) * 0.85
    body = np.sin(2.0 * np.pi * (185.0 * np.exp(-8.0 * t) + 120.0) * t) * np.exp(-18.0 * t) * 0.55
    return _to_stereo_sound(snap + body, gain=0.52)


def synth_hihat():
    """Tight metallic closed hi-hat."""
    dur = 0.11
    t = np.arange(int(SR * dur), dtype=np.float32) / SR
    noise = np.random.uniform(-1.0, 1.0, len(t)).astype(np.float32)
    hp = noise - np.roll(noise, 1)
    ring = (
        np.sin(2 * np.pi * 3420 * t)
        + np.sin(2 * np.pi * 5180 * t)
        + np.sin(2 * np.pi * 7610 * t)
    ) * 0.12
    out = (hp * 0.85 + ring) * np.exp(-38.0 * t)
    return _to_stereo_sound(out, gain=0.38)


def synth_tom():
    """Warm resonant air-tom drum."""
    dur = 0.34
    t = np.arange(int(SR * dur), dtype=np.float32) / SR
    freq_env = 220.0 * np.exp(-11.0 * t) + 98.0
    phase = 2.0 * np.pi * np.cumsum(freq_env) / SR
    out = np.sin(phase) * np.exp(-8.5 * t)
    return _to_stereo_sound(np.tanh(out * 1.25), gain=0.55)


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

INSTRUMENT_MODES = ("DUAL", "GUITAR", "BASS", "SYNTH")
INST_COLORS = {"GUITAR": CYAN, "BASS": RED, "SYNTH": GOLD}
inst_mode_idx = 0


def midi_hz(m):
    return 440.0 * (2.0 ** ((m - 69) / 12.0))


def init_audio():
    """Initialize low-latency pygame mixer and synthesize all sound banks."""
    pygame.mixer.pre_init(SR, -16, 2, 256)     # 256-sample buffer -> ultra-low latency
    pygame.mixer.init()
    pygame.mixer.set_num_channels(48)
    print("Synthesizing Guitar, Bass, Arc Synth & Air Drum banks...")
    t0 = time.time()
    notes = {
        "GUITAR": {m: synth_guitar(midi_hz(m)) for m in range(40, 80)},
        "BASS": {m: synth_bass(midi_hz(m)) for m in range(40, 80)},
        "SYNTH": {m: synth_arc_synth(midi_hz(m)) for m in range(40, 80)},
    }
    drums = {
        "KICK": synth_kick(),
        "SNARE": synth_snare(),
        "HIHAT": synth_hihat(),
        "TOM": synth_tom(),
    }
    print(f"Audio banks ready in {time.time() - t0:.2f}s (no external files!)")
    return notes, drums


def instrument_for_hand(hand_label):
    mode = INSTRUMENT_MODES[inst_mode_idx]
    if mode == "DUAL":
        return "GUITAR" if hand_label.startswith("Left") else "SYNTH"
    return mode


# =====================================================================
# 2) HELPER MATHS & GESTURE RECOGNITION
# =====================================================================
def note_for_length(length):
    """Map string length (80..900 px) to scale index: long = low, short = high."""
    t = (min(max(length, 80.0), 900.0) - 80.0) / 820.0
    return int(round((1.0 - t) * (len(SCALE) - 1)))


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _ccw(a, b, c):
    return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])


def crosses(p1, p2, a, b):
    """True if movement p1->p2 crosses segment a-b."""
    return _ccw(p1, a, b) != _ccw(p2, a, b) and _ccw(p1, p2, a) != _ccw(p1, p2, b)


def intersection_point(p1, p2, a, b):
    """Exact (x, y) intersection of segments p1-p2 and a-b (midpoint fallback)."""
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = a
    x4, y4 = b
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return ((x1 + x2) // 2, (y1 + y2) // 2)
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    return (int(x1 + t * (x2 - x1)), int(y1 + t * (y2 - y1)))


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

    if not idx_up and mid_dn and ring_dn and pinky_dn and dist(pts[4], pts[9]) > 0.55 * size:
        if pts[4][1] < pts[3][1] < pts[2][1] and pts[2][1] - pts[4][1] > 0.32 * size:
            return "MUTE"
        if pts[4][1] > pts[3][1] > pts[2][1] and pts[4][1] - pts[2][1] > 0.32 * size:
            return "HUD"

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
# 3) VISUAL FX: PARTICLES, SHOCKWAVES & ARC REACTOR RETICLES
# =====================================================================
def spawn_sparks(particles, x, y, color, count=20, speed=1.0):
    """Emit glowing Iron Man sparks radiating out from (x, y)."""
    rng = np.random.default_rng()
    angles = rng.uniform(0, 2 * math.pi, count)
    speeds = rng.uniform(110, 310, count) * speed
    for ang, spd in zip(angles, speeds):
        particles.append({
            "x": float(x),
            "y": float(y),
            "vx": math.cos(ang) * spd,
            "vy": math.sin(ang) * spd - 45.0,
            "life": float(rng.uniform(0.32, 0.65)),
            "max_life": 0.65,
            "color": color if rng.random() > 0.22 else WHITE,
            "size": int(rng.integers(2, 5)),
        })


def spawn_ring(rings, x, y, color, max_r=68):
    """Emit an expanding shockwave ring at (x, y)."""
    rings.append({"x": int(x), "y": int(y), "r": 10.0, "max_r": float(max_r),
                  "color": color, "life": 0.42, "max_life": 0.42})


def update_and_draw_fx(glow, frame, particles, rings, dt):
    """Advance particle physics & shockwaves and render to glow + crisp frame."""
    for p in particles[:]:
        p["life"] -= dt
        if p["life"] <= 0:
            particles.remove(p)
            continue
        p["x"] += p["vx"] * dt
        p["y"] += p["vy"] * dt
        p["vy"] += 420.0 * dt                    # subtle gravity arc
        p["vx"] *= 0.96
        alpha = max(0.0, p["life"] / p["max_life"])
        col = tuple(int(c * alpha) for c in p["color"])
        pt = (int(p["x"]), int(p["y"]))
        r = max(1, int(p["size"] * alpha))
        cv2.circle(glow, pt, r + 4, col, -1)
        cv2.circle(frame, pt, r, WHITE if alpha > 0.55 else col, -1, cv2.LINE_AA)

    for rg in rings[:]:
        rg["life"] -= dt
        if rg["life"] <= 0:
            rings.remove(rg)
            continue
        progress = 1.0 - (rg["life"] / rg["max_life"])
        rad = int(10 + (rg["max_r"] - 10) * progress)
        alpha = 1.0 - progress
        col = tuple(int(c * alpha) for c in rg["color"])
        cv2.circle(glow, (rg["x"], rg["y"]), rad, col, 3)
        cv2.circle(frame, (rg["x"], rg["y"]), rad, col, 1, cv2.LINE_AA)


def draw_arc_reticle(glow, frame, cx, cy, size, color, now):
    """Draw a subtle rotating Iron Man arc-reactor reticle on each hand palm."""
    r = max(14, int(size * 0.22))
    cv2.circle(glow, (cx, cy), r, color, 2)
    cv2.circle(frame, (cx, cy), r // 2, WHITE, 1, cv2.LINE_AA)
    angle_base = (now * 90.0) % 360.0
    for k in range(3):
        start = int(angle_base + k * 120)
        cv2.ellipse(frame, (cx, cy), (r + 5, r + 5), 0, start, start + 52, color, 1, cv2.LINE_AA)


# =====================================================================
# 4) AIR DRUM PADS (Floating upper Arc Pads, zero extra files)
# =====================================================================
def get_drum_pads(W, H):
    """Return 4 upper-zone circular drum pad definitions scaled to frame size."""
    y = max(130, int(H * 0.21))
    r = max(34, min(48, W // 26))
    xs = [int(W * 0.14), int(W * 0.30), int(W * 0.70), int(W * 0.86)]
    return [
        {"key": "KICK",  "label": "KICK",  "cx": xs[0], "cy": y, "r": r, "color": RED},
        {"key": "SNARE", "label": "SNARE", "cx": xs[1], "cy": y, "r": r, "color": GOLD},
        {"key": "HIHAT", "label": "HAT",   "cx": xs[2], "cy": y, "r": r, "color": CYAN},
        {"key": "TOM",   "label": "TOM",   "cx": xs[3], "cy": y, "r": r, "color": EMERALD},
    ]


def draw_drum_pads(glow, frame, pads, drum_last, now):
    for pad in pads:
        cx, cy, r, col = pad["cx"], pad["cy"], pad["r"], pad["color"]
        age = now - drum_last.get(pad["key"], 0.0)
        hit = age < 0.25
        pulse_r = r + (int(10 * (1.0 - age / 0.25)) if hit else 0)
        # Subtle translucent dark fill
        roi_y1, roi_y2 = max(0, cy - pulse_r), min(frame.shape[0], cy + pulse_r)
        roi_x1, roi_x2 = max(0, cx - pulse_r), min(frame.shape[1], cx + pulse_r)
        if roi_x2 > roi_x1 and roi_y2 > roi_y1:
            cv2.circle(glow, (cx, cy), pulse_r, col, 6 if hit else 2)
            cv2.circle(frame, (cx, cy), pulse_r, WHITE if hit else col, 2 if hit else 1, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), max(8, pulse_r - 12), col, 1, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(pad["label"], cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        cv2.putText(frame, pad["label"], (cx - tw // 2, cy + th // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, WHITE if hit else col, 2 if hit else 1, cv2.LINE_AA)


# =====================================================================
# 5) GLASS HUD PANELS, ICONS & SIGN DOCK
# =====================================================================
SIGN_ORDER = ("CLEAR", "UNDO", "DARK", "SCALE", "MUTE", "HUD", "QUIT")
SIGNS = {
    "CLEAR": {"title": "CLEAR", "pose": "Fist",      "label": "FIST: CLEAR",     "hold": 0.9,  "color": RED,     "fingers": (0, 0, 0, 0), "thumb": "tucked"},
    "UNDO":  {"title": "UNDO",  "pose": "Rock-On",   "label": "ROCK-ON: UNDO",   "hold": 0.6,  "color": CYAN,    "fingers": (1, 0, 0, 1), "thumb": "tucked"},
    "DARK":  {"title": "DARK",  "pose": "Palm",      "label": "PALM: DARK MODE", "hold": 0.7,  "color": GOLD,    "fingers": (1, 1, 1, 1), "thumb": "out"},
    "SCALE": {"title": "SCALE", "pose": "3 Fingers", "label": "3-FINGERS: SCALE","hold": 0.7,  "color": EMERALD, "fingers": (1, 1, 1, 0), "thumb": "tucked"},
    "MUTE":  {"title": "MUTE",  "pose": "Thumb Up",  "label": "THUMB UP: MUTE",  "hold": 0.45, "color": GOLD,    "fingers": (0, 0, 0, 0), "thumb": "up"},
    "HUD":   {"title": "HUD",   "pose": "Thumb Dn",  "label": "THUMB DN: HUD",   "hold": 0.6,  "color": CYAN,    "fingers": (0, 0, 0, 0), "thumb": "down"},
    "QUIT":  {"title": "QUIT",  "pose": "Shaka",     "label": "SHAKA: QUIT",     "hold": 1.2,  "color": RED,     "fingers": (0, 0, 0, 1), "thumb": "out"},
}


def draw_glass_panel(img, x1, y1, x2, y2, border_col, border_w=1, alpha=0.62):
    H, W = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    dark = np.full_like(roi, GLASS_BG)
    img[y1:y2, x1:x2] = cv2.addWeighted(roi, 1.0 - alpha, dark, alpha, 0)
    cv2.rectangle(img, (x1, y1), (x2, y2), border_col, border_w, cv2.LINE_AA)
    tick = min(9, (x2 - x1) // 4, (y2 - y1) // 4)
    for cx, cy, sx, sy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (cx, cy), (cx + sx * tick, cy), GOLD, 2, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + sy * tick), GOLD, 2, cv2.LINE_AA)


def draw_hand_icon(img, cx, cy, cfg, active):
    fg = cfg["color"] if active else WHITE
    thumb = cfg["thumb"]
    if thumb in ("up", "down"):
        palm = np.array([[cx - 4, cy - 3], [cx + 10, cy - 3], [cx + 10, cy + 9], [cx - 4, cy + 9]], np.int32)
        cv2.fillPoly(img, [palm], (45, 58, 72))
        cv2.polylines(img, [palm], True, fg, 1, cv2.LINE_AA)
        for ky in (-1, 3, 7):
            cv2.line(img, (cx + 1, cy + ky), (cx + 9, cy + ky), DIM, 2, cv2.LINE_AA)
        ty = cy - 16 if thumb == "up" else cy + 16
        base_y = cy - 2 if thumb == "up" else cy + 8
        cv2.line(img, (cx - 2, base_y), (cx - 6, ty), fg, 3, cv2.LINE_AA)
        cv2.circle(img, (cx - 6, ty), 2, fg, -1, cv2.LINE_AA)
        return

    y_off = 5 if not any(cfg["fingers"]) and thumb == "tucked" else 0
    palm = np.array([
        [cx - 9, cy + 2 - y_off], [cx + 9, cy + 2 - y_off],
        [cx + 7, cy + 14 - y_off], [cx - 7, cy + 14 - y_off],
    ], np.int32)
    cv2.fillPoly(img, [palm], (45, 58, 72))
    cv2.polylines(img, [palm], True, fg, 1, cv2.LINE_AA)
    for (bx, tx), up in zip(((-7, -9), (-2, -2), (3, 4), (8, 10)), cfg["fingers"]):
        if up:
            cv2.line(img, (cx + bx, cy + 2 - y_off), (cx + tx, cy - 15 - y_off), fg, 2, cv2.LINE_AA)
            cv2.circle(img, (cx + tx, cy - 15 - y_off), 2, fg, -1, cv2.LINE_AA)
        else:
            cv2.circle(img, (cx + bx, cy + 4 - y_off), 2, fg if y_off else DIM, -1, cv2.LINE_AA)
    if thumb == "out":
        cv2.line(img, (cx - 7, cy + 9), (cx - 16, cy - 1), fg, 2, cv2.LINE_AA)
        cv2.circle(img, (cx - 16, cy - 1), 2, fg, -1, cv2.LINE_AA)
    else:
        cv2.line(img, (cx - 7, cy + 8 - y_off), (cx + 3, cy + 8 - y_off), fg if y_off else DIM, 2, cv2.LINE_AA)


def hud_card_rects(W, H):
    n = len(SIGN_ORDER)
    margin = max(16, W // 50)
    gap = max(8, W // 115)
    card_h = 68 if W >= 900 else 54
    card_w = (W - 2 * margin - (n - 1) * gap) // n
    y1 = H - card_h - 14
    y2 = H - 14
    return [(key, margin + i * (card_w + gap), y1, margin + i * (card_w + gap) + card_w, y2)
            for i, key in enumerate(SIGN_ORDER)]


def draw_hud_cards(frame, active_progress, muted):
    H, W = frame.shape[:2]
    for key, x1, y1, x2, y2 in hud_card_rects(W, H):
        cfg = SIGNS[key]
        prog = active_progress.get(key)
        active = prog is not None
        is_mute_on = key == "MUTE" and muted
        border_col = RED if is_mute_on else (cfg["color"] if active else (75, 96, 112))
        draw_glass_panel(frame, x1, y1, x2, y2, border_col, 2 if (active or is_mute_on) else 1,
                         alpha=0.72 if (active or is_mute_on) else 0.58)

        badge_pad = 9
        badge_sz = (y2 - y1) - 2 * badge_pad
        bx1, by1 = x1 + badge_pad, y1 + badge_pad
        bx2, by2 = bx1 + badge_sz, by1 + badge_sz
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (38, 52, 64), -1)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), border_col, 1, cv2.LINE_AA)
        draw_hand_icon(frame, (bx1 + bx2) // 2, (by1 + by2) // 2, cfg, active or is_mute_on)

        tx = bx2 + 10
        fs = 0.48 if W >= 900 else 0.35
        title = "MUTED" if is_mute_on else cfg["title"]
        cv2.putText(frame, title, (tx, y1 + 27), cv2.FONT_HERSHEY_SIMPLEX, fs,
                    RED if is_mute_on else (cfg["color"] if active else WHITE), 2 if (active or is_mute_on) else 1, cv2.LINE_AA)
        cv2.putText(frame, cfg["pose"], (tx, y1 + 48), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.78, GOLD if active else CYAN, 1, cv2.LINE_AA)
        if active:
            fill_w = max(2, int((x2 - x1 - 6) * prog))
            cv2.rectangle(frame, (x1 + 3, y2 - 5), (x1 + 3 + fill_w, y2 - 2), cfg["color"], -1)


def draw_string(glow, frame, s, now):
    a, b = np.array(s["a"], float), np.array(s["b"], float)
    age = now - s["last"]
    col = INST_COLORS.get(s.get("last_inst", "GUITAR"), CYAN)
    if age < 0.85:
        amp = 15.0 * (1.0 - age / 0.85) * s.get("last_vel", 1.0)
        d = b - a
        normal = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-6)
        t = np.linspace(0.0, 1.0, 42)[:, None]
        wave = np.sin(t * math.pi) * np.sin(t * math.pi * 6.0 + now * 64.0) * amp
        pts = (a + d * t + normal * wave).astype(np.int32)
        cv2.polylines(glow, [pts], False, GOLD if age < 0.25 else col, 10)
        cv2.polylines(frame, [pts], False, WHITE, 2, cv2.LINE_AA)
    else:
        cv2.line(glow, s["a"], s["b"], CYAN, 5)
        cv2.line(frame, s["a"], s["b"], WHITE, 2, cv2.LINE_AA)
    for p in (s["a"], s["b"]):
        cv2.circle(glow, p, 9, GOLD if age < 0.3 else CYAN, -1)
        cv2.circle(frame, p, 3, WHITE, -1, cv2.LINE_AA)
    m = SCALE[s["note"]]
    cv2.putText(frame, f"{NOTE_NAMES[m % 12]}{m // 12 - 1}", (s["b"][0] + 10, s["b"][1] + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.54, GOLD if age < 0.3 else CYAN, 2, cv2.LINE_AA)


# =====================================================================
# 6) MAIN STUDIO LOOP
# =====================================================================
def main():
    global DARK_MODE, scale_idx, SCALE_NAME, SCALE, inst_mode_idx

    NOTE_BANKS, DRUM_SOUNDS = init_audio()

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.65,
        min_tracking_confidence=0.55,
    )
    CONNECTIONS = mp_hands.HAND_CONNECTIONS

    print("Opening camera... if your OS asks, click ALLOW.")
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    cap = None
    for _ in range(30):
        cap = cv2.VideoCapture(0, backend)
        if cap.isOpened() and cap.read()[0]:
            break
        cap.release()
        time.sleep(2)
    else:
        print("\nCamera not available. Allow camera access and try again.")
        raise SystemExit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    print("Ready! PINCH=draw string | SWIPE=play | TAP PADS=drums | R=record/loop | I=inst | Q=quit")

    strings = []
    particles = []
    rings = []
    drawing = {}
    last_pinch = {}
    prev_tip = {}
    sign_state = {}
    drum_last = {}
    status_msg = "AIR GUITAR STUDIO READY"
    status_until = time.time() + 2.0

    show_hud = True
    drums_on = True
    muted = False
    should_quit = False

    # Record & Loop state: "IDLE" | "REC" | "LOOP" | "STOP"
    loop_state = "IDLE"
    loop_events = []       # list of {"t": rel_s, "type": "note"|"drum", ...}
    loop_start = 0.0
    loop_dur = 0.0
    loop_cursor = 0

    fps_smooth = 30.0
    last_frame_t = time.time()

    def toast(msg, dur=1.4):
        nonlocal status_msg, status_until
        status_msg = msg
        status_until = time.time() + dur

    def trigger_string(s, hit_pt, inst, vel, now, record=True):
        s["last"] = now
        s["last_inst"] = inst
        s["last_vel"] = vel
        col = INST_COLORS.get(inst, CYAN)
        if not muted:
            snd = NOTE_BANKS[inst][SCALE[s["note"]]]
            ch = snd.play()
            if ch is not None:
                ch.set_volume(min(1.0, max(0.35, vel)))
        spawn_sparks(particles, hit_pt[0], hit_pt[1], col, count=int(14 + 10 * vel), speed=0.8 + 0.5 * vel)
        spawn_ring(rings, hit_pt[0], hit_pt[1], col, max_r=int(48 + 30 * vel))
        if record and loop_state == "REC":
            loop_events.append({
                "t": now - loop_start,
                "type": "note",
                "midi": SCALE[s["note"]],
                "inst": inst,
                "vel": vel,
                "pt": hit_pt,
                "str_idx": strings.index(s) if s in strings else -1,
            })

    def trigger_drum(pad, now, vel=1.0, record=True):
        drum_last[pad["key"]] = now
        if not muted:
            ch = DRUM_SOUNDS[pad["key"]].play()
            if ch is not None:
                ch.set_volume(min(1.0, max(0.45, vel)))
        spawn_sparks(particles, pad["cx"], pad["cy"], pad["color"], count=18, speed=1.05)
        spawn_ring(rings, pad["cx"], pad["cy"], pad["color"], max_r=pad["r"] + 42)
        if record and loop_state == "REC":
            loop_events.append({
                "t": now - loop_start,
                "type": "drum",
                "key": pad["key"],
                "vel": vel,
            })

    def cycle_loop(now):
        nonlocal loop_state, loop_start, loop_dur, loop_cursor, loop_events
        if loop_state in ("IDLE", "STOP") and not loop_events:
            loop_events = []
            loop_start = now
            loop_state = "REC"
            toast("REC ●  PLAY YOUR PHRASE")
        elif loop_state == "REC":
            loop_dur = max(0.6, now - loop_start)
            if loop_events:
                loop_state = "LOOP"
                loop_start = now
                loop_cursor = 0
                toast(f"LOOPING {loop_dur:.1f}s ({len(loop_events)} hits)")
            else:
                loop_state = "IDLE"
                toast("LOOP EMPTY - NOTHING RECORDED")
        elif loop_state == "LOOP":
            loop_state = "STOP"
            toast("LOOP PAUSED  (R=RESUME, X=CLEAR)")
        elif loop_state == "STOP":
            loop_state = "LOOP"
            loop_start = now
            loop_cursor = 0
            toast(f"LOOPING {loop_dur:.1f}s")

    def toggle_mute():
        nonlocal muted
        muted = not muted
        if muted:
            pygame.mixer.stop()
            toast("AUDIO MUTED")
        else:
            toast("AUDIO ON")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.time()
        dt = max(1e-3, min(0.1, now - last_frame_t))
        last_frame_t = now
        fps_smooth = 0.88 * fps_smooth + 0.12 * (1.0 / dt)

        frame = cv2.flip(frame, 1)
        H, W = frame.shape[:2]
        pads = get_drum_pads(W, H) if drums_on else []

        # Official MediaPipe optimization: mark read-only during inference
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = hands.process(rgb)

        if DARK_MODE:
            frame = (frame * 0.40).astype(np.uint8)
        glow = np.zeros_like(frame)

        # --- Loop playback engine ---
        loop_prog = 0.0
        if loop_state == "LOOP" and loop_dur > 0 and loop_events:
            elapsed = now - loop_start
            if elapsed >= loop_dur:
                loop_start += loop_dur * int(elapsed // loop_dur)
                elapsed = now - loop_start
                loop_cursor = 0
            loop_prog = min(1.0, elapsed / loop_dur)
            while loop_cursor < len(loop_events) and loop_events[loop_cursor]["t"] <= elapsed:
                ev = loop_events[loop_cursor]
                loop_cursor += 1
                if ev["type"] == "note":
                    if 0 <= ev["str_idx"] < len(strings):
                        trigger_string(strings[ev["str_idx"]], ev["pt"], ev["inst"], ev["vel"], now, record=False)
                    else:
                        if not muted:
                            NOTE_BANKS[ev["inst"]][ev["midi"]].play()
                        spawn_sparks(particles, ev["pt"][0], ev["pt"][1], INST_COLORS.get(ev["inst"], CYAN), 12)
                elif ev["type"] == "drum":
                    match = next((p for p in get_drum_pads(W, H) if p["key"] == ev["key"]), None)
                    if match:
                        trigger_drum(match, now, ev["vel"], record=False)
                    elif not muted:
                        DRUM_SOUNDS[ev["key"]].play()

        seen = set()
        active_progress = {}

        if res.multi_hand_landmarks:
            for hi, lm in enumerate(res.multi_hand_landmarks):
                label = res.multi_handedness[hi].classification[0].label
                if label in seen:
                    label += "2"
                seen.add(label)
                pts = [(int(p.x * W), int(p.y * H)) for p in lm.landmark]
                hand_inst = instrument_for_hand(label)
                hand_col = INST_COLORS[hand_inst]

                # Iron Man glowing hand skeleton
                for a, b in CONNECTIONS:
                    cv2.line(glow, pts[a], pts[b], hand_col, 7)
                    cv2.line(frame, pts[a], pts[b], WHITE, 2, cv2.LINE_AA)
                for p in pts:
                    cv2.circle(glow, p, 9, hand_col, -1)
                    cv2.circle(frame, p, 3, WHITE, -1, cv2.LINE_AA)

                size = dist(pts[0], pts[9]) + 1e-6
                draw_arc_reticle(glow, frame, pts[9][0], pts[9][1], size, hand_col, now)

                pinch_d = dist(pts[4], pts[8])
                pinch_pt = ((pts[4][0] + pts[8][0]) // 2, (pts[4][1] + pts[8][1]) // 2)
                tip_idx = pts[8]

                # Allow touching a bottom HUD card with index tip
                hover_sign = None
                if show_hud and drawing.get(label) is None:
                    for key, x1, y1, x2, y2 in hud_card_rects(W, H):
                        if x1 <= tip_idx[0] <= x2 and y1 <= tip_idx[1] <= y2:
                            hover_sign = key
                            break

                sign = hover_sign or (detect_sign(pts, size) if drawing.get(label) is None else None)
                index_extended = dist(pts[0], pts[8]) > dist(pts[0], pts[5]) * 1.15

                # Pinch = draw a string
                if drawing.get(label) is None:
                    if hover_sign is None and index_extended and pinch_d < 0.30 * size:
                        drawing[label] = pinch_pt
                        last_pinch[label] = pinch_pt
                        sign = None
                else:
                    if pinch_d > 0.45 * size:
                        start, end = drawing[label], last_pinch[label]
                        drawing[label] = None
                        length = dist(start, end)
                        if length >= 60:
                            strings.append({
                                "a": start, "b": end, "length": length,
                                "note": note_for_length(length), "last": 0.0,
                                "last_inst": hand_inst, "last_vel": 1.0,
                            })
                            spawn_sparks(particles, end[0], end[1], GOLD, 10, 0.6)
                    else:
                        last_pinch[label] = pinch_pt

                if drawing.get(label) is not None:
                    sign_state.pop(label, None)
                    cv2.line(glow, drawing[label], last_pinch[label], GOLD, 6)
                    cv2.line(frame, drawing[label], last_pinch[label], WHITE, 1, cv2.LINE_AA)
                    cv2.circle(glow, last_pinch[label], 16, GOLD, -1)
                    for f in (8, 12):
                        prev_tip.pop((label, f), None)
                    continue

                # Hand sign / HUD card hold-to-trigger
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
                        radius = max(28, int(size * 0.44))
                        cv2.ellipse(glow, center, (radius, radius), -90, 0, int(360 * progress), cfg["color"], 8)
                        cv2.ellipse(frame, center, (radius, radius), -90, 0, int(360 * progress), WHITE, 2, cv2.LINE_AA)
                        cv2.putText(frame, f"{cfg['label']} ({int(progress * 100)}%)",
                                    (center[0] - 90, max(30, center[1] - radius - 14)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.56, cfg["color"], 2, cv2.LINE_AA)

                        if progress >= 1.0:
                            st["latched"] = True
                            if sign == "CLEAR":
                                strings.clear()
                                toast("CLEARED ALL STRINGS")
                            elif sign == "UNDO":
                                if strings:
                                    strings.pop()
                                    toast("UNDID LAST STRING")
                                else:
                                    toast("NO STRINGS TO UNDO")
                            elif sign == "DARK":
                                DARK_MODE = not DARK_MODE
                                toast(f"DARK MODE {'ON' if DARK_MODE else 'OFF'}")
                            elif sign == "SCALE":
                                scale_idx = (scale_idx + 1) % len(SCALES)
                                SCALE_NAME, SCALE = SCALES[scale_idx]
                                for s in strings:
                                    s["note"] = note_for_length(s["length"])
                                toast(f"SCALE: {SCALE_NAME}")
                            elif sign == "MUTE":
                                toggle_mute()
                            elif sign == "HUD":
                                show_hud = not show_hud
                                toast(f"HUD {'ON' if show_hud else 'OFF'}")
                            elif sign == "QUIT":
                                toast("QUITTING...")
                                should_quit = True
                    else:
                        cv2.putText(frame, f"{cfg['label']} - RELEASE",
                                    (pts[9][0] - 90, max(30, pts[9][1] - 42)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, WHITE, 2, cv2.LINE_AA)

                    for f in (8, 12):
                        prev_tip.pop((label, f), None)
                    continue

                sign_state.pop(label, None)

                # Play strings + Air Drums with index (8) and middle (12) fingertips
                for f in (8, 12):
                    cur = pts[f]
                    p = prev_tip.get((label, f))
                    if p is not None:
                        move_d = dist(p, cur)
                        vel = min(1.0, max(0.35, move_d / 38.0))
                        # String strums
                        for s in strings:
                            if now - s["last"] > 0.14 and crosses(p, cur, s["a"], s["b"]):
                                hit = intersection_point(p, cur, s["a"], s["b"])
                                trigger_string(s, hit, hand_inst, vel, now)
                        # Air drum downward strike detection
                        if pads and cur[1] - p[1] > 10:
                            for pad in pads:
                                if (now - drum_last.get(pad["key"], 0.0) > 0.13
                                        and dist(cur, (pad["cx"], pad["cy"])) <= pad["r"]):
                                    trigger_drum(pad, now, vel=min(1.0, max(0.5, (cur[1] - p[1]) / 32.0)))
                    prev_tip[(label, f)] = cur
                    cv2.circle(glow, cur, 14, GOLD, -1)

        # Clean up hands that left frame
        for key in list(prev_tip):
            if key[0] not in seen:
                prev_tip.pop(key)
        for label in list(drawing):
            if label not in seen:
                drawing[label] = None
        for label in list(sign_state):
            if label not in seen:
                sign_state.pop(label)

        # Draw drums, strings & particle FX
        if drums_on:
            draw_drum_pads(glow, frame, pads, drum_last, now)
        for s in strings:
            draw_string(glow, frame, s, now)
        update_and_draw_fx(glow, frame, particles, rings, dt)

        # Half-resolution bloom glow (much faster FPS + smoother cinematic aura!)
        small_glow = cv2.resize(glow, (max(1, W // 2), max(1, H // 2)), interpolation=cv2.INTER_LINEAR)
        small_glow = cv2.GaussianBlur(small_glow, (0, 0), 7)
        glow_blur = cv2.resize(small_glow, (W, H), interpolation=cv2.INTER_LINEAR)
        frame = cv2.add(frame, glow_blur)
        if DARK_MODE:
            frame = cv2.add(frame, glow_blur)

        # On-screen Glass HUD
        if show_hud:
            # Top-left status card
            draw_glass_panel(frame, 18, 14, 410, 96, GOLD if loop_state == "REC" else CYAN)
            cv2.putText(frame, f"STRINGS: {len(strings)}   FPS: {int(fps_smooth)}", (34, 44),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.72, WHITE, 2, cv2.LINE_AA)
            cv2.putText(frame, f"SCALE: {SCALE_NAME}", (34, 67),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, EMERALD, 1, cv2.LINE_AA)
            mode = INSTRUMENT_MODES[inst_mode_idx]
            inst_txt = "L:GUITAR  R:SYNTH" if mode == "DUAL" else f"MODE: {mode}"
            mute_txt = "  |  MUTED" if muted else ""
            cv2.putText(frame, f"{inst_txt}{mute_txt}", (34, 86),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, RED if muted else GOLD, 1, cv2.LINE_AA)

            # Top-right compact key hints & Loop indicator
            hint = "R:Loop  X:ClrLoop  D:Drums  I:Inst  S:Scale  M:Mute"
            (hw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            hx1 = max(428, W - hw - 44)
            draw_glass_panel(frame, hx1, 14, W - 18, 52, (85, 110, 128))
            cv2.putText(frame, hint, (hx1 + 14, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42, WHITE, 1, cv2.LINE_AA)

            # Loop status pill (top-right below hints)
            if loop_state != "IDLE":
                l_col = RED if loop_state == "REC" else (EMERALD if loop_state == "LOOP" else GOLD)
                l_txt = (f"REC ● {now - loop_start:.1f}s ({len(loop_events)})"
                         if loop_state == "REC"
                         else f"{loop_state} {loop_dur:.1f}s ({len(loop_events)} hits)")
                lx1 = W - 260
                draw_glass_panel(frame, lx1, 60, W - 18, 96, l_col, 2)
                cv2.putText(frame, l_txt, (lx1 + 14, 83), cv2.FONT_HERSHEY_SIMPLEX, 0.48, l_col, 2, cv2.LINE_AA)
                if loop_state == "LOOP":
                    bar_w = int((W - 18 - lx1 - 12) * loop_prog)
                    cv2.rectangle(frame, (lx1 + 6, 90), (lx1 + 6 + bar_w, 93), EMERALD, -1)

            draw_hud_cards(frame, active_progress, muted)

        if now < status_until and status_msg:
            (tw, _), _ = cv2.getTextSize(status_msg, cv2.FONT_HERSHEY_SIMPLEX, 0.68, 2)
            tx1 = max(20, W // 2 - tw // 2 - 22)
            tx2 = min(W - 20, W // 2 + tw // 2 + 22)
            draw_glass_panel(frame, tx1, 14, tx2, 56, GOLD, 2, alpha=0.76)
            cv2.putText(frame, status_msg, (tx1 + 22, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.68, GOLD, 2, cv2.LINE_AA)

        cv2.imshow("Iron Man Air Guitar Studio", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            should_quit = True
        elif key == ord("c"):
            strings.clear()
            toast("CLEARED ALL STRINGS")
        elif key == ord("u"):
            if strings:
                strings.pop()
                toast("UNDID LAST STRING")
        elif key == ord("b"):
            DARK_MODE = not DARK_MODE
            toast(f"DARK MODE {'ON' if DARK_MODE else 'OFF'}")
        elif key == ord("s"):
            scale_idx = (scale_idx + 1) % len(SCALES)
            SCALE_NAME, SCALE = SCALES[scale_idx]
            for s in strings:
                s["note"] = note_for_length(s["length"])
            toast(f"SCALE: {SCALE_NAME}")
        elif key == ord("m"):
            toggle_mute()
        elif key == ord("h"):
            show_hud = not show_hud
            toast(f"HUD {'ON' if show_hud else 'OFF'}")
        elif key == ord("d"):
            drums_on = not drums_on
            toast(f"AIR DRUMS {'ON' if drums_on else 'OFF'}")
        elif key == ord("i"):
            inst_mode_idx = (inst_mode_idx + 1) % len(INSTRUMENT_MODES)
            mode = INSTRUMENT_MODES[inst_mode_idx]
            toast(f"INSTRUMENT: {'DUAL (L:GUITAR / R:SYNTH)' if mode == 'DUAL' else mode}")
        elif key == ord("r"):
            cycle_loop(now)
        elif key == ord("x"):
            loop_events.clear()
            loop_state = "IDLE"
            loop_dur = 0.0
            toast("LOOP CLEARED")

        if should_quit or cv2.getWindowProperty("Iron Man Air Guitar Studio", cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
