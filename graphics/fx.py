"""Fast particle system, shockwaves, arc-reactor reticle, strings, and drum pads."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

from core.configuration import CYAN, EMERALD, GOLD, INST_COLORS, RED, WHITE, ColorBGR
from music.scales import midi_to_name, safe_scale_note


class ParticleSystem:
    """Shared-RNG, O(n)-compacted particle & shockwave manager with bounded caps."""

    def __init__(self, max_particles: int = 180) -> None:
        self.max_particles = max(20, int(max_particles))
        self.rng = np.random.default_rng()
        self.particles: List[dict] = []
        self.rings: List[dict] = []

    def spawn_sparks(self, x: int, y: int, color: ColorBGR, count: int = 18, speed: float = 1.0) -> None:
        angles = self.rng.uniform(0.0, 2.0 * math.pi, count)
        speeds = self.rng.uniform(110.0, 310.0, count) * speed
        for ang, spd in zip(angles, speeds):
            if len(self.particles) >= self.max_particles:
                self.particles.pop(0)
            self.particles.append({
                "x": float(x),
                "y": float(y),
                "vx": math.cos(ang) * spd,
                "vy": math.sin(ang) * spd - 45.0,
                "life": float(self.rng.uniform(0.30, 0.62)),
                "max_life": 0.62,
                "color": color if self.rng.random() > 0.22 else WHITE,
                "size": int(self.rng.integers(2, 5)),
            })

    def spawn_ring(self, x: int, y: int, color: ColorBGR, max_r: int = 68) -> None:
        self.rings.append({
            "x": int(x),
            "y": int(y),
            "max_r": float(max_r),
            "color": color,
            "life": 0.40,
            "max_life": 0.40,
        })

    def update_and_draw(self, glow: np.ndarray, frame: np.ndarray, dt: float) -> None:
        # O(n) list compaction instead of O(n^2) list.remove()
        alive_p: List[dict] = []
        for p in self.particles:
            p["life"] -= dt
            if p["life"] <= 0.0:
                continue
            p["x"] += p["vx"] * dt
            p["y"] += p["vy"] * dt
            p["vy"] += 420.0 * dt
            p["vx"] *= 0.96
            alpha = max(0.0, p["life"] / p["max_life"])
            col = tuple(int(c * alpha) for c in p["color"])
            pt = (int(p["x"]), int(p["y"]))
            r = max(1, int(p["size"] * alpha))
            cv2.circle(glow, pt, r + 3, col, -1)
            cv2.circle(frame, pt, r, WHITE if alpha > 0.55 else col, -1, cv2.LINE_AA)
            alive_p.append(p)
        self.particles = alive_p

        alive_r: List[dict] = []
        for rg in self.rings:
            rg["life"] -= dt
            if rg["life"] <= 0.0:
                continue
            prog = 1.0 - (rg["life"] / rg["max_life"])
            rad = int(10 + (rg["max_r"] - 10) * prog)
            alpha = 1.0 - prog
            col = tuple(int(c * alpha) for c in rg["color"])
            cv2.circle(glow, (rg["x"], rg["y"]), rad, col, 3)
            cv2.circle(frame, (rg["x"], rg["y"]), rad, col, 1, cv2.LINE_AA)
            alive_r.append(rg)
        self.rings = alive_r


def draw_arc_reticle(
    glow: np.ndarray, frame: np.ndarray, cx: int, cy: int, size: float, color: ColorBGR, now: float
) -> None:
    """Rotating Iron Man arc-reactor reticle on a detected palm."""
    r = max(14, int(size * 0.22))
    cv2.circle(glow, (cx, cy), r, color, 2)
    cv2.circle(frame, (cx, cy), max(4, r // 2), WHITE, 1, cv2.LINE_AA)
    base_angle = (now * 90.0) % 360.0
    for k in range(3):
        start = int(base_angle + k * 120)
        cv2.ellipse(frame, (cx, cy), (r + 5, r + 5), 0, start, start + 52, color, 1, cv2.LINE_AA)


def get_drum_pads(width: int, height: int) -> List[dict]:
    """Return 4 upper-zone circular drum pad definitions scaled to any webcam size."""
    y = max(92 if height < 560 else 128, int(height * 0.21))
    r = max(24, min(48, width // 26))
    xs = (int(width * 0.14), int(width * 0.30), int(width * 0.70), int(width * 0.86))
    return [
        {"key": "KICK", "label": "KICK", "cx": xs[0], "cy": y, "r": r, "color": RED},
        {"key": "SNARE", "label": "SNARE", "cx": xs[1], "cy": y, "r": r, "color": GOLD},
        {"key": "HIHAT", "label": "HAT", "cx": xs[2], "cy": y, "r": r, "color": CYAN},
        {"key": "TOM", "label": "TOM", "cx": xs[3], "cy": y, "r": r, "color": EMERALD},
    ]


def draw_drum_pads(
    glow: np.ndarray,
    frame: np.ndarray,
    pads: Sequence[dict],
    drum_last: Dict[str, float],
    now: float,
) -> None:
    fs = 0.44 if frame.shape[1] >= 900 else 0.34
    for pad in pads:
        cx, cy, r, col = pad["cx"], pad["cy"], pad["r"], pad["color"]
        age = now - drum_last.get(pad["key"], -10.0)
        hit = age < 0.25
        pulse_r = r + (int(10 * (1.0 - age / 0.25)) if hit else 0)
        cv2.circle(glow, (cx, cy), pulse_r, col, 6 if hit else 2)
        cv2.circle(frame, (cx, cy), pulse_r, WHITE if hit else col, 2 if hit else 1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), max(8, pulse_r - 11), col, 1, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(pad["label"], cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        cv2.putText(
            frame,
            pad["label"],
            (cx - tw // 2, cy + th // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            fs,
            WHITE if hit else col,
            2 if hit else 1,
            cv2.LINE_AA,
        )


def draw_string(
    glow: np.ndarray, frame: np.ndarray, s: dict, scale: Sequence[int], now: float
) -> None:
    a = np.array(s["a"], dtype=np.float32)
    b = np.array(s["b"], dtype=np.float32)
    age = now - s["last"]
    col = INST_COLORS.get(s.get("last_inst", "GUITAR"), CYAN)
    if age < 0.85:
        amp = 15.0 * (1.0 - age / 0.85) * s.get("last_vel", 1.0)
        d = b - a
        normal = np.array([-d[1], d[0]], dtype=np.float32) / (float(np.linalg.norm(d)) + 1e-6)
        t = np.linspace(0.0, 1.0, 36, dtype=np.float32)[:, None]
        wave = np.sin(t * math.pi) * np.sin(t * math.pi * 6.0 + now * 64.0) * amp
        pts = (a + d * t + normal * wave).astype(np.int32)
        cv2.polylines(glow, [pts], False, GOLD if age < 0.25 else col, 10)
        cv2.polylines(frame, [pts], False, WHITE, 2, cv2.LINE_AA)
    else:
        cv2.line(glow, s["a"], s["b"], CYAN, 5)
        cv2.line(frame, s["a"], s["b"], WHITE, 2, cv2.LINE_AA)
    for p in (s["a"], s["b"]):
        cv2.circle(glow, p, 9, GOLD if age < 0.30 else CYAN, -1)
        cv2.circle(frame, p, 3, WHITE, -1, cv2.LINE_AA)
    midi = safe_scale_note(scale, s["note"])
    cv2.putText(
        frame,
        midi_to_name(midi),
        (s["b"][0] + 10, s["b"][1] + 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        GOLD if age < 0.30 else CYAN,
        2,
        cv2.LINE_AA,
    )
