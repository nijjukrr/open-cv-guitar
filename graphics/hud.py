"""Glass HUD rendering, responsive layout, sign cards, and fast quarter-res bloom."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import math

import cv2
import numpy as np

from core.configuration import CYAN, DIM, EMERALD, GLASS_BG, GOLD, RED, WHITE, ColorBGR

_ICONS_DIR = Path(__file__).resolve().parent.parent / "assets" / "icons"
_ICON_CACHE: Dict[str, Optional[np.ndarray]] = {}
_SCALED_ICON_CACHE: Dict[Tuple[str, int], np.ndarray] = {}


def _get_hand_icon_bgra(key: str, size: int) -> Optional[np.ndarray]:
    """Load real hand PNG sprite once and cache resized BGRA copies."""
    name = key.lower()
    if name not in _ICON_CACHE:
        path = _ICONS_DIR / f"{name}.png"
        if path.exists():
            img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            _ICON_CACHE[name] = img if img is not None and img.ndim == 3 and img.shape[2] == 4 else None
        else:
            _ICON_CACHE[name] = None
    base = _ICON_CACHE[name]
    if base is None:
        return None
    cache_key = (name, int(size))
    scaled = _SCALED_ICON_CACHE.get(cache_key)
    if scaled is None:
        scaled = cv2.resize(base, (int(size), int(size)), interpolation=cv2.INTER_AREA if size < base.shape[0] else cv2.INTER_LINEAR)
        _SCALED_ICON_CACHE[cache_key] = scaled
    return scaled


def _blend_bgra(dst: np.ndarray, sprite: np.ndarray, cx: int, cy: int, opacity: float = 1.0) -> None:
    """Alpha-blend a BGRA sprite centered at (cx, cy) onto a BGR frame safely."""
    h, w = dst.shape[:2]
    sh, sw = sprite.shape[:2]
    x1 = cx - sw // 2
    y1 = cy - sh // 2
    x2 = x1 + sw
    y2 = y1 + sh
    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(w, x2), min(h, y2)
    if cx2 <= cx1 or cy2 <= cy1:
        return
    sx1, sy1 = cx1 - x1, cy1 - y1
    sx2, sy2 = sx1 + (cx2 - cx1), sy1 + (cy2 - cy1)
    roi = dst[cy1:cy2, cx1:cx2]
    sub = sprite[sy1:sy2, sx1:sx2]
    alpha = (sub[:, :, 3:4].astype(np.float32) / 255.0) * float(opacity)
    roi[:] = (roi.astype(np.float32) * (1.0 - alpha) + sub[:, :, :3].astype(np.float32) * alpha).astype(np.uint8)

SIGN_ORDER: Tuple[str, ...] = ("CLEAR", "UNDO", "DARK", "SCALE", "MUTE", "HUD", "QUIT")
SIGNS: Dict[str, dict] = {
    "CLEAR": {"title": "CLEAR", "pose": "Fist", "label": "FIST: CLEAR", "hold": 0.9, "color": RED, "fingers": (0, 0, 0, 0), "thumb": "tucked"},
    "UNDO": {"title": "UNDO", "pose": "Rock-On", "label": "ROCK-ON: UNDO", "hold": 0.6, "color": CYAN, "fingers": (1, 0, 0, 1), "thumb": "tucked"},
    "DARK": {"title": "DARK", "pose": "Palm", "label": "PALM: DARK MODE", "hold": 0.7, "color": GOLD, "fingers": (1, 1, 1, 1), "thumb": "out"},
    "SCALE": {"title": "SCALE", "pose": "3 Fingers", "label": "3-FINGERS: SCALE", "hold": 0.7, "color": EMERALD, "fingers": (1, 1, 1, 0), "thumb": "tucked"},
    "MUTE": {"title": "MUTE", "pose": "Thumb Up", "label": "THUMB UP: MUTE", "hold": 0.45, "color": GOLD, "fingers": (0, 0, 0, 0), "thumb": "up"},
    "HUD": {"title": "HUD", "pose": "Thumb Dn", "label": "THUMB DN: HUD", "hold": 0.6, "color": CYAN, "fingers": (0, 0, 0, 0), "thumb": "down"},
    "QUIT": {"title": "QUIT", "pose": "Shaka", "label": "SHAKA: QUIT", "hold": 1.2, "color": RED, "fingers": (0, 0, 0, 1), "thumb": "out"},
}


def apply_bloom(
    frame: np.ndarray,
    glow: np.ndarray,
    dark_mode: bool = False,
    scale: float = 0.25,
    sigma: float = 4.2,
) -> np.ndarray:
    """Fast quarter-res Gaussian bloom (~4x faster than half-res, ~20x faster than full-res)."""
    h, w = frame.shape[:2]
    bw = max(1, int(w * scale))
    bh = max(1, int(h * scale))
    small = cv2.resize(glow, (bw, bh), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma)
    aura = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    out = cv2.add(frame, aura)
    if dark_mode:
        out = cv2.add(out, aura)
    return out


def draw_glass_panel(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    border_col: ColorBGR,
    border_w: int = 1,
    alpha: float = 0.62,
) -> None:
    """Draw a dark translucent glass panel with gold corner ticks (zero full-frame alloc)."""
    h, w = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    # Fast in-place weighted darkening using scalar subtraction/scaling instead of np.full_like
    roi[:] = (roi * (1.0 - alpha) + np.array(GLASS_BG, dtype=np.float32) * alpha).astype(np.uint8)
    cv2.rectangle(img, (x1, y1), (x2, y2), border_col, border_w, cv2.LINE_AA)
    tick = min(9, (x2 - x1) // 4, (y2 - y1) // 4)
    for cx, cy, sx, sy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (cx, cy), (cx + sx * tick, cy), GOLD, 2, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + sy * tick), GOLD, 2, cv2.LINE_AA)


def draw_hand_icon(img: np.ndarray, cx: int, cy: int, cfg: dict, active: bool) -> None:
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
        [cx - 9, cy + 2 - y_off],
        [cx + 9, cy + 2 - y_off],
        [cx + 7, cy + 14 - y_off],
        [cx - 7, cy + 14 - y_off],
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


def hud_card_rects(width: int, height: int) -> List[Tuple[str, int, int, int, int]]:
    n = len(SIGN_ORDER)
    margin = max(10, width // 52)
    gap = max(5, width // 120)
    card_h = 68 if width >= 900 else 50
    card_w = (width - 2 * margin - (n - 1) * gap) // n
    y1 = height - card_h - 12
    y2 = height - 12
    return [
        (key, margin + i * (card_w + gap), y1, margin + i * (card_w + gap) + card_w, y2)
        for i, key in enumerate(SIGN_ORDER)
    ]


def _draw_rounded_rect_mask(h: int, w: int, radius: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    r = max(1, min(radius, h // 2, w // 2))
    cv2.rectangle(mask, (r, 0), (w - r, h), 255, -1)
    cv2.rectangle(mask, (0, r), (w, h - r), 255, -1)
    for cx, cy in ((r, r), (w - r, r), (r, h - r), (w - r, h - r)):
        cv2.circle(mask, (cx, cy), r, 255, -1, cv2.LINE_AA)
    return mask


def draw_rounded_glass_card(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    border_col: ColorBGR,
    border_w: int = 1,
    alpha: float = 0.62,
    radius: int = 14,
    pulse_glow: float = 0.0,
) -> None:
    """Sleek rounded frosted-glass card with subtle sheen and optional active aura."""
    h, w = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    rw, rh = x2 - x1, y2 - y1
    if rw <= 4 or rh <= 4:
        return
    r = max(2, min(radius, rh // 2, rw // 2))
    roi = img[y1:y2, x1:x2]
    mask = _draw_rounded_rect_mask(rh, rw, r)
    m_f = (mask[:, :, None].astype(np.float32) / 255.0) * alpha

    # Base obsidian glass + optional colored inner tint when active/pulsing
    bg = np.array(GLASS_BG, dtype=np.float32)
    if pulse_glow > 0.0:
        bg = bg * (1.0 - 0.24 * pulse_glow) + np.array(border_col, dtype=np.float32) * (0.24 * pulse_glow)
    blended = roi.astype(np.float32) * (1.0 - m_f) + bg * m_f
    roi[:] = blended.astype(np.uint8)

    # Subtle top specular glass rim
    cv2.line(roi, (r, 1), (rw - r, 1), (220, 232, 248), 1, cv2.LINE_AA)
    # Crisp rounded border
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(roi, contours, -1, border_col, border_w, cv2.LINE_AA)


def draw_hud(
    frame: np.ndarray,
    *,
    num_strings: int,
    fps: float,
    scale_name: str,
    inst_mode: str,
    muted: bool,
    loop_label: Optional[str],
    loop_state: str,
    loop_prog: float,
    active_progress: Dict[str, float],
    status_msg: str,
    show_status: bool,
    now: float = 0.0,
) -> None:
    """Responsive Glass HUD supporting both 1280x720 and 640x480 without overlap."""
    h, w = frame.shape[:2]
    wide = w >= 900

    # Top-left status card
    tl_w = min(400, int(w * 0.44)) if wide else min(280, int(w * 0.56))
    tl_h = 92 if wide else 72
    draw_glass_panel(frame, 14, 12, 14 + tl_w, 12 + tl_h, GOLD if loop_state == "REC" else CYAN)
    cv2.putText(
        frame,
        f"STRINGS: {num_strings}   FPS: {int(fps)}",
        (26, 40 if wide else 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68 if wide else 0.48,
        WHITE,
        2 if wide else 1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"SCALE: {scale_name}",
        (26, 62 if wide else 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46 if wide else 0.36,
        EMERALD,
        1,
        cv2.LINE_AA,
    )
    inst_txt = "L:GUITAR R:SYNTH" if inst_mode == "DUAL" else f"MODE: {inst_mode}"
    mute_txt = " | MUTED" if muted else ""
    cv2.putText(
        frame,
        f"{inst_txt}{mute_txt}",
        (26, 82 if wide else 69),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43 if wide else 0.34,
        RED if muted else GOLD,
        1,
        cv2.LINE_AA,
    )

    # Top-right key hints (only draw when there is room without overlapping top-left card)
    if wide:
        hint = "R:Loop  X:ClrLoop  D:Drums  I:Inst  S:Scale  M:Mute"
        (hw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        hx1 = max(tl_w + 30, w - hw - 42)
        if w - 14 - hx1 > 200:
            draw_glass_panel(frame, hx1, 12, w - 14, 50, (85, 110, 128))
            cv2.putText(frame, hint, (hx1 + 14, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.42, WHITE, 1, cv2.LINE_AA)

    # Loop status pill
    if loop_label:
        l_col = RED if loop_state == "REC" else (EMERALD if loop_state == "LOOP" else GOLD)
        lp_w = min(246, w - tl_w - 36)
        if lp_w >= 140:
            lx1 = w - 14 - lp_w
            ly1 = 58 if wide else 12
            ly2 = ly1 + 36
            draw_glass_panel(frame, lx1, ly1, w - 14, ly2, l_col, 2)
            cv2.putText(
                frame,
                loop_label,
                (lx1 + 10, ly1 + 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44 if wide else 0.36,
                l_col,
                1,
                cv2.LINE_AA,
            )
            if loop_state == "LOOP":
                bar_w = max(0, int((lp_w - 12) * loop_prog))
                cv2.rectangle(frame, (lx1 + 6, ly2 - 6), (lx1 + 6 + bar_w, ly2 - 3), EMERALD, -1)

    # Bottom dynamic glass sign dock with REAL hand icon sprites
    pulse = 0.5 + 0.5 * math.sin(now * 6.0)
    for idx, (key, x1, y1, x2, y2) in enumerate(hud_card_rects(w, h)):
        cfg = SIGNS[key]
        prog = active_progress.get(key)
        active = prog is not None
        is_mute_on = key == "MUTE" and muted
        # Gentle wave breathe across idle cards so the HUD feels alive
        idle_glow = 0.08 * (0.5 + 0.5 * math.sin(now * 2.2 - idx * 0.6))
        card_glow = (0.55 + 0.45 * pulse) if (active or is_mute_on) else idle_glow
        border_col = RED if is_mute_on else (cfg["color"] if active else (84, 112, 134))

        draw_rounded_glass_card(
            frame,
            x1,
            y1,
            x2,
            y2,
            border_col,
            border_w=2 if (active or is_mute_on) else 1,
            alpha=0.76 if (active or is_mute_on) else 0.60,
            radius=14 if wide else 10,
            pulse_glow=card_glow,
        )

        # Icon bounce/scale when hovered/active
        base_icon_sz = (y2 - y1) - (16 if wide else 12)
        pop_scale = (1.10 + 0.10 * pulse) if active else (1.06 if is_mute_on else 1.0)
        icon_sz = max(20, int(base_icon_sz * pop_scale))
        sprite = _get_hand_icon_bgra(key, icon_sz)

        if wide:
            badge_pad = 8
            badge_sz = (y2 - y1) - 2 * badge_pad
            icx = x1 + badge_pad + badge_sz // 2
            icy = (y1 + y2) // 2
            if sprite is not None:
                # Subtle glow halo behind active hand icon
                if active or is_mute_on:
                    cv2.circle(frame, (icx, icy), badge_sz // 2, border_col, 1, cv2.LINE_AA)
                _blend_bgra(frame, sprite, icx, icy, opacity=1.0 if (active or is_mute_on) else 0.92)
            else:
                bx1, by1 = x1 + badge_pad, y1 + badge_pad
                bx2, by2 = bx1 + badge_sz, by1 + badge_sz
                draw_hand_icon(frame, (bx1 + bx2) // 2, (by1 + by2) // 2, cfg, active or is_mute_on)

            tx = x1 + badge_pad + badge_sz + 10
            cv2.putText(
                frame,
                "MUTED" if is_mute_on else cfg["title"],
                (tx, y1 + 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                RED if is_mute_on else (cfg["color"] if active else WHITE),
                2 if (active or is_mute_on) else 1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                cfg["pose"],
                (tx, y1 + 49),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                GOLD if active else CYAN,
                1,
                cv2.LINE_AA,
            )
        else:
            if sprite is not None:
                _blend_bgra(frame, sprite, (x1 + x2) // 2, (y1 + y2) // 2 - 4, opacity=0.95)
            label = "MUTED" if is_mute_on else cfg["title"]
            (lw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.30, 1)
            cv2.putText(
                frame,
                label,
                ((x1 + x2 - lw) // 2, y2 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.30,
                RED if is_mute_on else (cfg["color"] if active else WHITE),
                1,
                cv2.LINE_AA,
            )

        if active:
            fill_w = max(4, int((x2 - x1 - 12) * prog))
            cv2.rectangle(frame, (x1 + 6, y2 - 6), (x1 + 6 + fill_w, y2 - 2), cfg["color"], -1)
            # Bright glowing leading spark tip on the progress bar
            cv2.circle(frame, (x1 + 6 + fill_w, y2 - 4), 4, WHITE, -1, cv2.LINE_AA)

    # Center feedback toast
    if show_status and status_msg:
        fs = 0.64 if wide else 0.44
        (tw, _), _ = cv2.getTextSize(status_msg, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
        tx1 = max(14, w // 2 - tw // 2 - 20)
        tx2 = min(w - 14, w // 2 + tw // 2 + 20)
        draw_glass_panel(frame, tx1, 14 if wide else 92, tx2, 54 if wide else 124, GOLD, 2, alpha=0.76)
        cv2.putText(frame, status_msg, (tx1 + 20, 42 if wide else 115), cv2.FONT_HERSHEY_SIMPLEX, fs, GOLD, 2, cv2.LINE_AA)
