"""Glass HUD rendering, responsive layout, sign cards, and fast quarter-res bloom."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.configuration import CYAN, DIM, EMERALD, GLASS_BG, GOLD, RED, WHITE, ColorBGR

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

    # Bottom sign dock
    for key, x1, y1, x2, y2 in hud_card_rects(w, h):
        cfg = SIGNS[key]
        prog = active_progress.get(key)
        active = prog is not None
        is_mute_on = key == "MUTE" and muted
        border_col = RED if is_mute_on else (cfg["color"] if active else (75, 96, 112))
        draw_glass_panel(
            frame, x1, y1, x2, y2, border_col, 2 if (active or is_mute_on) else 1, alpha=0.72 if active else 0.58
        )
        if wide:
            badge_pad = 9
            badge_sz = (y2 - y1) - 2 * badge_pad
            bx1, by1 = x1 + badge_pad, y1 + badge_pad
            bx2, by2 = bx1 + badge_sz, by1 + badge_sz
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (38, 52, 64), -1)
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), border_col, 1, cv2.LINE_AA)
            draw_hand_icon(frame, (bx1 + bx2) // 2, (by1 + by2) // 2, cfg, active or is_mute_on)
            tx = bx2 + 10
            cv2.putText(
                frame,
                "MUTED" if is_mute_on else cfg["title"],
                (tx, y1 + 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                RED if is_mute_on else (cfg["color"] if active else WHITE),
                2 if (active or is_mute_on) else 1,
                cv2.LINE_AA,
            )
            cv2.putText(frame, cfg["pose"], (tx, y1 + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.37, GOLD if active else CYAN, 1, cv2.LINE_AA)
        else:
            label = "MUTED" if is_mute_on else cfg["title"]
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
            cv2.putText(
                frame,
                label,
                ((x1 + x2 - lw) // 2, (y1 + y2 + lh) // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                RED if is_mute_on else (cfg["color"] if active else WHITE),
                1,
                cv2.LINE_AA,
            )

        if active:
            fill_w = max(2, int((x2 - x1 - 6) * prog))
            cv2.rectangle(frame, (x1 + 3, y2 - 5), (x1 + 3 + fill_w, y2 - 2), cfg["color"], -1)

    # Center feedback toast
    if show_status and status_msg:
        fs = 0.64 if wide else 0.44
        (tw, _), _ = cv2.getTextSize(status_msg, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
        tx1 = max(14, w // 2 - tw // 2 - 20)
        tx2 = min(w - 14, w // 2 + tw // 2 + 20)
        draw_glass_panel(frame, tx1, 14 if wide else 92, tx2, 54 if wide else 124, GOLD, 2, alpha=0.76)
        cv2.putText(frame, status_msg, (tx1 + 20, 42 if wide else 115), cv2.FONT_HERSHEY_SIMPLEX, fs, GOLD, 2, cv2.LINE_AA)
