"""Gesture classification, temporal debounce, and adaptive landmark smoothing."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from vision.geometry import Point2D, dist


def detect_sign(pts: Sequence[Point2D], size: float) -> Optional[str]:
    """Classify static hand sign cleanly without colliding with pinch or strum."""
    if len(pts) < 21 or size <= 1e-3:
        return None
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


class LandmarkSmoother:
    """Lightweight exponential moving average smoother with speed-adaptive alpha.

    Slow hand movement gets strong jitter suppression; fast strums jump immediately
    so instrument latency stays imperceptible.
    """

    def __init__(self, base_alpha: float = 0.62, fast_threshold_px: float = 28.0) -> None:
        self.base_alpha = min(1.0, max(0.15, float(base_alpha)))
        self.fast_threshold_px = max(5.0, float(fast_threshold_px))
        self._state: Dict[str, List[Tuple[float, float]]] = {}

    def smooth(self, hand_key: str, raw_pts: Sequence[Point2D]) -> List[Point2D]:
        prev = self._state.get(hand_key)
        if prev is None or len(prev) != len(raw_pts):
            self._state[hand_key] = [(float(x), float(y)) for x, y in raw_pts]
            return list(raw_pts)

        out_f: List[Tuple[float, float]] = []
        out_i: List[Point2D] = []
        for (px, py), (rx, ry) in zip(prev, raw_pts):
            move = dist((px, py), (rx, ry))
            # Scale alpha up toward 1.0 during rapid strums to avoid lag
            alpha = min(1.0, self.base_alpha + (1.0 - self.base_alpha) * min(1.0, move / self.fast_threshold_px))
            sx = px + alpha * (rx - px)
            sy = py + alpha * (ry - py)
            out_f.append((sx, sy))
            out_i.append((int(round(sx)), int(round(sy))))
        self._state[hand_key] = out_f
        return out_i

    def drop_missing(self, seen_keys: set[str]) -> None:
        for k in [key for key in self._state if key not in seen_keys]:
            self._state.pop(k, None)


class SignTracker:
    """Debounces hand signs with temporal confirmation frames before starting hold timer."""

    def __init__(self, confirm_frames: int = 3) -> None:
        self.confirm_frames = max(1, int(confirm_frames))
        self._state: Dict[str, dict] = {}

    def update(
        self, hand_key: str, candidate: Optional[str], hold_duration: float, now: float
    ) -> Tuple[Optional[str], float, bool, bool]:
        """Return (confirmed_sign, progress, newly_triggered, latched)."""
        if candidate is None:
            self._state.pop(hand_key, None)
            return None, 0.0, False, False

        st = self._state.get(hand_key)
        if st is None or st["sign"] != candidate:
            self._state[hand_key] = {
                "sign": candidate,
                "frames": 1,
                "start": None,
                "latched": False,
            }
            st = self._state[hand_key]
        else:
            st["frames"] += 1

        if st["frames"] < self.confirm_frames:
            return None, 0.0, False, False

        if st["start"] is None:
            st["start"] = now

        if st["latched"]:
            return candidate, 1.0, False, True

        progress = min(1.0, max(0.0, (now - st["start"]) / max(0.05, hold_duration)))
        if progress >= 1.0:
            st["latched"] = True
            return candidate, 1.0, True, True
        return candidate, progress, False, False

    def clear_hand(self, hand_key: str) -> None:
        self._state.pop(hand_key, None)

    def drop_missing(self, seen_keys: set[str]) -> None:
        for k in [key for key in self._state if key not in seen_keys]:
            self._state.pop(k, None)
