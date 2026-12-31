"""Unit tests for geometry, gesture classification, smoothing, and debounce."""

import unittest

from vision.geometry import crosses, dist, intersection_point
from vision.gesture_recognition import LandmarkSmoother, SignTracker, detect_sign


def _make_hand_pts(
    idx_up=False, mid_up=False, ring_up=False, pinky_up=False, thumb="tucked"
):
    """Build a synthetic 21-point upright hand scaled ~100 px (wrist->mid MCP)."""
    pts = [(0, 0)] * 21
    pts[0] = (300, 400)  # wrist

    # Thumb
    if thumb == "up":
        pts[1], pts[2], pts[3], pts[4] = (260, 360), (245, 320), (235, 275), (230, 225)
    elif thumb == "down":
        pts[1], pts[2], pts[3], pts[4] = (260, 410), (245, 435), (235, 475), (230, 520)
    elif thumb == "out":
        pts[1], pts[2], pts[3], pts[4] = (255, 370), (225, 350), (195, 330), (165, 310)
    else:  # tucked
        pts[1], pts[2], pts[3], pts[4] = (275, 375), (285, 355), (295, 345), (300, 340)

    def finger(mcp_i, pip_i, dip_i, tip_i, x, is_up):
        pts[mcp_i] = (x, 300)
        if is_up:
            pts[pip_i] = (x, 255)
            pts[dip_i] = (x, 215)
            pts[tip_i] = (x, 175)
        else:
            pts[pip_i] = (x, 275)
            pts[dip_i] = (x, 305)
            pts[tip_i] = (x, 320)

    finger(5, 6, 7, 8, 275, idx_up)
    finger(9, 10, 11, 12, 300, mid_up)
    finger(13, 14, 15, 16, 325, ring_up)
    finger(17, 18, 19, 20, 350, pinky_up)
    return pts


class TestGeometryAndGestures(unittest.TestCase):
    def test_dist_and_crossing(self):
        self.assertAlmostEqual(dist((0, 0), (3, 4)), 5.0)
        self.assertTrue(crosses((0, 0), (100, 100), (0, 100), (100, 0)))
        self.assertEqual(intersection_point((0, 0), (100, 100), (0, 100), (100, 0)), (50, 50))
        # Parallel & zero-length segments
        self.assertFalse(crosses((0, 0), (100, 0), (0, 10), (100, 10)))
        self.assertFalse(crosses((5, 5), (5, 5), (0, 0), (10, 10)))

    def test_detect_all_signs(self):
        size = 100.0
        self.assertEqual(detect_sign(_make_hand_pts(False, False, False, False, "tucked"), size), "CLEAR")
        self.assertEqual(detect_sign(_make_hand_pts(True, False, False, True, "tucked"), size), "UNDO")
        self.assertEqual(detect_sign(_make_hand_pts(True, True, True, True, "out"), size), "DARK")
        self.assertEqual(detect_sign(_make_hand_pts(True, True, True, False, "tucked"), size), "SCALE")
        self.assertEqual(detect_sign(_make_hand_pts(False, False, False, False, "up"), size), "MUTE")
        self.assertEqual(detect_sign(_make_hand_pts(False, False, False, False, "down"), size), "HUD")
        self.assertEqual(detect_sign(_make_hand_pts(False, False, False, True, "out"), size), "QUIT")

    def test_sign_tracker_debounce_and_latch(self):
        tracker = SignTracker(confirm_frames=3)
        # Frames 1 & 2 should NOT confirm yet
        self.assertEqual(tracker.update("Left", "SCALE", 0.5, 1.0), (None, 0.0, False, False))
        self.assertEqual(tracker.update("Left", "SCALE", 0.5, 1.03), (None, 0.0, False, False))
        # Frame 3 confirms & starts timer at t=1.06
        sign, prog, trig, latched = tracker.update("Left", "SCALE", 0.5, 1.06)
        self.assertEqual(sign, "SCALE")
        self.assertAlmostEqual(prog, 0.0)
        self.assertFalse(trig)
        self.assertFalse(latched)
        # After hold finishes -> newly triggered once
        sign, prog, trig, latched = tracker.update("Left", "SCALE", 0.5, 1.60)
        self.assertTrue(trig)
        self.assertTrue(latched)
        # Subsequent frame remains latched without re-triggering
        sign, prog, trig, latched = tracker.update("Left", "SCALE", 0.5, 1.70)
        self.assertFalse(trig)
        self.assertTrue(latched)

    def test_landmark_smoother_reduces_jitter_but_tracks_fast_moves(self):
        smoother = LandmarkSmoother(base_alpha=0.5, fast_threshold_px=25.0)
        base = [(100, 100)] * 21
        smoother.smooth("Left", base)
        # Small 4px jitter should be smoothed
        jittered = [(104, 100)] * 21
        s_jit = smoother.smooth("Left", jittered)
        self.assertLess(s_jit[0][0], 104)
        # Large 60px strum jump should track immediately (alpha=1.0)
        jump = [(164, 100)] * 21
        s_jump = smoother.smooth("Left", jump)
        self.assertEqual(s_jump[0][0], 164)


if __name__ == "__main__":
    unittest.main()
