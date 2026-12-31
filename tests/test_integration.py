"""Headless integration & render performance tests across 1280x720 and 640x480."""

import time
import unittest

import numpy as np

from core.application import AirGuitarStudio
from tests.test_gestures import _make_hand_pts


class TestStudioIntegration(unittest.TestCase):
    def test_dual_hand_strum_record_and_deleted_string_safety(self):
        studio = AirGuitarStudio()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        # Create a string with stable ID
        s = studio.add_string((400, 350), (850, 350), inst="GUITAR")
        self.assertIsNotNone(s)
        self.assertEqual(s["id"], 1)

        # Start recording
        studio.handle_key(ord("r"), 1.0)
        self.assertEqual(studio.loop.state, "REC")

        # Simulated swipe across string y=350 with Left hand
        hand1 = _make_hand_pts(True, True, False, False, "tucked")
        hand1[8] = (600, 310)
        hand1[12] = (630, 310)
        studio.process_frame(frame, [("Left", hand1)], now=1.05, dt=0.03)

        hand2 = _make_hand_pts(True, True, False, False, "tucked")
        hand2[8] = (600, 390)
        hand2[12] = (630, 390)
        studio.process_frame(frame, [("Left", hand2)], now=1.20, dt=0.03)

        # Event should be captured in loop
        self.assertGreaterEqual(len(studio.loop.events), 1)

        # Enter loop, delete string via Undo, ensure playback still runs safely
        studio.handle_key(ord("r"), 2.0)
        self.assertEqual(studio.loop.state, "LOOP")
        studio.handle_key(ord("u"), 2.05)
        self.assertEqual(len(studio.strings), 0)
        out = studio.process_frame(frame, [], now=2.30, dt=0.03)
        self.assertEqual(out.shape, (720, 1280, 3))

    def test_small_640x480_and_1280x720_render_speed(self):
        studio = AirGuitarStudio()
        studio.add_string((120, 220), (500, 240))
        studio.handle_key(ord("r"), 0.0)
        studio.loop.record_drum(0.1, "KICK")
        studio.handle_key(ord("r"), 1.0)

        # Small 640x480 smoke check (no overlap / no crash)
        small = np.zeros((480, 640, 3), dtype=np.uint8)
        out_small = studio.process_frame(small, [], now=1.1, dt=0.016)
        self.assertEqual(out_small.shape, (480, 640, 3))

        # 1280x720 render benchmark
        big = np.full((720, 1280, 3), 40, dtype=np.uint8)
        times = []
        t = 1.2
        for _ in range(25):
            t0 = time.perf_counter()
            studio.process_frame(big, [], now=t, dt=0.016)
            times.append((time.perf_counter() - t0) * 1000.0)
            t += 0.016
        avg_ms = float(np.mean(times))
        print(f"\n[PERF] Studio process_frame 1280x720 avg={avg_ms:.2f} ms (max_render_fps={1000/avg_ms:.1f})")
        self.assertLess(avg_ms, 50.0)


if __name__ == "__main__":
    unittest.main()
