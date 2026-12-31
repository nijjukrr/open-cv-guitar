"""Unit and edge-case tests for the LoopEngine recording/playback state machine."""

import unittest

from music.recording import LoopEngine


class TestLoopEngine(unittest.TestCase):
    def test_full_cycle_record_loop_stop_resume_clear(self):
        loop = LoopEngine(max_events=100, min_duration_s=0.5)
        self.assertEqual(loop.state, "IDLE")

        # Start recording
        loop.cycle(10.0)
        self.assertEqual(loop.state, "REC")
        self.assertTrue(loop.record_note(10.2, 60, "GUITAR", 0.8, (100, 200), string_id=1))
        self.assertTrue(loop.record_drum(10.5, "KICK", 0.9))

        # Finish recording -> enters LOOP
        loop.cycle(11.0)
        self.assertEqual(loop.state, "LOOP")
        self.assertAlmostEqual(loop.duration_s, 1.0, places=3)

        due1, prog1 = loop.poll_due(11.25)
        self.assertEqual(len(due1), 1)
        self.assertEqual(due1[0].event_type, "note")
        self.assertAlmostEqual(prog1, 0.25, places=2)

        due2, _ = loop.poll_due(11.6)
        self.assertEqual(len(due2), 1)
        self.assertEqual(due2[0].drum_key, "KICK")

        # Wrap around seamlessly to next cycle
        due_wrap, prog_wrap = loop.poll_due(12.25)
        self.assertEqual(len(due_wrap), 1)
        self.assertEqual(due_wrap[0].event_type, "note")
        self.assertAlmostEqual(prog_wrap, 0.25, places=2)

        # Pause -> Resume -> Clear
        loop.cycle(12.3)
        self.assertEqual(loop.state, "STOP")
        loop.cycle(13.0)
        self.assertEqual(loop.state, "LOOP")
        loop.clear()
        self.assertEqual(loop.state, "IDLE")
        self.assertEqual(len(loop.events), 0)

    def test_empty_recording_returns_idle(self):
        loop = LoopEngine()
        loop.cycle(5.0)
        self.assertEqual(loop.state, "REC")
        msg = loop.cycle(6.0)
        self.assertEqual(loop.state, "IDLE")
        self.assertIn("EMPTY", msg)

    def test_max_events_cap_enforced(self):
        loop = LoopEngine(max_events=3)
        loop.cycle(0.0)
        self.assertTrue(loop.record_drum(0.1, "KICK"))
        self.assertTrue(loop.record_drum(0.2, "SNARE"))
        self.assertTrue(loop.record_drum(0.3, "HIHAT"))
        self.assertFalse(loop.record_drum(0.4, "TOM"))
        self.assertEqual(len(loop.events), 3)
        self.assertEqual(loop.dropped_events, 1)


if __name__ == "__main__":
    unittest.main()
