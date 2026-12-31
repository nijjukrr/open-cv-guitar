"""Unit and boundary tests for music theory, scales, and note mapping."""

import unittest

from music.scales import SCALES, midi_to_hz, midi_to_name, note_index_for_length, safe_scale_note


class TestMusicScales(unittest.TestCase):
    def test_midi_to_hz_reference_pitches(self):
        self.assertAlmostEqual(midi_to_hz(69), 440.0, places=5)
        self.assertAlmostEqual(midi_to_hz(57), 220.0, places=5)
        self.assertAlmostEqual(midi_to_hz(81), 880.0, places=5)
        self.assertAlmostEqual(midi_to_hz(60), 261.6256, places=3)

    def test_midi_to_name(self):
        self.assertEqual(midi_to_name(60), "C4")
        self.assertEqual(midi_to_name(69), "A4")
        self.assertEqual(midi_to_name(40), "E2")
        self.assertEqual(midi_to_name(79), "G5")

    def test_all_scales_valid_and_sorted(self):
        self.assertEqual(len(SCALES), 4)
        for name, notes in SCALES:
            self.assertTrue(name)
            self.assertGreater(len(notes), 5)
            self.assertEqual(list(notes), sorted(set(notes)))
            self.assertTrue(all(40 <= m <= 79 for m in notes))

    def test_note_index_for_length_inverse_mapping(self):
        scale = SCALES[0][1]
        short_idx = note_index_for_length(80, scale)
        long_idx = note_index_for_length(900, scale)
        self.assertEqual(short_idx, len(scale) - 1)
        self.assertEqual(long_idx, 0)
        # Boundary clamping
        self.assertEqual(note_index_for_length(0, scale), len(scale) - 1)
        self.assertEqual(note_index_for_length(5000, scale), 0)

    def test_empty_scale_and_out_of_bounds_guards(self):
        self.assertEqual(note_index_for_length(300, []), 0)
        self.assertEqual(safe_scale_note([], 5, fallback=60), 60)
        self.assertEqual(safe_scale_note([40, 50, 60], -5), 40)
        self.assertEqual(safe_scale_note([40, 50, 60], 99), 60)


if __name__ == "__main__":
    unittest.main()
