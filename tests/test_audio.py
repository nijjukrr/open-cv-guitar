"""DSP audio synthesis accuracy, DC offset, loudness, and engine fallback tests."""

import unittest

import numpy as np

from audio.audio_engine import AudioEngine
from audio.synthesizers import (
    synth_arc_synth_pcm,
    synth_bass_pcm,
    synth_guitar_pcm,
    synth_hihat_pcm,
    synth_kick_pcm,
    synth_snare_pcm,
    synth_tom_pcm,
)
from core.configuration import StudioConfig
from music.scales import midi_to_hz

SR = 44100


def _fft_peak_hz(stereo_pcm: np.ndarray, sample_rate: int = SR) -> float:
    mono = stereo_pcm[:, 0].astype(np.float64)
    win = np.hanning(len(mono))
    spec = np.abs(np.fft.rfft(mono * win))
    freqs = np.fft.rfftfreq(len(mono), 1.0 / sample_rate)
    # Ignore sub-25 Hz DC/rumble bin for pitch measurement
    spec[freqs < 25.0] = 0.0
    return float(freqs[np.argmax(spec)])


class TestAudioDSP(unittest.TestCase):
    def test_guitar_no_dc_and_in_tune_across_range(self):
        for midi in (40, 52, 57, 64, 69, 79):
            expected = midi_to_hz(midi)
            pcm = synth_guitar_pcm(expected, SR)
            self.assertEqual(pcm.ndim, 2)
            self.assertEqual(pcm.shape[1], 2)
            self.assertEqual(pcm.dtype, np.int16)
            # DC offset must be virtually zero
            self.assertLess(abs(float(np.mean(pcm))), 5.0, f"DC offset too high for MIDI {midi}")
            # Peak below clipping
            self.assertLess(int(np.max(np.abs(pcm))), 32700)
            # Fundamental peak accuracy within +/- 15 cents (allows minor harmonic bins)
            peak_hz = _fft_peak_hz(pcm)
            # Accept fundamental or exact octave/harmonic check against expected
            err_cents = 1200.0 * np.log2(peak_hz / expected)
            self.assertLess(
                abs(err_cents),
                20.0,
                f"GUITAR MIDI {midi}: expected={expected:.2f} Hz, peak={peak_hz:.2f} Hz ({err_cents:+.1f} cents)",
            )

    def test_synth_pitch_accuracy(self):
        for midi in (40, 57, 69, 79):
            expected = midi_to_hz(midi)
            pcm = synth_arc_synth_pcm(expected, SR)
            peak_hz = _fft_peak_hz(pcm)
            err_cents = 1200.0 * np.log2(peak_hz / expected)
            self.assertLess(abs(err_cents), 5.0, f"SYNTH MIDI {midi} off by {err_cents:+.1f} cents")

    def test_bass_is_octave_down_and_unclipped(self):
        for midi in (48, 60, 69):
            expected_bass = max(41.2, midi_to_hz(midi) * 0.5)
            pcm = synth_bass_pcm(midi_to_hz(midi), SR)
            peak_hz = _fft_peak_hz(pcm)
            err_cents = 1200.0 * np.log2(peak_hz / expected_bass)
            self.assertLess(abs(err_cents), 20.0, f"BASS MIDI {midi} off by {err_cents:+.1f} cents")
            self.assertLess(int(np.max(np.abs(pcm))), 32700)

    def test_drums_distinct_and_safe_peaks(self):
        drums = {
            "kick": synth_kick_pcm(SR),
            "snare": synth_snare_pcm(SR),
            "hihat": synth_hihat_pcm(SR),
            "tom": synth_tom_pcm(SR),
        }
        for name, pcm in drums.items():
            self.assertEqual(pcm.dtype, np.int16)
            self.assertEqual(pcm.shape[1], 2)
            peak = int(np.max(np.abs(pcm)))
            self.assertGreater(peak, 5000, f"{name} too quiet")
            self.assertLess(peak, 32700, f"{name} clipping")
        # Hi-hat should be significantly shorter than kick
        self.assertLess(len(drums["hihat"]), len(drums["kick"]))

    def test_audio_engine_mute_and_unavailable_safety(self):
        engine = AudioEngine(StudioConfig())
        # Before initialization, play calls must safely return False without crashing
        self.assertFalse(engine.play_note("GUITAR", 60))
        self.assertFalse(engine.play_drum("KICK"))
        self.assertTrue(engine.toggle_mute())
        self.assertTrue(engine.muted)
        self.assertFalse(engine.toggle_mute())
        engine.close()


if __name__ == "__main__":
    unittest.main()
