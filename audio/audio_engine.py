"""Low-latency audio engine with graceful silent fallback and volume control."""

from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np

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


class AudioEngine:
    """Manages pygame mixer lifecycle, pre-synthesized banks, mute, and volume."""

    def __init__(self, config: StudioConfig) -> None:
        self.config = config
        self.available: bool = False
        self.muted: bool = False
        self.master_volume: float = max(0.0, min(1.0, config.master_volume))
        self.instrument_volumes: Dict[str, float] = dict(config.instrument_volumes)
        self._pygame = None
        self._notes: Dict[str, Dict[int, object]] = {"GUITAR": {}, "BASS": {}, "SYNTH": {}}
        self._drums: Dict[str, object] = {}
        self.init_time_ms: float = 0.0
        self.last_error: Optional[str] = None

    def initialize(self) -> bool:
        """Initialize mixer and synthesize sound banks. Falls back cleanly on failure."""
        t0 = time.perf_counter()
        try:
            import pygame

            self._pygame = pygame
            pygame.mixer.pre_init(
                self.config.sample_rate, -16, 2, self.config.audio_buffer
            )
            pygame.mixer.init()
            pygame.mixer.set_num_channels(self.config.audio_channels)
            make_sound = pygame.sndarray.make_sound
            sr = self.config.sample_rate

            for m in range(self.config.midi_min, self.config.midi_max + 1):
                hz = midi_to_hz(m)
                self._notes["GUITAR"][m] = make_sound(synth_guitar_pcm(hz, sr))
                self._notes["BASS"][m] = make_sound(synth_bass_pcm(hz, sr))
                self._notes["SYNTH"][m] = make_sound(synth_arc_synth_pcm(hz, sr))

            self._drums = {
                "KICK": make_sound(synth_kick_pcm(sr)),
                "SNARE": make_sound(synth_snare_pcm(sr)),
                "HIHAT": make_sound(synth_hihat_pcm(sr)),
                "TOM": make_sound(synth_tom_pcm(sr)),
            }
            self.available = True
            self.last_error = None
        except Exception as exc:  # pragma: no cover - hardware/driver path
            self.available = False
            self.last_error = str(exc)
        finally:
            self.init_time_ms = (time.perf_counter() - t0) * 1000.0
        return self.available

    def play_note(self, inst: str, midi_note: int, velocity: float = 1.0, pan: float = 0.0) -> bool:
        """Play a pre-synthesized note safely. Returns True if queued on a channel."""
        if self.muted or not self.available:
            return False
        bank = self._notes.get(inst) or self._notes.get("GUITAR", {})
        sound = bank.get(int(midi_note))
        if sound is None:
            return False
        vol = max(0.0, min(1.0, velocity)) * self.master_volume * self.instrument_volumes.get(inst, 1.0)
        ch = sound.play()
        if ch is None:
            return False
        p = max(-1.0, min(1.0, float(pan)))
        left_v = vol * min(1.0, 1.0 - max(0.0, p))
        right_v = vol * min(1.0, 1.0 + min(0.0, p))
        ch.set_volume(left_v, right_v)
        return True

    def play_drum(self, drum_key: str, velocity: float = 1.0) -> bool:
        """Play a synthesized drum pad sound safely."""
        if self.muted or not self.available:
            return False
        sound = self._drums.get(drum_key)
        if sound is None:
            return False
        vol = max(0.0, min(1.0, velocity)) * self.master_volume * self.instrument_volumes.get("DRUMS", 1.0)
        ch = sound.play()
        if ch is None:
            return False
        ch.set_volume(vol)
        return True

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        if self.muted and self.available and self._pygame is not None:
            self._pygame.mixer.stop()
        return self.muted

    def close(self) -> None:
        if self._pygame is not None and self.available:
            try:
                self._pygame.mixer.stop()
                self._pygame.mixer.quit()
            except Exception:
                pass
        self.available = False
