"""Centralized configuration and Iron Man BGR palette constants."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

ColorBGR = Tuple[int, int, int]

# Iron Man Palette (OpenCV uses BGR)
CYAN: ColorBGR = (255, 220, 60)      # Arc-reactor cyan
GOLD: ColorBGR = (50, 198, 255)      # Iron Man gold
RED: ColorBGR = (68, 68, 245)        # Mark armor crimson
EMERALD: ColorBGR = (120, 235, 110)  # Active loop / scale green
WHITE: ColorBGR = (245, 250, 255)
GLASS_BG: ColorBGR = (16, 18, 26)
DIM: ColorBGR = (95, 110, 128)

INSTRUMENT_MODES: Tuple[str, ...] = ("DUAL", "GUITAR", "BASS", "SYNTH")
INST_COLORS: Dict[str, ColorBGR] = {
    "GUITAR": CYAN,
    "BASS": RED,
    "SYNTH": GOLD,
}


@dataclass(frozen=True)
class StudioConfig:
    """Immutable runtime settings for the Air Guitar Studio."""

    sample_rate: int = 44100
    audio_buffer: int = 256
    audio_channels: int = 48
    midi_min: int = 40
    midi_max: int = 79
    camera_index: int = 0
    camera_width: int = 1280
    camera_height: int = 720
    camera_retry_attempts: int = 30
    camera_retry_delay_s: float = 2.0
    max_num_hands: int = 2
    model_complexity: int = 1
    min_detection_confidence: float = 0.65
    min_tracking_confidence: float = 0.55
    pinch_start_ratio: float = 0.30
    pinch_release_ratio: float = 0.45
    min_string_length_px: float = 60.0
    string_cooldown_s: float = 0.14
    drum_cooldown_s: float = 0.13
    drum_min_downward_px: float = 10.0
    landmark_smooth_alpha: float = 0.62
    gesture_confirm_frames: int = 3
    max_loop_events: int = 2000
    min_loop_duration_s: float = 0.6
    max_particles: int = 180
    master_volume: float = 1.0
    instrument_volumes: Dict[str, float] = field(
        default_factory=lambda: {"GUITAR": 0.90, "BASS": 0.95, "SYNTH": 0.85, "DRUMS": 0.95}
    )
    bloom_scale: float = 0.25  # Quarter-res bloom: ~4x faster than half-res
    bloom_sigma: float = 4.2
    window_title: str = "Iron Man Air Guitar Studio"
