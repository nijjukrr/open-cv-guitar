"""MIDI frequency conversion, note naming, scales, and length-to-note mapping."""

from __future__ import annotations

from typing import List, Sequence, Tuple

NOTE_NAMES: Tuple[str, ...] = (
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"
)

_RAW_SCALES: Tuple[Tuple[str, List[int]], ...] = (
    ("C PENTATONIC", [o + s for o in (36, 48, 60, 72) for s in (0, 2, 4, 7, 9)]),
    ("A MINOR BLUES", [o + s for o in (33, 45, 57, 69) for s in (0, 3, 5, 6, 7, 10)]),
    ("D DORIAN", [o + s for o in (38, 50, 62, 74) for s in (0, 2, 3, 5, 7, 9, 10)]),
    ("HIRAJOSHI", [o + s for o in (36, 48, 60, 72) for s in (0, 2, 3, 7, 8)]),
)

SCALES: Tuple[Tuple[str, Tuple[int, ...]], ...] = tuple(
    (name, tuple(sorted({m for m in notes if 40 <= m <= 79})))
    for name, notes in _RAW_SCALES
)


def midi_to_hz(midi_note: int) -> float:
    """Convert MIDI note number (69 = A4) to frequency in Hz."""
    return 440.0 * (2.0 ** ((midi_note - 69) / 12.0))


def midi_to_name(midi_note: int) -> str:
    """Convert MIDI note number (e.g., 60) to scientific pitch name (e.g., 'C4')."""
    return f"{NOTE_NAMES[midi_note % 12]}{midi_note // 12 - 1}"


def note_index_for_length(
    length_px: float,
    scale: Sequence[int],
    min_px: float = 80.0,
    max_px: float = 900.0,
) -> int:
    """Map string length in pixels to a scale index (longer = lower note)."""
    if not scale:
        return 0
    if max_px <= min_px:
        return 0
    clamped = min(max(float(length_px), min_px), max_px)
    t = (clamped - min_px) / (max_px - min_px)
    idx = int(round((1.0 - t) * (len(scale) - 1)))
    return max(0, min(len(scale) - 1, idx))


def safe_scale_note(scale: Sequence[int], idx: int, fallback: int = 60) -> int:
    """Safely fetch a MIDI note from a scale with clamping and empty-scale guard."""
    if not scale:
        return fallback
    return int(scale[max(0, min(len(scale) - 1, int(idx)))])
