"""Professional DSP synthesis engine (zero external audio files).

Fixes vs baseline:
- Removes DC offset from Karplus-Strong excitation (eliminates 0 Hz drift)
- Compensates for the 0.5-sample phase delay of the 2-point loop filter using
  fractional-delay linear interpolation (keeps MIDI 40..79 in tight tune)
- Normalizes decay across pitch so low and high strings ring consistently
- Vectorizes high-overhead steps for fast startup
"""

from __future__ import annotations

import math
import numpy as np


def _normalize_stereo(samples: np.ndarray, pan: float = 0.0, gain: float = 0.55) -> np.ndarray:
    """Normalize mono float32 waveform to clipped 16-bit stereo PCM with equal-power pan."""
    s = np.asarray(samples, dtype=np.float32)
    # Remove any residual DC offset
    s = s - float(np.mean(s))
    peak = float(np.max(np.abs(s)))
    if peak > 1e-6:
        s = s / peak * gain
    p = max(-1.0, min(1.0, float(pan)))
    left_g = math.sqrt(0.5 * (1.0 - p))
    right_g = math.sqrt(0.5 * (1.0 + p))
    left = np.clip(s * left_g * 32767.0, -32767, 32767).astype(np.int16)
    right = np.clip(s * right_g * 32767.0, -32767, 32767).astype(np.int16)
    return np.ascontiguousarray(np.column_stack([left, right]))


def _karplus_strong_tuned(
    freq: float,
    sample_rate: int,
    dur: float = 1.6,
    t60_s: float = 2.4,
    pre_smooth: bool = False,
    seed: int = 42,
) -> np.ndarray:
    """DC-free, fractional-delay tuned Karplus-Strong plucked string."""
    n = int(sample_rate * dur)
    # Subtract 0.5 samples to compensate for 2-point averaging filter phase delay
    exact_delay = max(2.0, (sample_rate / float(freq)) - 0.5)
    period = int(exact_delay)
    frac = exact_delay - period

    rng = np.random.default_rng(seed)
    buf = rng.uniform(-1.0, 1.0, period + 1).astype(np.float32)
    if pre_smooth:
        buf = 0.25 * np.roll(buf, 1) + 0.5 * buf + 0.25 * np.roll(buf, -1)
    # Remove DC offset completely from excitation
    buf -= float(np.mean(buf))

    # Time-normalized per-cycle decay so low and high notes ring consistently
    decay = float(0.001 ** ((period / sample_rate) / max(0.3, t60_s)))
    # All-pass / linear fractional interpolation coefficient
    c = (1.0 - frac) / (1.0 + frac)

    # Fast cycle-by-cycle generation with fractional tuning filter
    out = np.empty(n, dtype=np.float32)
    idx = 0
    prev_last = 0.0
    cycle_len = period
    while idx < n:
        take = min(cycle_len, n - idx)
        out[idx:idx + take] = buf[:take]
        idx += take
        # Two-point low-pass filter on the working period
        core = buf[:cycle_len]
        lp = decay * 0.5 * (core + np.roll(core, -1))
        # First-order fractional delay compensation via simple linear blend
        shifted = np.empty_like(lp)
        shifted[0] = (1.0 - c) * lp[0] + c * prev_last
        shifted[1:] = (1.0 - c) * lp[1:] + c * lp[:-1]
        prev_last = float(lp[-1])
        buf[:cycle_len] = shifted

    fade = min(n, int(sample_rate * 0.04))
    out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return out


def synth_guitar_pcm(freq: float, sample_rate: int = 44100, dur: float = 1.6) -> np.ndarray:
    """Bright, tuned Karplus-Strong guitar note (16-bit stereo PCM)."""
    raw = _karplus_strong_tuned(
        freq=freq,
        sample_rate=sample_rate,
        dur=dur,
        t60_s=2.6,
        pre_smooth=False,
        seed=int(round(freq * 100)) + 7,
    )
    # Blend a gentle fundamental reinforce so low notes never bury under upper harmonics
    t = np.arange(len(raw), dtype=np.float32) / sample_rate
    fund = 0.28 * np.sin(2.0 * np.pi * freq * t) * np.exp(-2.1 * t)
    return _normalize_stereo(raw * 0.85 + fund, gain=0.62)


def synth_bass_pcm(freq: float, sample_rate: int = 44100, dur: float = 1.6) -> np.ndarray:
    """Warm, tight octave-down bass note with controlled sub-fundamental."""
    bass_freq = max(41.2, float(freq) * 0.5)
    raw = _karplus_strong_tuned(
        freq=bass_freq,
        sample_rate=sample_rate,
        dur=dur,
        t60_s=2.2,
        pre_smooth=True,
        seed=int(round(bass_freq * 100)) + 19,
    )
    t = np.arange(len(raw), dtype=np.float32) / sample_rate
    sub = 0.55 * np.sin(2.0 * np.pi * bass_freq * t) * np.exp(-2.6 * t)
    return _normalize_stereo(np.tanh((raw * 0.65 + sub) * 1.1), gain=0.68)


def synth_arc_synth_pcm(freq: float, sample_rate: int = 44100, dur: float = 1.25) -> np.ndarray:
    """Crisp FM harmonic pluck (Iron Man Arc lead)."""
    n = int(sample_rate * dur)
    t = np.arange(n, dtype=np.float32) / sample_rate
    mod_env = np.exp(-8.5 * t)
    amp_env = (1.0 - np.exp(-180.0 * t)) * np.exp(-3.4 * t)
    mod = 1.6 * mod_env * np.sin(2.0 * np.pi * (freq * 2.0) * t)
    carrier = (
        0.76 * np.sin(2.0 * np.pi * freq * t + mod)
        + 0.24 * np.sin(2.0 * np.pi * (freq * 1.5) * t) * np.exp(-5.5 * t)
    )
    return _normalize_stereo(carrier * amp_env, gain=0.58)


def synth_kick_pcm(sample_rate: int = 44100) -> np.ndarray:
    """Punchy synthesized kick drum."""
    dur = 0.36
    t = np.arange(int(sample_rate * dur), dtype=np.float32) / sample_rate
    freq_env = 150.0 * np.exp(-20.0 * t) + 46.0
    phase = 2.0 * np.pi * np.cumsum(freq_env) / sample_rate
    body = np.sin(phase) * np.exp(-7.8 * t)
    rng = np.random.default_rng(101)
    click = rng.uniform(-1.0, 1.0, len(t)).astype(np.float32) * np.exp(-95.0 * t) * 0.22
    return _normalize_stereo(np.tanh((body + click) * 1.45), gain=0.82)


def synth_snare_pcm(sample_rate: int = 44100) -> np.ndarray:
    """Crisp synthesized snare drum (body tone + high-passed noise snap)."""
    dur = 0.24
    t = np.arange(int(sample_rate * dur), dtype=np.float32) / sample_rate
    rng = np.random.default_rng(202)
    noise = rng.uniform(-1.0, 1.0, len(t)).astype(np.float32)
    noise = noise - np.roll(noise, 1) * 0.72
    snap = noise * np.exp(-16.0 * t) * 0.85
    body = np.sin(2.0 * np.pi * (190.0 * np.exp(-9.0 * t) + 125.0) * t) * np.exp(-18.0 * t) * 0.55
    return _normalize_stereo(snap + body, gain=0.72)


def synth_hihat_pcm(sample_rate: int = 44100) -> np.ndarray:
    """Tight metallic closed hi-hat."""
    dur = 0.11
    t = np.arange(int(sample_rate * dur), dtype=np.float32) / sample_rate
    rng = np.random.default_rng(303)
    noise = rng.uniform(-1.0, 1.0, len(t)).astype(np.float32)
    hp = noise - np.roll(noise, 1)
    ring = (
        np.sin(2.0 * np.pi * 3420.0 * t)
        + np.sin(2.0 * np.pi * 5180.0 * t)
        + np.sin(2.0 * np.pi * 7610.0 * t)
    ) * 0.12
    out = (hp * 0.85 + ring) * np.exp(-38.0 * t)
    return _normalize_stereo(out, gain=0.55)


def synth_tom_pcm(sample_rate: int = 44100) -> np.ndarray:
    """Warm resonant air-tom drum."""
    dur = 0.32
    t = np.arange(int(sample_rate * dur), dtype=np.float32) / sample_rate
    freq_env = 220.0 * np.exp(-11.5 * t) + 98.0
    phase = 2.0 * np.pi * np.cumsum(freq_env) / sample_rate
    out = np.sin(phase) * np.exp(-8.8 * t)
    return _normalize_stereo(np.tanh(out * 1.25), gain=0.74)
