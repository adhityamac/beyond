"""Pure-NumPy TTS voice DSP filter (metallic comb + doubling + low-pass + ring mod)."""

from __future__ import annotations

import os

import numpy as np

__all__ = ["apply_voice_fx", "resolve_voice_fx_amount"]


def resolve_voice_fx_amount(amount: float | None = None) -> float:
    """Resolve voice FX intensity from explicit argument or ``BEYOND_VOICE_FX`` env."""
    if amount is not None:
        return max(0.0, float(amount))
    raw = os.environ.get("BEYOND_VOICE_FX", "0").strip()
    if not raw:
        return 0.0
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 0.0


def _comb_filter(x: np.ndarray, delay_samples: int, feedback: float = 0.5) -> np.ndarray:
    """Apply an IIR comb filter ``y[n] = x[n] + feedback * y[n - d]`` in block-vectorized NumPy."""
    d = max(1, int(delay_samples))
    y = x.copy()
    for start in range(d, len(x), d):
        end = min(start + d, len(x))
        width = end - start
        y[start:end] += feedback * y[start - d : start - d + width]
    return y


def _lowpass_fir(x: np.ndarray, sample_rate: int, cutoff_hz: float = 260.0) -> np.ndarray:
    """Apply a lightweight Hamming-windowed low-pass FIR filter in pure NumPy."""
    taps = max(9, min(129, int(sample_rate / max(cutoff_hz, 50.0)) | 1))
    n = np.arange(taps, dtype=np.float32) - (taps - 1) / 2.0
    fc = min(0.45, float(cutoff_hz) / max(1, sample_rate))
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(n == 0.0, 2.0 * fc, np.sin(2.0 * np.pi * fc * n) / (np.pi * n))
    h = h * np.hamming(taps).astype(np.float32)
    h_sum = float(np.sum(h))
    if h_sum != 0.0:
        h /= h_sum
    return np.convolve(x, h, mode="same").astype(np.float32)


def apply_voice_fx(
    audio: np.ndarray,
    sample_rate: int,
    *,
    amount: float | None = None,
) -> np.ndarray:
    """Apply optional metallic/layered voice DSP effect to mono or stereo PCM audio.

    Returns ``audio`` unchanged when ``amount <= 0`` (the default).
    """
    k = resolve_voice_fx_amount(amount)
    if k <= 0.0 or audio.size == 0 or sample_rate <= 0:
        return audio

    orig_dtype = audio.dtype
    x = audio.mean(axis=1) if audio.ndim > 1 else audio
    x = x.astype(np.float32)
    if np.issubdtype(orig_dtype, np.integer):
        scale = float(np.iinfo(orig_dtype).max)
        x = x / scale
    else:
        scale = 1.0

    comb = _comb_filter(x, int(sample_rate * 0.0085), feedback=0.5)
    late_delay = max(1, int(sample_rate * 0.021))
    late = np.concatenate([np.zeros(late_delay, dtype=np.float32), x])[: len(x)]
    low = _lowpass_fir(x, sample_rate, cutoff_hz=260.0)
    t = np.arange(len(x), dtype=np.float32) / float(sample_rate)
    ring = x * np.sin(2.0 * np.pi * 46.0 * t)

    y = x + k * (0.32 * comb + 0.28 * late + 0.55 * low + 0.12 * ring)
    peak = float(np.max(np.abs(y))) or 1.0
    norm = (y / peak * 0.9).astype(np.float32)

    if np.issubdtype(orig_dtype, np.integer):
        info = np.iinfo(orig_dtype)
        return np.clip(norm * scale, info.min, info.max).astype(orig_dtype)
    return norm
