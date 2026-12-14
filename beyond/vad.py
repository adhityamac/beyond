"""Silero VAD (ONNX) voice activity detection with RMS energy fallback."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Callable

import numpy as np


def rms(chunk: np.ndarray) -> float:
    """Compute the root-mean-square amplitude of an audio array."""
    arr = np.asarray(chunk, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(arr))))


_rms = rms


def _call_session_factory(
    factory: Callable[..., Any],
    model_path: Path | None,
) -> Any:
    """Invoke ``factory`` with ``str(model_path)`` or no args when appropriate."""
    if model_path is not None:
        return factory(str(model_path))
    try:
        sig = inspect.signature(factory)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
            and p.default is inspect.Parameter.empty
        ]
        if not params:
            return factory()
    except (TypeError, ValueError):
        pass
    return factory(None)


class VoiceActivityDetector:
    """Voice activity detector using Silero VAD ONNX with RMS fallback."""

    def __init__(
        self,
        model_path: Path | None = None,
        threshold: float = 0.5,
        sample_rate: int = 16000,
        fallback_rms: float = 0.012,
        session_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.model_path: Path | None = Path(model_path) if model_path is not None else None
        self.threshold = float(threshold)
        self.sample_rate = int(sample_rate)
        self.fallback_rms = float(fallback_rms)
        self.using_onnx = False
        self._session: Any = None
        self._input_names: set[str] = set()
        self._v4_mode = False
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self._context_size()), dtype=np.float32)
        self._h = np.zeros((2, 1, 64), dtype=np.float32)
        self._c = np.zeros((2, 1, 64), dtype=np.float32)

        self._load_session(session_factory)

    def _load_session(self, session_factory: Callable[..., Any] | None) -> None:
        """Load ONNX session when model exists or ``session_factory`` is provided."""
        if session_factory is None:
            if self.model_path is None or not self.model_path.is_file():
                return

        try:
            if session_factory is not None:
                session = _call_session_factory(session_factory, self.model_path)
            else:
                import onnxruntime as ort

                session = ort.InferenceSession(
                    str(self.model_path),
                    providers=["CPUExecutionProvider"],
                )
        except Exception:
            self._session = None
            self.using_onnx = False
            return

        if session is None:
            self._session = None
            self.using_onnx = False
            return

        self._session = session
        if hasattr(session, "get_inputs"):
            try:
                self._input_names = {inp.name for inp in session.get_inputs()}
            except Exception:
                self._input_names = set()
        self._v4_mode = "h" in self._input_names and "c" in self._input_names
        self.using_onnx = True
        self.reset()

    def reset(self) -> None:
        """Reset ONNX recurrent hidden state."""
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self._context_size()), dtype=np.float32)
        self._h = np.zeros((2, 1, 64), dtype=np.float32)
        self._c = np.zeros((2, 1, 64), dtype=np.float32)

    def _window_size(self) -> int:
        """Return Silero VAD window size in samples for the configured sample rate."""
        return 256 if self.sample_rate == 8000 else 512

    def _context_size(self) -> int:
        """Return Silero VAD v5 context prefix length in samples."""
        return 32 if self.sample_rate == 8000 else 64

    def _run_onnx_window(self, window: np.ndarray) -> float:
        """Run a single fixed-size window through the ONNX session."""
        frame = window.reshape(1, -1).astype(np.float32, copy=False)
        sr = np.array(self.sample_rate, dtype=np.int64)

        if self._v4_mode:
            feed = {
                "input": frame,
                "h": self._h,
                "c": self._c,
                "sr": sr,
            }
        else:
            ctx_len = self._context_size()
            if self._context.shape[1] != ctx_len:
                self._context = np.zeros((1, ctx_len), dtype=np.float32)
            frame_with_ctx = np.concatenate([self._context, frame], axis=1)
            self._context = frame_with_ctx[:, -ctx_len:]
            feed = {
                "input": frame_with_ctx,
                "state": self._state,
                "sr": sr,
            }

        outputs = self._session.run(None, feed)
        prob = float(np.asarray(outputs[0]).reshape(-1)[0])

        if self._v4_mode and len(outputs) >= 3:
            self._h = np.asarray(outputs[1], dtype=np.float32)
            self._c = np.asarray(outputs[2], dtype=np.float32)
        elif not self._v4_mode and len(outputs) >= 2:
            self._state = np.asarray(outputs[1], dtype=np.float32)

        return prob

    def _infer_onnx(self, chunk: np.ndarray) -> float:
        """Run ONNX inference over ``chunk`` in Silero-sized windows."""
        samples = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return 0.0

        win = self._window_size()
        max_prob = 0.0
        for offset in range(0, samples.size, win):
            piece = samples[offset : offset + win]
            if piece.size < win:
                piece = np.pad(piece, (0, win - piece.size), mode="constant")
            prob = self._run_onnx_window(piece)
            if prob > max_prob:
                max_prob = prob
        return max_prob

    def is_speech(
        self,
        chunk: np.ndarray,
        rms_threshold: float | None = None,
    ) -> tuple[bool, float]:
        """Detect speech in ``chunk`` and return ``(detected, confidence_or_rms)``."""
        if self.using_onnx and self._session is not None:
            prob = self._infer_onnx(chunk)
            return prob >= self.threshold, prob

        level = _rms(chunk)
        thresh = self.fallback_rms if rms_threshold is None else float(rms_threshold)
        return level > thresh, level
