"""Unit tests for beyond.vad."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from beyond.vad import VoiceActivityDetector


class FakeV5Session:
    """Mock Silero VAD v5 ONNX session."""

    def __init__(self, probs: list[float] | None = None) -> None:
        self.probs = list(probs) if probs is not None else [0.8]
        self.calls: list[dict[str, np.ndarray]] = []
        self._idx = 0

    def get_inputs(self):
        return [
            SimpleNamespace(name="input"),
            SimpleNamespace(name="state"),
            SimpleNamespace(name="sr"),
        ]

    def run(self, output_names, feed):
        self.calls.append(
            {
                "input": feed["input"].copy(),
                "state": feed["state"].copy(),
                "sr": feed["sr"].copy(),
            }
        )
        prob = self.probs[min(self._idx, len(self.probs) - 1)]
        self._idx += 1
        next_state = feed["state"] + 1.0
        return [np.array([[prob]], dtype=np.float32), next_state]


class FakeV4Session:
    """Mock Silero VAD v4 ONNX session with h/c hidden states."""

    def __init__(self, prob: float = 0.75) -> None:
        self.prob = prob
        self.calls: list[dict[str, np.ndarray]] = []

    def get_inputs(self):
        return [
            SimpleNamespace(name="input"),
            SimpleNamespace(name="h"),
            SimpleNamespace(name="c"),
            SimpleNamespace(name="sr"),
        ]

    def run(self, output_names, feed):
        self.calls.append(
            {
                "h": feed["h"].copy(),
                "c": feed["c"].copy(),
            }
        )
        return [
            np.array([[self.prob]], dtype=np.float32),
            feed["h"] + 0.5,
            feed["c"] + 0.25,
        ]


def test_vad_rms_fallback_when_model_missing(tmp_path: Path) -> None:
    vad_none = VoiceActivityDetector(model_path=None, fallback_rms=0.02)
    assert vad_none.using_onnx is False

    missing = tmp_path / "does_not_exist.onnx"
    vad_missing = VoiceActivityDetector(model_path=missing, fallback_rms=0.02)
    assert vad_missing.using_onnx is False

    loud = np.full(512, 0.05, dtype=np.float32)
    quiet = np.full(512, 0.005, dtype=np.float32)
    empty = np.array([], dtype=np.float32)

    detected, level = vad_missing.is_speech(loud)
    assert detected is True
    assert level == pytest.approx(0.05)

    detected, level = vad_missing.is_speech(quiet)
    assert detected is False
    assert level == pytest.approx(0.005)

    # Explicit rms_threshold overrides fallback_rms
    detected, level = vad_missing.is_speech(loud, rms_threshold=0.1)
    assert detected is False
    assert level == pytest.approx(0.05)

    assert vad_missing.is_speech(empty) == (False, 0.0)


def test_vad_degrades_cleanly_on_session_load_failure(tmp_path: Path) -> None:
    model_file = tmp_path / "broken.onnx"
    model_file.write_bytes(b"not a real onnx")

    def failing_factory(_path: str):
        raise RuntimeError("corrupt model")

    vad = VoiceActivityDetector(
        model_path=model_file,
        fallback_rms=0.012,
        session_factory=failing_factory,
    )
    assert vad.using_onnx is False
    detected, level = vad.is_speech(np.full(512, 0.05, dtype=np.float32))
    assert detected is True
    assert level == pytest.approx(0.05)


def test_vad_onnx_v5_inference_state_and_reset() -> None:
    session = FakeV5Session(probs=[0.2, 0.9, 0.6])
    vad = VoiceActivityDetector(
        threshold=0.5,
        sample_rate=16000,
        session_factory=lambda: session,
    )
    assert vad.using_onnx is True

    chunk = np.zeros(512, dtype=np.float32)

    # First call: state starts at zeros, prob=0.2 < 0.5
    detected, conf = vad.is_speech(chunk)
    assert detected is False
    assert conf == pytest.approx(0.2)
    assert np.all(session.calls[0]["state"] == 0.0)

    # Second call: state was updated by previous run (+1.0), prob=0.9 >= 0.5
    detected, conf = vad.is_speech(chunk)
    assert detected is True
    assert conf == pytest.approx(0.9)
    assert np.all(session.calls[1]["state"] == 1.0)

    # Reset restores hidden state to zeros
    vad.reset()
    detected, conf = vad.is_speech(chunk)
    assert detected is True
    assert conf == pytest.approx(0.6)
    assert np.all(session.calls[2]["state"] == 0.0)


def test_vad_onnx_v4_state_and_multiwindow_chunking() -> None:
    session = FakeV4Session(prob=0.75)
    vad = VoiceActivityDetector(
        threshold=0.5,
        sample_rate=8000,
        session_factory=lambda: session,
    )
    assert vad.using_onnx is True

    # 600 samples at 8000 Hz -> 256 + 256 + 88 (padded to 256) = 3 windows
    chunk = np.ones(600, dtype=np.float32) * 0.01
    detected, conf = vad.is_speech(chunk)
    assert detected is True
    assert conf == pytest.approx(0.75)
    assert len(session.calls) == 3
    assert np.all(session.calls[0]["h"] == 0.0)
    assert np.all(session.calls[1]["h"] == 0.5)
    assert np.all(session.calls[2]["h"] == 1.0)

    vad.reset()
    vad.is_speech(np.ones(256, dtype=np.float32))
    assert np.all(session.calls[3]["h"] == 0.0)
    assert np.all(session.calls[3]["c"] == 0.0)
