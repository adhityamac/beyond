"""Unit tests for beyond.voice_in."""

from __future__ import annotations

import queue
from types import SimpleNamespace

import numpy as np
import pytest

from beyond import voice_in
from beyond.voice_in import (
    SpeechInput,
    beep,
    calibrate,
    collect_until_silence,
    rms,
    transcribe,
)


def test_rms_handles_empty_float_and_int16() -> None:
    assert rms(np.array([], dtype=np.float32)) == 0.0
    assert rms(np.array([0.5, -0.5], dtype=np.float32)) == pytest.approx(0.5)
    # Must not overflow int16 when squaring 30000
    assert rms(np.array([30000, -30000], dtype=np.int16)) == pytest.approx(30000.0)


def test_beep_plays_880hz_tone(monkeypatch: pytest.MonkeyPatch) -> None:
    played: list[tuple[np.ndarray, int]] = []
    waited = False

    def fake_play(arr, sr):
        played.append((arr, sr))

    def fake_wait():
        nonlocal waited
        waited = True

    monkeypatch.setattr(voice_in.sd, "play", fake_play)
    monkeypatch.setattr(voice_in.sd, "wait", fake_wait)

    beep(sample_rate=16000)

    assert waited
    assert len(played) == 1
    tone, sr = played[0]
    assert sr == 16000
    assert tone.dtype == np.float32
    assert len(tone) == int(16000 * 0.12)


def test_calibrate_configured_measured_and_error(monkeypatch: pytest.MonkeyPatch) -> None:
    # Configured threshold bypasses mic recording
    assert calibrate(configured_rms=0.045) == pytest.approx(0.045)

    # Measured ambient noise sets floor at max(0.012, rms * 3)
    quiet = np.full((16000, 1), 0.001, dtype=np.float32)
    monkeypatch.setattr(voice_in.sd, "rec", lambda *a, **kw: quiet)
    monkeypatch.setattr(voice_in.sd, "wait", lambda: None)
    assert calibrate(sample_rate=16000, configured_rms=None) == pytest.approx(0.012)

    louder = np.full((16000, 1), 0.02, dtype=np.float32)
    monkeypatch.setattr(voice_in.sd, "rec", lambda *a, **kw: louder)
    assert calibrate(sample_rate=16000, configured_rms=0.0) == pytest.approx(0.06)

    # Audio device error raises RuntimeError
    def fail_rec(*a, **kw):
        raise OSError("no mic")

    monkeypatch.setattr(voice_in.sd, "rec", fail_rec)
    with pytest.raises(RuntimeError, match="calibration failed"):
        calibrate(sample_rate=16000)


def test_transcribe_validates_duration_model_and_joins_segments() -> None:
    assert transcribe(None, None) == ""
    short = np.zeros(1000, dtype=np.float32)
    assert transcribe(None, short, sample_rate=16000) == ""

    long_audio = np.ones(16000, dtype=np.float32)
    with pytest.raises(RuntimeError, match="not loaded"):
        transcribe(None, long_audio, sample_rate=16000)

    calls: list[dict] = []

    class FakeModel:
        def transcribe(self, audio, **kw):
            calls.append(kw)
            return [SimpleNamespace(text=" hello "), SimpleNamespace(text="world ")], None

    text = transcribe(FakeModel(), long_audio, sample_rate=16000, beam=3, language="en")
    assert text == "hello world"
    assert calls == [{"vad_filter": True, "beam_size": 3, "language": "en"}]


def test_collect_until_silence_stops_after_hysteresis() -> None:
    q: queue.Queue[np.ndarray] = queue.Queue()
    loud = np.full(1600, 0.2, dtype=np.float32)
    quiet = np.full(1600, 0.001, dtype=np.float32)

    q.put(loud)
    q.put(loud)
    for _ in range(12):
        q.put(quiet)

    audio = collect_until_silence(q, speech_rms=0.05, silence_blocks=12)
    assert audio is not None
    assert len(audio) == 14 * 1600


def test_collect_until_silence_times_out_when_no_speech() -> None:
    q: queue.Queue[np.ndarray] = queue.Queue()
    quiet = np.full(1600, 0.001, dtype=np.float32)
    for _ in range(3):
        q.put(quiet)

    audio = collect_until_silence(q, speech_rms=0.05, no_speech_timeout=0.05)
    assert audio is None


def test_speech_input_load_models_and_listen_text(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[tuple[str, str, str]] = []

    def fake_whisper(size, device="cpu", compute_type="int8"):
        created.append((size, device, compute_type))
        return SimpleNamespace(size=size)

    monkeypatch.setattr(voice_in, "WhisperModel", fake_whisper)

    si = SpeechInput(stt_size="small.en", wake_enabled=True)
    si.load_models()
    assert created == [("small.en", "cpu", "int8"), ("tiny.en", "cpu", "int8")]

    created.clear()
    si_no_wake = SpeechInput(stt_size="base.en", wake_enabled=False)
    si_no_wake.load_models()
    assert created == [("base.en", "cpu", "int8")]

    # listen_text requires stt_model
    unloaded = SpeechInput()
    with pytest.raises(RuntimeError, match="STT model is not loaded"):
        unloaded.listen_text()

    # listen_text transcribes captured audio
    fake_stt = SimpleNamespace(
        transcribe=lambda audio, **kw: ([SimpleNamespace(text="open notepad")], None)
    )
    si_ready = SpeechInput(stt_model=fake_stt, wake_enabled=False, speech_rms=0.05)
    monkeypatch.setattr(si_ready, "listen_once", lambda: (np.ones(16000, dtype=np.float32), "hotkey"))
    assert si_ready.listen_text() == "open notepad"


def test_speech_input_listen_once_device_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_stream(**kw):
        raise OSError("PortAudio device unavailable")

    monkeypatch.setattr(voice_in.sd, "InputStream", broken_stream)

    si = SpeechInput(speech_rms=0.05, wake_enabled=False)
    with pytest.raises(RuntimeError, match="Failed to open audio input device"):
        si.listen_once()


def test_speech_input_listen_once_hotkey_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    blk1 = np.full((1600, 1), 0.3, dtype=np.float32)

    class FakeStream:
        def __init__(self, **kw):
            self.cb = kw["callback"]

        def __enter__(self):
            # Trigger hotkey after one loop iteration
            return self

        def __exit__(self, *args):
            return False

    press_states = iter([False, True, True, False])

    def fake_is_pressed(key: str) -> bool:
        assert key == "f9"
        val = next(press_states, False)
        if val:
            stream_ref[0].cb(blk1, 1600, None, None)
        return val

    stream_ref: list[FakeStream] = []

    def make_stream(**kw):
        s = FakeStream(**kw)
        stream_ref.append(s)
        return s

    monkeypatch.setattr(voice_in.sd, "InputStream", make_stream)
    monkeypatch.setattr(voice_in.keyboard, "is_pressed", fake_is_pressed)

    si = SpeechInput(hotkey="f9", wake_enabled=False, speech_rms=0.05)
    audio, trigger = si.listen_once()
    assert trigger == "hotkey"
    assert audio is not None
    assert len(audio) >= 1600


def test_speech_input_listen_once_wake_word_flow(monkeypatch: pytest.MonkeyPatch) -> None:
    loud = np.full((1600, 1), 0.2, dtype=np.float32)
    quiet = np.full((1600, 1), 0.001, dtype=np.float32)
    stream_ref: list[object] = []

    class FakeStream:
        def __init__(self, **kw):
            self.cb = kw["callback"]

        def __enter__(self):
            for _ in range(10):
                self.cb(loud, 1600, None, None)
            return self

        def __exit__(self, *args):
            return False

    def make_stream(**kw):
        s = FakeStream(**kw)
        stream_ref.append(s)
        return s

    def fake_beep(sample_rate: int = 16000) -> None:
        # Simulate command spoken right after beep/drain by feeding via callback
        # Wait: drain() runs right after beep(), so schedule feeder thread after drain
        pass

    orig_drain = voice_in.drain

    def drain_then_feed(q):
        orig_drain(q)
        cb = stream_ref[0].cb
        cb(loud, 1600, None, None)
        for _ in range(12):
            cb(quiet, 1600, None, None)

    fake_wake_model = SimpleNamespace(
        transcribe=lambda audio, **kw: ([SimpleNamespace(text="Hey Beyond")], None)
    )

    monkeypatch.setattr(voice_in.sd, "InputStream", make_stream)
    monkeypatch.setattr(voice_in.keyboard, "is_pressed", lambda key: False)
    monkeypatch.setattr(voice_in, "beep", fake_beep)
    monkeypatch.setattr(voice_in, "drain", drain_then_feed)

    si = SpeechInput(
        wake_word="beyond",
        wake_enabled=True,
        speech_rms=0.05,
        wake_model=fake_wake_model,
    )
    audio, trigger = si.listen_once()
    assert trigger == "wake"
    assert audio is not None
    assert len(audio) == 13 * 1600
