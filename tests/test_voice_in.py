"""Unit tests for beyond.voice_in."""

from __future__ import annotations

import queue
from types import SimpleNamespace

import numpy as np
import pytest

from beyond import voice_in
from beyond.vad import VoiceActivityDetector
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
    assert calls == [
        {
            "vad_filter": True,
            "beam_size": 3,
            "condition_on_previous_text": False,
            "no_speech_threshold": 0.6,
            "language": "en",
        }
    ]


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


def test_collect_until_silence_uses_vad() -> None:
    class StubVAD:
        def __init__(self) -> None:
            self.reset_calls = 0
            self.decisions = iter([True, True, False, False])

        def reset(self) -> None:
            self.reset_calls += 1

        def is_speech(self, chunk: np.ndarray, rms_threshold: float | None = None) -> tuple[bool, float]:
            val = next(self.decisions, False)
            return val, (0.9 if val else 0.1)

    q: queue.Queue[np.ndarray] = queue.Queue()
    # Low-RMS blocks that RMS alone would reject, but StubVAD marks first two as speech
    low = np.full(1600, 0.0001, dtype=np.float32)
    for _ in range(4):
        q.put(low)

    vad = StubVAD()
    audio = collect_until_silence(q, speech_rms=0.5, silence_blocks=2, vad=vad)  # type: ignore[arg-type]
    assert vad.reset_calls == 1
    assert audio is not None
    assert len(audio) == 4 * 1600


def test_speech_input_accepts_vad_options(tmp_path) -> None:
    custom_vad = VoiceActivityDetector(threshold=0.7)
    si_custom = SpeechInput(vad=custom_vad)
    assert si_custom.vad is custom_vad

    missing_model = tmp_path / "missing_silero.onnx"
    si_path = SpeechInput(vad_model_path=missing_model, vad_threshold=0.65)
    assert si_path.vad.model_path == missing_model
    assert si_path.vad.threshold == pytest.approx(0.65)
    assert si_path.vad.using_onnx is False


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
    states: list[str] = []

    class FakeStream:
        def __init__(self, **kw):
            self.cb = kw["callback"]

        def __enter__(self):
            # 10 loud blocks in ring (triggers wake check), followed by 2 trailing loud + 12 quiet
            for _ in range(10):
                self.cb(loud, 1600, None, None)
            return self

        def __exit__(self, *args):
            return False

    def fake_transcribe(model, audio, **kw):
        # Simulate ongoing speech arriving in q while wake_model runs
        stream_ref[0].cb(loud, 1600, None, None)
        for _ in range(12):
            stream_ref[0].cb(quiet, 1600, None, None)
        return "Hey Beyond"

    stream_ref: list[FakeStream] = []

    def make_stream(**kw):
        s = FakeStream(**kw)
        stream_ref.append(s)
        return s

    beep_calls: list[int] = []
    monkeypatch.setattr(voice_in.sd, "InputStream", make_stream)
    monkeypatch.setattr(voice_in.keyboard, "is_pressed", lambda key: False)
    monkeypatch.setattr(voice_in, "beep", lambda sr=16000: beep_calls.append(sr))
    monkeypatch.setattr(voice_in, "transcribe", fake_transcribe)

    si = SpeechInput(
        wake_word="beyond",
        wake_enabled=True,
        speech_rms=0.05,
        wake_model=object(),
        on_state=states.append,
    )
    audio, trigger = si.listen_once()
    assert trigger == "wake"
    assert audio is not None
    # 10 ring blocks + 1 queued loud + 12 quiet blocks = 23 blocks preserved (nothing drained/discarded)
    assert len(audio) == 23 * 1600
    assert beep_calls == []
    assert states == ["listening", "idle"]


def test_speech_input_on_state_exception_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_cb(state: str) -> None:
        raise RuntimeError("UI closed")

    def broken_stream(**kw):
        raise OSError("no mic")

    monkeypatch.setattr(voice_in.sd, "InputStream", broken_stream)
    si = SpeechInput(speech_rms=0.05, wake_enabled=False, on_state=broken_cb)
    with pytest.raises(RuntimeError, match="Failed to open audio input device"):
        si.listen_once()


def test_speech_input_listen_text_one_breath_and_followup(monkeypatch: pytest.MonkeyPatch) -> None:
    loud = np.full((1600, 1), 0.2, dtype=np.float32)
    quiet = np.full((1600, 1), 0.001, dtype=np.float32)
    beep_calls: list[int] = []
    states: list[str] = []

    monkeypatch.setattr(voice_in, "beep", lambda sr=16000: beep_calls.append(sr))

    # 1. One-breath "Hey Beyond, open notepad" -> no beep, prefix stripped
    fake_stt_one_breath = SimpleNamespace(
        transcribe=lambda audio, **kw: ([SimpleNamespace(text="Hey Beyond, open notepad")], None)
    )
    si = SpeechInput(
        stt_model=fake_stt_one_breath,
        wake_word="beyond",
        speech_rms=0.05,
        on_state=states.append,
    )
    monkeypatch.setattr(si, "listen_once", lambda: (np.ones(16000, dtype=np.float32), "wake"))
    assert si.listen_text() == "open notepad"
    assert beep_calls == []

    # 2. Wake word only ("Beyond.") -> calls beep(), collects follow-up audio, transcribes command
    class FollowupStream:
        def __init__(self, **kw):
            self.cb = kw["callback"]

        def __enter__(self):
            self.cb(loud, 1600, None, None)
            self.cb(loud, 1600, None, None)
            for _ in range(12):
                self.cb(quiet, 1600, None, None)
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(voice_in.sd, "InputStream", lambda **kw: FollowupStream(**kw))
    transcripts = iter(["Beyond.", "check the weather"])
    fake_stt_followup = SimpleNamespace(
        transcribe=lambda audio, **kw: ([SimpleNamespace(text=next(transcripts))], None)
    )
    si_followup = SpeechInput(
        stt_model=fake_stt_followup,
        wake_word="beyond",
        speech_rms=0.05,
        on_state=states.append,
    )
    monkeypatch.setattr(si_followup, "listen_once", lambda: (np.ones(16000, dtype=np.float32), "wake"))
    assert si_followup.listen_text() == "check the weather"
    assert len(beep_calls) == 1
    assert states == ["listening", "idle"]

    # 3. Wake word only with no follow-up speech -> returns "" instead of "beyond"
    class EmptyFollowupStream:
        def __init__(self, **kw):
            self.cb = kw["callback"]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(voice_in.sd, "InputStream", lambda **kw: EmptyFollowupStream(**kw))
    monkeypatch.setattr(
        voice_in,
        "collect_until_silence",
        lambda q, speech_rms, **kw: None,
    )
    fake_stt_empty = SimpleNamespace(
        transcribe=lambda audio, **kw: ([SimpleNamespace(text="Beyond")], None)
    )
    si_empty = SpeechInput(stt_model=fake_stt_empty, wake_word="beyond", speech_rms=0.05)
    monkeypatch.setattr(si_empty, "listen_once", lambda: (np.ones(16000, dtype=np.float32), "wake"))
    assert si_empty.listen_text() == ""
    assert len(beep_calls) == 2


def test_speech_input_accepts_injected_stt_port(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[object, str]] = []

    class FakeSTT:
        def transcribe(self, audio, *, language: str = "en") -> str:
            calls.append((audio, language))
            return "Hey Beyond, check calendar"

    si = SpeechInput(stt=FakeSTT(), wake_word="beyond", speech_rms=0.05)
    monkeypatch.setattr(si, "listen_once", lambda: (np.ones(16000, dtype=np.float32), "wake"))
    assert si.listen_text() == "check calendar"
    assert len(calls) == 1
    assert calls[0][1] == "en"


def test_barge_in_gate_guard_window_echo_and_elevated_threshold() -> None:
    from beyond.voice_barge import BargeInGate

    now = [10.0]
    barge_calls: list[str] = []
    interrupt_calls: list[str] = []

    class FakeSpeaker:
        def interrupt(self) -> None:
            interrupt_calls.append("interrupted")

    class FakeONNXVad:
        using_onnx = True
        fallback_rms = 0.012

        def __init__(self) -> None:
            self.reset_calls = 0

        def reset(self) -> None:
            self.reset_calls += 1

        def is_speech(self, chunk: np.ndarray, rms_threshold: float | None = None) -> tuple[bool, float]:
            level = float(np.sqrt(np.mean(np.square(chunk))))
            # Map amplitude to confidence: 0.05 -> 0.65 (below 0.85), 0.2 -> 0.92 (above 0.85)
            conf = 0.92 if level >= 0.15 else (0.65 if level >= 0.04 else 0.1)
            return conf >= 0.5, conf

    # AEC subtracts simulated 0.10 TTS echo, leaving user speech intact
    def fake_aec(chunk: np.ndarray) -> np.ndarray:
        return chunk - 0.10

    gate = BargeInGate(
        FakeONNXVad(),  # type: ignore[arg-type]
        aec=fake_aec,
        on_barge_in=lambda: barge_calls.append("barge"),
        speaker=FakeSpeaker(),
        vad_threshold=0.85,
        guard_window_s=0.35,
        min_speech_blocks=2,
        clock=lambda: now[0],
    )

    user_speech = np.full(1600, 0.30, dtype=np.float32)  # after AEC: 0.20 -> conf 0.92
    tts_echo = np.full(1600, 0.10, dtype=np.float32)     # after AEC: 0.00 -> conf 0.10
    moderate = np.full(1600, 0.15, dtype=np.float32)     # after AEC: 0.05 -> conf 0.65

    # Not speaking -> inactive
    assert gate.process_block(user_speech) is False

    # Start speaking -> inside 0.35s guard window, user speech is ignored
    gate.notify_tts_start()
    now[0] = 10.20
    assert gate.process_block(user_speech) is False
    assert barge_calls == []

    # After guard window: simulated TTS echo does not self-interrupt
    now[0] = 10.50
    for _ in range(5):
        assert gate.process_block(tts_echo) is False

    # Moderate confidence (0.65 < 0.85 elevated threshold) does not trigger
    for _ in range(3):
        assert gate.process_block(moderate) is False

    # Verified speech >= 0.85 requires min_speech_blocks=2 consecutive blocks
    assert gate.process_block(user_speech) is False
    assert gate.process_block(user_speech) is True
    assert barge_calls == ["barge"]
    assert interrupt_calls == ["interrupted"]


def test_barge_in_falls_back_when_aec_unavailable() -> None:
    from beyond.voice_barge import BargeInGate

    gate = BargeInGate(VoiceActivityDetector(threshold=0.5), aec=None, require_aec=True)
    gate.notify_tts_start()
    assert gate.is_active() is False
    loud = np.full(1600, 0.5, dtype=np.float32)
    assert gate.process_block(loud) is False


def test_speech_input_listen_once_triggers_barge_in_during_speaking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loud = np.full((1600, 1), 0.4, dtype=np.float32)
    barge_calls: list[str] = []

    class FakeStream:
        def __init__(self, **kw):
            self.cb = kw["callback"]

        def __enter__(self):
            self.cb(loud, 1600, None, None)
            self.cb(loud, 1600, None, None)
            return self

        def __exit__(self, *args):
            return False

    stream_ref: list[FakeStream] = []

    def make_stream(**kw):
        s = FakeStream(**kw)
        stream_ref.append(s)
        return s

    press_states = iter([False, False, True, True, False])

    def fake_is_pressed(key: str) -> bool:
        val = next(press_states, False)
        if val and stream_ref:
            stream_ref[0].cb(loud, 1600, None, None)
        return val

    monkeypatch.setattr(voice_in.sd, "InputStream", make_stream)
    monkeypatch.setattr(voice_in.keyboard, "is_pressed", fake_is_pressed)
    monkeypatch.setattr(voice_in, "beep", lambda sr=16000: None)

    si = SpeechInput(
        wake_enabled=False,
        speech_rms=0.05,
        aec=lambda chunk: chunk,
        barge_in_guard_s=0.0,
        barge_in_min_blocks=2,
        on_barge_in=lambda: barge_calls.append("barge"),
    )
    si.set_speaking(True)
    audio, trigger = si.listen_once()
    assert trigger == "hotkey"
    assert audio is not None
    assert barge_calls == ["barge"]


def test_partial_emitter_throttles_deduplicates_and_publishes_events() -> None:
    from beyond.core.events import EventBus, TurnToken
    from beyond.voice_partial import PartialEmitter

    now = [1.0]
    partials: list[str] = []
    tokens: list[TurnToken] = []
    bus = EventBus()
    bus.subscribe(TurnToken, tokens.append)

    responses = iter(["open", "open", "open note"])
    emitter = PartialEmitter(
        lambda _audio: next(responses),
        on_partial=partials.append,
        bus=bus,
        interval_s=0.5,
        min_samples=3200,
        clock=lambda: now[0],
    )

    short_blk = np.ones(1600, dtype=np.float32)
    # Too short (< 3200 samples)
    assert emitter.maybe_emit([short_blk]) is None

    # First valid emission at t=1.0
    assert emitter.maybe_emit([short_blk, short_blk]) == "open"
    assert partials == ["open"]

    # Within throttle interval -> skipped
    now[0] = 1.2
    assert emitter.maybe_emit([short_blk, short_blk]) is None

    # Same text at t=1.6 -> deduplicated
    now[0] = 1.6
    assert emitter.maybe_emit([short_blk, short_blk]) is None

    # New text at t=2.2 -> emitted
    now[0] = 2.2
    assert emitter.maybe_emit([short_blk, short_blk, short_blk]) == "open note"
    emitter.emit_final("open notepad")

    assert partials == ["open", "open note"]
    assert [(t.text, t.role, t.done) for t in tokens] == [
        ("open", "user", False),
        ("open note", "user", False),
        ("open notepad", "user", True),
    ]


def test_speech_input_emits_partial_previews_and_retains_final_vad_transcribe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from beyond.core.events import EventBus, TurnToken

    loud = np.full((3200, 1), 0.3, dtype=np.float32)
    partials: list[str] = []
    tokens: list[TurnToken] = []
    bus = EventBus()
    bus.subscribe(TurnToken, tokens.append)

    transcribe_calls: list[dict] = []

    class FakeSTTModel:
        def transcribe(self, audio, **kw):
            transcribe_calls.append(kw)
            text = "check" if kw.get("beam_size") == 1 else "check the weather"
            return [SimpleNamespace(text=text)], None

    class FakeStream:
        def __init__(self, **kw):
            self.cb = kw["callback"]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    stream_ref: list[FakeStream] = []

    def make_stream(**kw):
        s = FakeStream(**kw)
        stream_ref.append(s)
        return s

    press_states = iter([True, True, True, False])

    def fake_is_pressed(key: str) -> bool:
        val = next(press_states, False)
        if val and stream_ref:
            stream_ref[0].cb(loud, 3200, None, None)
        return val

    monkeypatch.setattr(voice_in.sd, "InputStream", make_stream)
    monkeypatch.setattr(voice_in.keyboard, "is_pressed", fake_is_pressed)
    monkeypatch.setattr(voice_in, "beep", lambda sr=16000: None)

    si = SpeechInput(
        stt_model=FakeSTTModel(),
        wake_enabled=False,
        speech_rms=0.05,
        on_partial=partials.append,
        bus=bus,
        partial_interval_s=0.0,
    )
    final_text = si.listen_text()
    assert final_text == "check the weather"
    assert partials == ["check"]
    assert any(c.get("beam_size") == 3 and c.get("vad_filter") is True for c in transcribe_calls)
    assert tokens[-1].text == "check the weather"
    assert tokens[-1].done is True
