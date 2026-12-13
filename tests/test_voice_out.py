"""Unit tests for beyond.voice_out."""

from __future__ import annotations

import asyncio
import base64
import io
import subprocess
import threading
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from beyond import voice_out
from beyond.voice_out import Speaker, synthesize_sapi


def _make_wav_bytes(
    samples: np.ndarray,
    sample_rate: int = 16000,
    nchannels: int = 1,
    sampwidth: int = 2,
) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(nchannels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def test_synthesize_sapi_parses_mono_16bit_wav(monkeypatch: pytest.MonkeyPatch) -> None:
    expected = np.array([0, 1000, -1000, 2000], dtype=np.int16)
    wav_b64 = base64.b64encode(_make_wav_bytes(expected, sample_rate=22050)).decode("ascii")
    captured_env: dict[str, str] = {}

    def fake_run(cmd, capture_output=True, text=True, timeout=None, env=None):
        captured_env.update(env or {})
        return SimpleNamespace(returncode=0, stdout=wav_b64, stderr="")

    monkeypatch.setattr(voice_out.subprocess, "run", fake_run)
    payload = 'hello "; $(calc.exe)'
    result = synthesize_sapi(payload)

    assert result is not None
    arr, sr = result
    assert sr == 22050
    assert arr.dtype == np.int16
    assert np.array_equal(arr, expected)
    decoded_env = base64.b64decode(captured_env["BEYOND_TTS_TEXT_B64"]).decode("utf-8")
    assert decoded_env == payload


def test_synthesize_sapi_stereo_and_8bit_and_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    # Empty / URL-only text skips PowerShell
    called = False

    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("subprocess.run should not be called")

    monkeypatch.setattr(voice_out.subprocess, "run", fail_if_called)
    assert synthesize_sapi("   https://example.com   ") is None
    assert not called

    # Stereo 16-bit downmixes to left channel
    stereo = np.array([100, 200, -300, -400], dtype=np.int16)
    stereo_b64 = base64.b64encode(_make_wav_bytes(stereo, sample_rate=16000, nchannels=2)).decode("ascii")
    monkeypatch.setattr(
        voice_out.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout=stereo_b64, stderr=""),
    )
    res = synthesize_sapi("stereo test")
    assert res is not None
    assert np.array_equal(res[0], np.array([100, -300], dtype=np.int16))

    # 8-bit PCM converts to int16
    pcm8 = np.array([128, 255, 0], dtype=np.uint8)
    pcm8_b64 = base64.b64encode(_make_wav_bytes(pcm8, sample_rate=8000, sampwidth=1)).decode("ascii")
    monkeypatch.setattr(
        voice_out.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout=pcm8_b64, stderr=""),
    )
    res8 = synthesize_sapi("eight bit")
    assert res8 is not None
    assert res8[0].dtype == np.int16
    assert res8[1] == 8000

    # Non-zero exit code returns None
    monkeypatch.setattr(
        voice_out.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=1, stdout="", stderr="boom"),
    )
    assert synthesize_sapi("fail test") is None

    # Subprocess exception returns None
    def raise_err(*a, **kw):
        raise subprocess.TimeoutExpired(cmd="powershell", timeout=15)

    monkeypatch.setattr(voice_out.subprocess, "run", raise_err)
    assert synthesize_sapi("timeout test") is None


def test_speaker_uses_persistent_event_loop_and_miniaudio(monkeypatch: pytest.MonkeyPatch) -> None:
    observed_loops: list[asyncio.AbstractEventLoop] = []
    observed_threads: list[int] = []

    class FakeCommunicate:
        def __init__(self, text: str, voice: str, rate: str = "+0%") -> None:
            self.text = text
            self.voice = voice
            self.rate = rate

        async def stream(self):
            observed_loops.append(asyncio.get_running_loop())
            observed_threads.append(threading.get_ident())
            yield {"type": "WordBoundary", "data": b""}
            yield {"type": "audio", "data": f"mp3:{self.text}".encode("utf-8")}

    def fake_decode(data: bytes, output_format, nchannels: int, sample_rate: int):
        assert nchannels == 1
        assert sample_rate == 24000
        pcm = np.array([10, 20, 30], dtype=np.int16)
        return SimpleNamespace(samples=pcm.tobytes(), sample_rate=24000)

    def forbid_asyncio_run(*args, **kwargs):
        raise AssertionError("asyncio.run must not be called per sentence")

    monkeypatch.setattr(voice_out.edge_tts, "Communicate", FakeCommunicate)
    monkeypatch.setattr(voice_out.miniaudio, "decode", fake_decode)
    monkeypatch.setattr(voice_out.asyncio, "run", forbid_asyncio_run)

    played: list[tuple[np.ndarray, int]] = []
    with Speaker(
        play_fn=lambda audio, sr: played.append((audio, sr)),
        stop_fn=lambda: None,
    ) as speaker:
        speaker.say("First sentence.")
        speaker.say("Second sentence.")
        assert speaker.wait_idle(timeout=3.0)

    assert len(played) == 2
    assert len(observed_loops) == 2
    assert observed_loops[0] is observed_loops[1]
    assert observed_threads[0] == observed_threads[1]
    assert observed_threads[0] != threading.get_ident()


def test_speaker_falls_back_to_sapi_when_edge_tts_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    class FailingCommunicate:
        def __init__(self, text: str, voice: str, rate: str = "+0%") -> None:
            pass

        async def stream(self):
            raise ConnectionError("no internet")
            yield  # pragma: no cover

    fallback_audio = np.array([111, -222, 333], dtype=np.int16)
    sapi_calls: list[str] = []

    def fake_sapi(text: str):
        sapi_calls.append(text)
        return fallback_audio, 22050

    monkeypatch.setattr(voice_out.edge_tts, "Communicate", FailingCommunicate)
    monkeypatch.setattr(voice_out, "synthesize_sapi", fake_sapi)

    played: list[tuple[np.ndarray, int]] = []
    with Speaker(
        play_fn=lambda audio, sr: played.append((audio, sr)),
        stop_fn=lambda: None,
    ) as speaker:
        speaker.say("Hello **offline** world!")
        assert speaker.wait_idle(timeout=3.0)

    assert sapi_calls == ["Hello offline world!"]
    assert len(played) == 1
    assert np.array_equal(played[0][0], fallback_audio)
    assert played[0][1] == 22050


def test_speaker_generation_interruption_skips_stale_items_and_recovers() -> None:
    synth_entered = threading.Event()
    release_first_synth = threading.Event()
    synthed: list[str] = []
    played: list[str] = []
    stop_calls = 0

    def fake_synth(text: str):
        synthed.append(text)
        if text == "one":
            synth_entered.set()
            release_first_synth.wait(timeout=3.0)
        return np.array([1, 2], dtype=np.int16), 24000

    def fake_play(audio: np.ndarray, sr: int) -> None:
        played.append(f"played:{sr}:{len(audio)}")

    def fake_stop() -> None:
        nonlocal stop_calls
        stop_calls += 1

    with Speaker(synth_fn=fake_synth, play_fn=fake_play, stop_fn=fake_stop) as speaker:
        gen0 = speaker.say("one")
        assert synth_entered.wait(timeout=2.0)

        # Queued in _text_q under gen0 while "one" is synthesizing
        assert speaker.say("two") == gen0
        assert not speaker.is_interrupted(gen0)

        # Interrupt advances generation and calls stop_fn
        speaker.interrupt()
        assert stop_calls == 1
        assert speaker.is_interrupted(gen0)
        gen1 = speaker.current_generation()
        assert gen1 == gen0 + 1
        assert not speaker.is_interrupted(gen1)

        # Subsequent say() before wait_idle() gets gen1 and must NOT be dropped
        assert speaker.say("three") == gen1
        release_first_synth.set()
        assert speaker.wait_idle(timeout=3.0)

    # "two" was skipped in _synth_loop; "one" finished synth but was skipped before _audio_q; "three" played
    assert synthed == ["one", "three"]
    assert played == ["played:24000:2"]


def test_speaker_interrupt_skips_stale_item_in_audio_queue() -> None:
    play_started = threading.Event()
    release_first_play = threading.Event()
    second_synthed = threading.Event()
    played_vals: list[int] = []

    def fake_synth(text: str):
        val = int(text)
        if val == 2:
            second_synthed.set()
        return np.array([val], dtype=np.int16), 24000

    def fake_play(audio: np.ndarray, sr: int) -> None:
        val = int(audio[0])
        played_vals.append(val)
        if val == 1:
            play_started.set()
            release_first_play.wait(timeout=3.0)

    with Speaker(synth_fn=fake_synth, play_fn=fake_play, stop_fn=lambda: None) as speaker:
        speaker.say("1")
        assert play_started.wait(timeout=2.0)

        speaker.say("2")
        assert second_synthed.wait(timeout=2.0)
        # Allow synth loop a brief moment to put ("2") into _audio_q
        threading.Event().wait(0.05)

        speaker.interrupt()
        speaker.say("3")
        release_first_play.set()
        assert speaker.wait_idle(timeout=3.0)

    assert played_vals == [1, 3]


def test_speaker_wait_idle_timeout() -> None:
    block = threading.Event()

    def slow_synth(text: str):
        block.wait(timeout=3.0)
        return None

    with Speaker(synth_fn=slow_synth, play_fn=lambda a, sr: None, stop_fn=lambda: None) as speaker:
        speaker.say("waiting")
        assert speaker.wait_idle(timeout=0.05) is False
        block.set()
        assert speaker.wait_idle(timeout=2.0) is True


def test_speaker_midflight_edge_tts_interrupt_does_not_fallback_to_sapi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = threading.Event()
    sapi_called = False

    class SlowCommunicate:
        def __init__(self, text: str, voice: str, rate: str = "+0%") -> None:
            pass

        async def stream(self):
            started.set()
            await asyncio.sleep(5.0)
            yield {"type": "audio", "data": b"late"}  # pragma: no cover

    def fake_sapi(text: str):
        nonlocal sapi_called
        sapi_called = True
        return None

    monkeypatch.setattr(voice_out.edge_tts, "Communicate", SlowCommunicate)
    monkeypatch.setattr(voice_out, "synthesize_sapi", fake_sapi)

    speaker = Speaker(play_fn=lambda a, sr: None, stop_fn=lambda: None)
    try:
        speaker.say("interrupt during network stream")
        assert started.wait(timeout=2.0)
        speaker.interrupt()
        assert speaker.wait_idle(timeout=2.0)
    finally:
        speaker.close()

    assert not sapi_called
    assert not speaker._synth_thread.is_alive()
    assert not speaker._play_thread.is_alive()
    assert not speaker._loop_thread.is_alive()
