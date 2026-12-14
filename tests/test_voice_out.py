"""Unit tests for beyond.voice_out."""

from __future__ import annotations

import asyncio
import base64
import io
import subprocess
import sys
import threading
import types
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from beyond.adapters import tts_adapters
from beyond.core.types import Audio
from beyond.voice_out import Speaker, synthesize_local_neural, synthesize_sapi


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

    monkeypatch.setattr(tts_adapters.subprocess, "run", fake_run)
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

    monkeypatch.setattr(tts_adapters.subprocess, "run", fail_if_called)
    assert synthesize_sapi("   https://example.com   ") is None
    assert not called

    # Stereo 16-bit downmixes to left channel
    stereo = np.array([100, 200, -300, -400], dtype=np.int16)
    stereo_b64 = base64.b64encode(_make_wav_bytes(stereo, sample_rate=16000, nchannels=2)).decode("ascii")
    monkeypatch.setattr(
        tts_adapters.subprocess,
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
        tts_adapters.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout=pcm8_b64, stderr=""),
    )
    res8 = synthesize_sapi("eight bit")
    assert res8 is not None
    assert res8[0].dtype == np.int16
    assert res8[1] == 8000

    # Non-zero exit code returns None
    monkeypatch.setattr(
        tts_adapters.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=1, stdout="", stderr="boom"),
    )
    assert synthesize_sapi("fail test") is None

    # Subprocess exception returns None
    def raise_err(*a, **kw):
        raise subprocess.TimeoutExpired(cmd="powershell", timeout=15)

    monkeypatch.setattr(tts_adapters.subprocess, "run", raise_err)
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

    monkeypatch.setattr(tts_adapters.edge_tts, "Communicate", FakeCommunicate)
    monkeypatch.setattr(tts_adapters.miniaudio, "decode", fake_decode)
    monkeypatch.setattr(tts_adapters.asyncio, "run", forbid_asyncio_run)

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

    monkeypatch.setattr(tts_adapters.edge_tts, "Communicate", FailingCommunicate)
    monkeypatch.setattr(tts_adapters, "synthesize_sapi", fake_sapi)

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

    monkeypatch.setattr(tts_adapters.edge_tts, "Communicate", SlowCommunicate)
    monkeypatch.setattr(tts_adapters, "synthesize_sapi", fake_sapi)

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


def test_synthesize_local_neural_unavailable_and_missing_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = tmp_path / "kokoro.onnx"
    model.write_bytes(b"fake-model")
    voices = tmp_path / "voices.bin"
    voices.write_bytes(b"fake-voices")

    # Empty / URL-only text returns None
    assert synthesize_local_neural("  https://example.com ", model_path=model) is None
    # Missing model_path or non-existent model file returns None
    assert synthesize_local_neural("hello", model_path=None) is None
    assert synthesize_local_neural("hello", model_path=tmp_path / "missing.onnx") is None
    # Non-existent voices_path returns None
    assert (
        synthesize_local_neural(
            "hello",
            model_path=model,
            voices_path=tmp_path / "missing_voices.bin",
        )
        is None
    )

    # Neither kokoro_onnx nor piper installed -> None gracefully
    monkeypatch.setitem(sys.modules, "kokoro_onnx", None)
    monkeypatch.setitem(sys.modules, "piper", None)
    monkeypatch.setitem(sys.modules, "piper.voice", None)
    assert synthesize_local_neural("hello", model_path=model, voices_path=voices) is None


def test_synthesize_local_neural_kokoro_and_piper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = tmp_path / "kokoro.onnx"
    model.write_bytes(b"fake-model")
    voices = tmp_path / "voices.bin"
    voices.write_bytes(b"fake-voices")

    captured: dict[str, object] = {}

    class FakeKokoro:
        def __init__(self, m_path: str, v_path: str | None = None) -> None:
            captured["init"] = (m_path, v_path)

        def create(self, text: str, voice: str = "af_heart", speed: float = 1.0):
            captured["create"] = (text, voice, speed)
            return np.array([-1.5, 0.0, 0.5, 1.5], dtype=np.float32), 24000

    fake_kokoro_mod = types.ModuleType("kokoro_onnx")
    fake_kokoro_mod.Kokoro = FakeKokoro  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kokoro_onnx", fake_kokoro_mod)

    res = synthesize_local_neural(
        "Hello **world**!",
        model_path=model,
        voices_path=voices,
        voice="af_bella",
        speed=1.1,
    )
    assert res is not None
    arr, sr = res
    assert sr == 24000
    assert arr.dtype == np.int16
    assert np.array_equal(arr, np.array([-32767, 0, 16383, 32767], dtype=np.int16))
    assert captured["init"] == (str(model), str(voices))
    assert captured["create"] == ("Hello world!", "af_bella", 1.1)

    # Now disable kokoro_onnx and test piper fallback
    monkeypatch.setitem(sys.modules, "kokoro_onnx", None)
    piper_pcm = np.array([100, -200, 300], dtype=np.int16)

    class FakePiperVoice:
        config = SimpleNamespace(sample_rate=22050)

        @classmethod
        def load(cls, m_path: str, config_path: str | None = None):
            captured["piper_load"] = (m_path, config_path)
            return cls()

        def synthesize_stream_raw(self, text: str):
            captured["piper_text"] = text
            yield piper_pcm[:2].tobytes()
            yield piper_pcm[2:].tobytes()

    fake_piper_pkg = types.ModuleType("piper")
    fake_piper_voice = types.ModuleType("piper.voice")
    fake_piper_voice.PiperVoice = FakePiperVoice  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "piper", fake_piper_pkg)
    monkeypatch.setitem(sys.modules, "piper.voice", fake_piper_voice)

    piper_res = synthesize_local_neural("Piper test", model_path=model)
    assert piper_res is not None
    p_arr, p_sr = piper_res
    assert p_sr == 22050
    assert p_arr.dtype == np.int16
    assert np.array_equal(p_arr, piper_pcm)
    assert captured["piper_load"] == (str(model), None)
    assert captured["piper_text"] == "Piper test"


def test_speaker_validates_tts_engine() -> None:
    with pytest.raises(ValueError, match="Invalid tts_engine"):
        Speaker(tts_engine="invalid", play_fn=lambda a, sr: None, stop_fn=lambda: None)


def test_speaker_tts_engine_modes_and_fallbacks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = tmp_path / "kokoro.onnx"
    model.write_bytes(b"m")
    voices = tmp_path / "voices.bin"
    voices.write_bytes(b"v")

    local_audio = (np.array([11, 22], dtype=np.int16), 24000)
    edge_pcm = np.array([33, 44], dtype=np.int16)
    sapi_audio = (np.array([55, 66], dtype=np.int16), 16000)

    def _run_case(
        *,
        tts_engine: str,
        local_model: Path | None,
        local_result,
        edge_succeeds: bool,
    ) -> tuple[list[str], list[tuple[np.ndarray, int]]]:
        calls: list[str] = []
        played: list[tuple[np.ndarray, int]] = []

        def fake_local(text: str, model_path=None, voices_path=None, **kwargs):
            calls.append("local")
            return local_result

        class FakeCommunicate:
            def __init__(self, text: str, voice: str, rate: str = "+0%") -> None:
                pass

            async def stream(self):
                calls.append("edge")
                if not edge_succeeds:
                    raise RuntimeError("edge offline")
                yield {"type": "audio", "data": b"mp3"}

        def fake_decode(data: bytes, output_format, nchannels: int, sample_rate: int):
            return SimpleNamespace(samples=edge_pcm.tobytes(), sample_rate=24000)

        def fake_sapi(text: str):
            calls.append("sapi")
            return sapi_audio

        monkeypatch.setattr(tts_adapters, "synthesize_local_neural", fake_local)
        monkeypatch.setattr(tts_adapters.edge_tts, "Communicate", FakeCommunicate)
        monkeypatch.setattr(tts_adapters.miniaudio, "decode", fake_decode)
        monkeypatch.setattr(tts_adapters, "synthesize_sapi", fake_sapi)

        with Speaker(
            tts_engine=tts_engine,
            local_tts_model=local_model,
            local_tts_voices=voices if local_model else None,
            play_fn=lambda a, sr: played.append((a, sr)),
            stop_fn=lambda: None,
        ) as speaker:
            speaker.say("test phrase")
            assert speaker.wait_idle(timeout=3.0)

        return calls, played

    # 1. "auto" with local model configured and succeeding -> local only
    calls, played = _run_case(
        tts_engine="auto", local_model=model, local_result=local_audio, edge_succeeds=True
    )
    assert calls == ["local"]
    assert np.array_equal(played[0][0], local_audio[0])

    # 2. "auto" with local model returning None -> falls back to edge, then sapi if edge fails
    calls, played = _run_case(
        tts_engine="auto", local_model=model, local_result=None, edge_succeeds=True
    )
    assert calls == ["local", "edge"]
    assert np.array_equal(played[0][0], edge_pcm)

    calls, played = _run_case(
        tts_engine="auto", local_model=model, local_result=None, edge_succeeds=False
    )
    assert calls == ["local", "edge", "sapi"]
    assert np.array_equal(played[0][0], sapi_audio[0])

    # 3. "auto" without local model -> skips local, tries edge -> sapi
    calls, played = _run_case(
        tts_engine="auto", local_model=None, local_result=local_audio, edge_succeeds=True
    )
    assert calls == ["edge"]
    assert np.array_equal(played[0][0], edge_pcm)

    # 4. "local" -> local -> sapi (never calls edge)
    calls, played = _run_case(
        tts_engine="local", local_model=model, local_result=local_audio, edge_succeeds=True
    )
    assert calls == ["local"]
    assert np.array_equal(played[0][0], local_audio[0])

    calls, played = _run_case(
        tts_engine="local", local_model=model, local_result=None, edge_succeeds=True
    )
    assert calls == ["local", "sapi"]
    assert np.array_equal(played[0][0], sapi_audio[0])

    # 5. "edge" -> skips local even if model configured, tries edge -> sapi
    calls, played = _run_case(
        tts_engine="edge", local_model=model, local_result=local_audio, edge_succeeds=True
    )
    assert calls == ["edge"]
    assert np.array_equal(played[0][0], edge_pcm)

    calls, played = _run_case(
        tts_engine="edge", local_model=model, local_result=local_audio, edge_succeeds=False
    )
    assert calls == ["edge", "sapi"]
    assert np.array_equal(played[0][0], sapi_audio[0])

    # 6. "sapi" -> sapi only
    calls, played = _run_case(
        tts_engine="sapi", local_model=model, local_result=local_audio, edge_succeeds=True
    )
    assert calls == ["sapi"]
    assert np.array_equal(played[0][0], sapi_audio[0])


def test_sentence_splitter_handles_abbreviations_decimals_ellipses_and_fragments() -> None:
    from beyond.voice_out import SentenceSplitter, split_sentences

    # Abbreviations & initials do not split prematurely
    sents, rem = split_sentences(
        "Dr. Smith met J. K. Rowling at 3.14 p.m. in the U.S. today. Next sentence!",
        final=True,
    )
    assert rem == ""
    assert sents == [
        "Dr. Smith met J. K. Rowling at 3.14 p.m. in the U.S. today.",
        "Next sentence!",
    ]

    # Decimals, prices, versions
    sents, _ = split_sentences("Pi is 3.14159 and v1.2.3 costs $19.99. Done!", final=True)
    assert sents == ["Pi is 3.14159 and v1.2.3 costs $19.99.", "Done!"]

    # Ellipses: lowercase continuation stays merged; uppercase starts new sentence
    sents, _ = split_sentences("Wait... let me think. Okay... Next topic!", final=True)
    assert sents == ["Wait... let me think.", "Okay...", "Next topic!"]

    # Short fragments & numbered list prefixes merge with following sentence, trailing flushes
    sents, rem = split_sentences("1. First item. Hi. How are you? Trailing", final=False)
    assert sents == ["1. First item.", "Hi. How are you?"]
    assert rem == "Trailing"

    # Incremental chunking across boundaries (mid-ellipsis, mid-decimal, trailing text)
    splitter = SentenceSplitter(min_chars=4)
    assert splitter.feed("Wait.") == []
    assert splitter.feed(".") == []
    assert splitter.feed(". let me check. Value is 3.") == ["Wait... let me check."]
    assert splitter.feed("14") == []
    assert splitter.flush() == "Value is 3.14"


def test_speaker_say_stream_incremental_order_and_backwards_compat() -> None:
    synthesized: list[str] = []
    played: list[str] = []
    first_played = threading.Event()
    allow_second_chunk = threading.Event()

    def fake_synth(text: str):
        synthesized.append(text)
        idx = len(synthesized)
        return np.array([idx], dtype=np.int16), 16000

    def fake_play(audio: np.ndarray, sr: int) -> None:
        played.append(f"#{int(audio[0])}")
        if int(audio[0]) == 1:
            first_played.set()

    def chunk_gen():
        yield "First sentence. "
        assert first_played.wait(timeout=2.0), "First sentence should play before stream ends"
        allow_second_chunk.wait(timeout=2.0)
        yield "Second sentence. "
        yield "Trailing part"

    with Speaker(synth_fn=fake_synth, play_fn=fake_play, stop_fn=lambda: None) as speaker:
        allow_second_chunk.set()
        gen = speaker.say_stream(chunk_gen())
        assert gen == 0
        assert speaker.wait_idle(timeout=3.0)
        assert synthesized == ["First sentence.", "Second sentence.", "Trailing part"]
        assert played == ["#1", "#2", "#3"]

        # Backwards-compatible Speaker.say(text)
        say_gen = speaker.say("Single call.")
        assert say_gen == 0
        assert speaker.wait_idle(timeout=2.0)
        assert synthesized[-1] == "Single call."
        assert played[-1] == "#4"


def test_speaker_say_stream_interrupt_cancels_remaining_sentences() -> None:
    synthesized: list[str] = []
    played: list[str] = []
    first_playing = threading.Event()
    release_play = threading.Event()
    unreached_chunk_yielded = False

    def fake_synth(text: str):
        synthesized.append(text)
        return np.array([len(synthesized)], dtype=np.int16), 16000

    def fake_play(audio: np.ndarray, sr: int) -> None:
        played.append(f"#{int(audio[0])}")
        if int(audio[0]) == 1:
            first_playing.set()
            release_play.wait(timeout=2.0)

    def chunk_gen():
        nonlocal unreached_chunk_yielded
        yield "First sentence. "
        assert first_playing.wait(timeout=2.0)
        yield "Second sentence. "
        unreached_chunk_yielded = True
        yield "Third sentence."

    with Speaker(synth_fn=fake_synth, play_fn=fake_play, stop_fn=lambda: None) as speaker:
        def trigger_interrupt() -> None:
            assert first_playing.wait(timeout=2.0)
            speaker.interrupt()
            release_play.set()

        t = threading.Thread(target=trigger_interrupt, daemon=True)
        t.start()
        gen = speaker.say_stream(chunk_gen())
        t.join(timeout=2.0)

        assert gen == 0
        assert speaker.current_generation() == 1
        assert speaker.wait_idle(timeout=2.0)
        assert not unreached_chunk_yielded
        assert "Third sentence." not in synthesized
        assert played == ["#1"]

        # Subsequent speech after interrupt works under new generation
        speaker.say("After interrupt.")
        assert speaker.wait_idle(timeout=2.0)
        assert synthesized[-1] == "After interrupt."
        assert played[-1] == "#2"


def test_speaker_uses_injected_tts_backends_in_order() -> None:
    calls: list[str] = []
    played: list[tuple[np.ndarray, int]] = []

    class UnavailableBackend:
        name = "unavailable"

        def available(self) -> bool:
            calls.append("unavailable.available")
            return False

        def synth(self, text: str) -> Audio | None:
            raise AssertionError("unavailable backend must not be synthesized")

    class FailingBackend:
        name = "failing"

        def available(self) -> bool:
            calls.append("failing.available")
            return True

        def synth(self, text: str) -> Audio | None:
            calls.append(f"failing.synth:{text}")
            return None

    class WorkingBackend:
        name = "working"

        def available(self) -> bool:
            calls.append("working.available")
            return True

        def synth(self, text: str) -> Audio | None:
            calls.append(f"working.synth:{text}")
            return Audio(samples=np.array([7, 8], dtype=np.int16), sample_rate=22050)

    with Speaker(
        tts_backends=[UnavailableBackend(), FailingBackend(), WorkingBackend()],
        play_fn=lambda a, sr: played.append((a, sr)),
        stop_fn=lambda: None,
    ) as speaker:
        speaker.say("Hello **world**!")
        assert speaker.wait_idle(timeout=3.0)

    assert calls == [
        "unavailable.available",
        "failing.available",
        "failing.synth:Hello world!",
        "working.available",
        "working.synth:Hello world!",
    ]
    assert len(played) == 1
    assert np.array_equal(played[0][0], np.array([7, 8], dtype=np.int16))
    assert played[0][1] == 22050
>>>>>>> b2c104f (Candidate 4: wire voice I/O through ports.TTS and ports.STT seams)
