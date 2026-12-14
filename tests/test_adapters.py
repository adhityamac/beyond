"""Unit tests for ``beyond.adapters`` implementing ``beyond.ports``."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import ollama
import pytest

from beyond.adapters import (
    EdgeTTSAdapter,
    KokoroTTSAdapter,
    OllamaEmbedderAdapter,
    OllamaLLMAdapter,
    WhisperSTTAdapter,
)
from beyond.adapters.tts_adapters import SapiTTSAdapter
from beyond.core.types import Audio, LLMChunk, Message, ToolCall, ToolSpec
from beyond.ports import Embedder, LLM, STT, TTS


def test_adapters_satisfy_port_protocols() -> None:
    assert isinstance(OllamaLLMAdapter(model="qwen3.5:9b"), LLM)
    assert isinstance(WhisperSTTAdapter(model=MagicMock()), STT)
    assert isinstance(KokoroTTSAdapter(), TTS)
    assert isinstance(EdgeTTSAdapter(), TTS)
    assert isinstance(SapiTTSAdapter(), TTS)
    assert isinstance(OllamaEmbedderAdapter(), Embedder)


class TestOllamaLLMAdapter:
    def test_stream_serializes_messages_tools_and_yields_chunks(self) -> None:
        captured: dict[str, object] = {}

        def fake_chat(**kwargs: object):
            captured.update(kwargs)
            return iter(
                [
                    {"message": {"content": "Hello "}, "done": False},
                    {
                        "message": {
                            "content": "world",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "function": {"name": "get_time", "arguments": {"tz": "UTC"}},
                                }
                            ],
                        },
                        "done": True,
                    },
                ]
            )

        adapter = OllamaLLMAdapter(model="qwen3.5:9b", num_ctx=4096, keep_alive="10m", chat_fn=fake_chat)
        msgs = [
            Message(role="user", content="Hi"),
            Message(
                role="assistant",
                content="",
                tool_calls=(ToolCall(name="get_time", arguments={"tz": "UTC"}, call_id="call_1"),),
            ),
            Message(role="tool", content="12:00", tool_name="get_time"),
        ]
        tools = [ToolSpec(name="get_time", description="Get current time", tier="safe", group="clock")]

        chunks = list(adapter.stream(msgs, tools=tools, think=False))

        assert captured["model"] == "qwen3.5:9b"
        assert captured["stream"] is True
        assert captured["keep_alive"] == "10m"
        assert captured["options"] == {"num_ctx": 4096, "temperature": 0.7}
        assert captured["think"] is False
        assert len(captured["messages"]) == 3  # type: ignore[arg-type]
        assert captured["messages"][2]["tool_name"] == "get_time"  # type: ignore[index]
        assert captured["tools"][0]["function"]["name"] == "get_time"  # type: ignore[index]

        assert chunks == [
            LLMChunk(content="Hello ", tool_calls=(), done=False),
            LLMChunk(
                content="world",
                tool_calls=(ToolCall(name="get_time", arguments={"tz": "UTC"}, call_id="call_1"),),
                done=True,
            ),
        ]

    def test_stream_retries_without_think_on_response_error(self) -> None:
        calls: list[dict[str, object]] = []

        def fake_chat(**kwargs: object):
            calls.append(dict(kwargs))
            if "think" in kwargs:
                raise ollama.ResponseError("think parameter is not supported")
            return iter([{"message": {"content": "ok"}, "done": True}])

        adapter = OllamaLLMAdapter(model="legacy-model", chat_fn=fake_chat)
        chunks = list(adapter.stream([Message(role="user", content="ping")], think=False))

        assert len(calls) == 2
        assert "think" in calls[0]
        assert "think" not in calls[1]
        assert chunks == [LLMChunk(content="ok", tool_calls=(), done=True)]

    def test_stream_reraises_unrelated_response_error(self) -> None:
        def fake_chat(**kwargs: object):
            raise ollama.ResponseError("model not found")

        adapter = OllamaLLMAdapter(model="missing", chat_fn=fake_chat)
        with pytest.raises(ollama.ResponseError, match="model not found"):
            list(adapter.stream([Message(role="user", content="ping")]))


class TestWhisperSTTAdapter:
    def test_transcribe_ndarray_and_audio_wrapper(self) -> None:
        model = MagicMock()
        model.transcribe.return_value = ([SimpleNamespace(text="hello beyond")], None)
        adapter = WhisperSTTAdapter(model=model, sample_rate=16000, beam=3)

        samples = np.ones(16000, dtype=np.float32)
        assert adapter.transcribe(samples, language="en") == "hello beyond"
        _, kw = model.transcribe.call_args
        assert kw["beam_size"] == 3
        assert kw["language"] == "en"

        audio = Audio(samples=samples, sample_rate=8000)
        assert adapter.transcribe(audio, language="fr") == "hello beyond"
        _, kw2 = model.transcribe.call_args
        assert kw2["language"] == "fr"

    def test_transcribe_short_audio_returns_empty(self) -> None:
        model = MagicMock()
        adapter = WhisperSTTAdapter(model=model, sample_rate=16000, beam=3)
        assert adapter.transcribe(np.zeros(100, dtype=np.float32)) == ""
        model.transcribe.assert_not_called()


class TestTTSAdapters:
    def test_kokoro_available_and_synth(self, tmp_path) -> None:
        missing = KokoroTTSAdapter(model_path=tmp_path / "missing.onnx")
        assert missing.name == "kokoro"
        assert missing.available() is False

        model_file = tmp_path / "kokoro.onnx"
        model_file.write_bytes(b"onnx")
        voices_file = tmp_path / "voices.bin"
        voices_file.write_bytes(b"voices")

        assert KokoroTTSAdapter(model_path=model_file, voices_path=tmp_path / "no.bin").available() is False

        fake_pcm = np.array([10, -10, 20], dtype=np.int16)
        synth_fn = MagicMock(return_value=(fake_pcm, 24000))
        adapter = KokoroTTSAdapter(
            model_path=model_file,
            voices_path=voices_file,
            voice="af_bella",
            speed=1.1,
            synth_fn=synth_fn,
        )
        assert adapter.available() is True

        out = adapter.synth("Hello")
        assert isinstance(out, Audio)
        assert out.sample_rate == 24000
        np.testing.assert_array_equal(out.samples, fake_pcm)
        synth_fn.assert_called_once_with(
            "Hello",
            model_path=model_file,
            voices_path=voices_file,
            voice="af_bella",
            speed=1.1,
        )

        synth_fn.return_value = None
        assert adapter.synth("") is None

    def test_edge_available_and_synth(self) -> None:
        net_offline = SimpleNamespace(online=lambda: False)
        net_online = SimpleNamespace(online=lambda: True)
        assert EdgeTTSAdapter(net=net_offline).available() is False
        assert EdgeTTSAdapter(net=net_online).available() is True
        assert EdgeTTSAdapter().available() is True

        pcm = np.array([100, -200, 300], dtype=np.int16)
        fake_decoded = SimpleNamespace(samples=pcm.tobytes(), sample_rate=24000)
        fetch_fn = MagicMock(return_value=b"fake-mp3-bytes")
        adapter = EdgeTTSAdapter(voice="en-US-AriaNeural", rate="+5%", fetch_fn=fetch_fn)
        assert adapter.name == "edge"

        with patch("beyond.adapters.tts_adapters.miniaudio.decode", return_value=fake_decoded) as dec_mock:
            out = adapter.synth("Hello **Beyond**!")

        assert isinstance(out, Audio)
        assert out.sample_rate == 24000
        np.testing.assert_array_equal(out.samples, pcm)
        fetch_fn.assert_called_once_with("Hello Beyond!")
        dec_mock.assert_called_once()

        assert adapter.synth("   ") is None
        fetch_fn.return_value = b""
        assert adapter.synth("Hello") is None

    def test_sapi_available_and_synth(self) -> None:
        pcm = np.array([5, -5, 15], dtype=np.int16)
        synth_fn = MagicMock(return_value=(pcm, 16000))
        adapter = SapiTTSAdapter(synth_fn=synth_fn)
        assert adapter.name == "sapi"
        assert adapter.available() is True

        out = adapter.synth("Hello")
        assert isinstance(out, Audio)
        assert out.sample_rate == 16000
        np.testing.assert_array_equal(out.samples, pcm)
        synth_fn.assert_called_once_with("Hello")

        synth_fn.return_value = None
        assert adapter.synth("") is None


class TestOllamaEmbedderAdapter:
    def test_embed_calls_client_with_expected_options(self) -> None:
        captured: dict[str, object] = {}

        def fake_embed(**kwargs: object):
            captured.update(kwargs)
            return SimpleNamespace(embeddings=[[0.1, 0.2], [0.3, 0.4]])

        adapter = OllamaEmbedderAdapter(
            model="qwen3-embedding:0.6b",
            timeout_s=5.0,
            embed_fn=fake_embed,
        )
        assert adapter.embed([]) == []
        assert captured == {}

        vectors = adapter.embed(["alpha", "beta"])
        assert vectors == [[0.1, 0.2], [0.3, 0.4]]
        assert captured == {
            "model": "qwen3-embedding:0.6b",
            "input": ["alpha", "beta"],
            "keep_alive": "1m",
            "options": {"num_gpu": 0},
        }

    def test_embed_accepts_dict_response(self) -> None:
        adapter = OllamaEmbedderAdapter(embed_fn=lambda **_: {"embeddings": [[1, 2]]})
        assert adapter.embed(["hi"]) == [[1.0, 2.0]]
