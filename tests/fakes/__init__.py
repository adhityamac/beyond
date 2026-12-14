"""Reusable port-compliant fakes for headless tests."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator, Sequence
from typing import Any

from beyond.core.types import Audio, LLMChunk, Message, ToolSpec

__all__ = [
    "FakeEmbedder",
    "FakeLLM",
    "FakeNet",
    "FakeSTT",
    "FakeTTS",
]


class FakeLLM:
    """Scripted streaming LLM fake implementing ``beyond.ports.LLM``."""

    def __init__(
        self,
        scripted_chunks: Sequence[LLMChunk] | Sequence[Sequence[LLMChunk]] = (),
    ) -> None:
        items = list(scripted_chunks)
        if not items:
            self._turns: list[list[LLMChunk]] = []
        elif isinstance(items[0], LLMChunk):
            self._turns = [list(items)]  # type: ignore[arg-type]
        else:
            self._turns = [list(turn) for turn in items]  # type: ignore[union-attr]
        self._turn_idx = 0
        self.calls: list[dict[str, Any]] = []

    def stream(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        *,
        think: bool = False,
    ) -> Iterator[LLMChunk]:
        """Yield scripted ``LLMChunk`` items for the current call."""
        self.calls.append(
            {
                "messages": list(messages),
                "tools": list(tools) if tools is not None else None,
                "think": think,
            }
        )
        if self._turn_idx >= len(self._turns):
            return
        turn = self._turns[self._turn_idx]
        self._turn_idx += 1
        yield from turn


class FakeSTT:
    """Scripted speech-to-text fake implementing ``beyond.ports.STT``."""

    def __init__(self, responses: str | Iterable[str] = "") -> None:
        if isinstance(responses, str):
            self._responses = [responses]
        else:
            self._responses = list(responses)
        self._idx = 0
        self.calls: list[tuple[Any, str]] = []

    def transcribe(self, audio: Any, *, language: str = "en") -> str:
        """Return the next scripted transcription string."""
        self.calls.append((audio, language))
        if self._idx >= len(self._responses):
            return ""
        text = self._responses[self._idx]
        self._idx += 1
        return text


class FakeTTS:
    """Text-to-speech fake implementing ``beyond.ports.TTS`` and capturing speech."""

    def __init__(
        self,
        *,
        name: str = "fake",
        is_available: bool = True,
        sample_rate: int = 24000,
    ) -> None:
        self.name = name
        self._available = is_available
        self.sample_rate = sample_rate
        self.spoken: list[str] = []

    def available(self) -> bool:
        """Return whether the fake synthesizer is available."""
        return self._available

    def synth(self, text: str) -> Audio | None:
        """Capture ``text`` and return an empty ``Audio`` buffer when available."""
        if not self._available:
            return None
        self.spoken.append(text)
        return Audio(samples=[], sample_rate=self.sample_rate)


class FakeEmbedder:
    """Deterministic text embedder fake implementing ``beyond.ports.Embedder``."""

    def __init__(self, dim: int = 4) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return deterministic fixed-dimension float vectors for ``texts``."""
        self.calls.append(list(texts))
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vec = [
                round(digest[i % len(digest)] / 255.0, 6)
                for i in range(self.dim)
            ]
            vectors.append(vec)
        return vectors


class FakeNet:
    """Network connectivity probe fake implementing ``beyond.ports.Net``."""

    def __init__(self, is_online: bool = True) -> None:
        self.is_online = is_online

    def online(self) -> bool:
        """Return the configured connectivity state."""
        return self.is_online
