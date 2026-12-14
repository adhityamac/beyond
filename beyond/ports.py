"""Frozen port protocols isolating core/services from hardware and network adapters."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Protocol, runtime_checkable

from beyond.core.types import Audio, LLMChunk, Message, ToolSpec


@runtime_checkable
class LLM(Protocol):
    """Streaming language model interface."""

    def stream(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        *,
        think: bool = False,
    ) -> Iterator[LLMChunk]: ...


@runtime_checkable
class STT(Protocol):
    """Speech-to-text transcription interface."""

    def transcribe(self, audio: Any, *, language: str = "en") -> str: ...


@runtime_checkable
class TTS(Protocol):
    """Text-to-speech synthesis interface."""

    name: str

    def available(self) -> bool: ...

    def synth(self, text: str) -> Audio | None: ...


@runtime_checkable
class Embedder(Protocol):
    """Text embedding interface."""

    def embed(self, texts: list[str]) -> list[list[float]]: ...


@runtime_checkable
class Net(Protocol):
    """Cached network connectivity probe."""

    def online(self) -> bool: ...
