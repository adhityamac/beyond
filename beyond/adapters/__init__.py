"""Concrete hardware and network adapters implementing ``beyond.ports``."""

from __future__ import annotations

from beyond.adapters.embed_ollama import OllamaEmbedderAdapter
from beyond.adapters.llm_ollama import OllamaLLMAdapter
from beyond.adapters.stt_whisper import WhisperSTTAdapter
from beyond.adapters.tts_adapters import EdgeTTSAdapter, KokoroTTSAdapter

__all__ = [
    "EdgeTTSAdapter",
    "KokoroTTSAdapter",
    "OllamaEmbedderAdapter",
    "OllamaLLMAdapter",
    "WhisperSTTAdapter",
]
