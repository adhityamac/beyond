"""Ollama embedding adapter implementing ``beyond.ports.Embedder``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import ollama


class OllamaEmbedderAdapter:
    """Thin ``beyond.ports.Embedder`` adapter backed by ``ollama.Client.embed``."""

    def __init__(
        self,
        model: str = "qwen3-embedding:0.6b",
        timeout_s: float = 5.0,
        embed_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.model = model
        self.timeout_s = timeout_s
        self.embed_fn = embed_fn

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Compute embedding vectors for ``texts`` via Ollama."""
        if not texts:
            return []
        fn = self.embed_fn or ollama.Client(timeout=self.timeout_s).embed
        response = fn(
            model=self.model,
            input=texts,
            keep_alive="1m",
            options={"num_gpu": 0},
        )
        raw_embeddings = (
            response.get("embeddings")
            if isinstance(response, dict)
            else getattr(response, "embeddings", None)
        )
        if raw_embeddings is None:
            raise ValueError("Ollama embed response missing 'embeddings'.")
        return [[float(x) for x in vec] for vec in raw_embeddings]
