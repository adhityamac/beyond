"""Shared normalization helpers for Ollama SDK list, show, and ps responses."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "RunningModel",
    "extract_capabilities",
    "extract_model_names",
    "extract_running_models",
    "has_model",
]


@dataclass(frozen=True, slots=True)
class RunningModel:
    """Normalized entry from an ``ollama.ps()`` response."""

    model: str
    size: int
    size_vram: int


def _field(obj: Any, name: str, default: Any = None) -> Any:
    """Read *name* from either a mapping or an object attribute."""
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def extract_model_names(listed: Any) -> list[str]:
    """Extract model name strings from an ``ollama.list()`` response or mock."""
    if isinstance(listed, Mapping):
        models = listed.get("models") or []
    else:
        models = getattr(listed, "models", None)
        if models is None:
            models = listed or []
    names: list[str] = []
    for item in models:
        if isinstance(item, str):
            names.append(item)
        else:
            name = _field(item, "model", None)
            if name is not None:
                names.append(str(name))
    return names


def has_model(names: Iterable[str], target: str) -> bool:
    """Return True if *target* (or ``<target>:latest``) is present in *names*."""
    want = target.strip()
    if not want:
        return False
    name_set = set(names)
    return want in name_set or f"{want}:latest" in name_set


def extract_capabilities(info: Any) -> list[str]:
    """Extract capability strings from an ``ollama.show()`` response or mock."""
    raw_caps = _field(info, "capabilities", None)
    return [str(c) for c in (raw_caps or [])]


def extract_running_models(ps: Any) -> list[RunningModel]:
    """Normalize loaded model entries from an ``ollama.ps()`` response or mock."""
    if isinstance(ps, Mapping):
        models = ps.get("models") or []
    else:
        models = getattr(ps, "models", None)
        if models is None:
            models = ps if isinstance(ps, (list, tuple)) else []
    result: list[RunningModel] = []
    for item in models:
        name = str(_field(item, "model", "model") or "model")
        size = int(_field(item, "size", 0) or 0)
        vram = int(_field(item, "size_vram", 0) or 0)
        result.append(RunningModel(model=name, size=size, size_vram=vram))
    return result
