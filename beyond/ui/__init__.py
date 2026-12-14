"""PySide6 Floating Overlay HUD package for Beyond."""

from __future__ import annotations

try:
    from beyond.ui.hud import BeyondHud
except Exception:  # pragma: no cover - headless/missing PySide6 fallback
    BeyondHud = None  # type: ignore[assignment,misc]

__all__ = ["BeyondHud"]
