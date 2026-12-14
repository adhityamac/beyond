"""Windows Startup folder launcher management for Beyond."""

from __future__ import annotations

import os
from pathlib import Path

__all__ = ["get_startup_dir", "install_startup", "remove_startup"]

_LAUNCHER_NAME = "Beyond.bat"
_ALT_LAUNCHER_NAME = "Beyond.vbs"


def get_startup_dir() -> Path:
    """Return the current user's Windows Startup folder path."""
    appdata = os.environ.get("APPDATA")
    base = Path(appdata) if appdata else Path.home() / "AppData" / "Roaming"
    return base / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"


def install_startup(
    python_exe: Path,
    script_path: Path,
    startup_dir: Path | None = None,
) -> Path:
    """Create a Windows Startup batch launcher invoking python_exe on script_path."""
    target_dir = Path(startup_dir) if startup_dir is not None else get_startup_dir()
    target_dir.mkdir(parents=True, exist_ok=True)

    launcher = target_dir / _LAUNCHER_NAME
    py = Path(python_exe)
    script = Path(script_path)
    content = f'@echo off\r\n"{py}" "{script}"\r\n'
    launcher.write_text(content, encoding="utf-8")
    return launcher


def remove_startup(startup_dir: Path | None = None) -> str:
    """Remove Beyond startup launcher(s) if present and return a status message."""
    target_dir = Path(startup_dir) if startup_dir is not None else get_startup_dir()
    removed: list[str] = []
    for name in (_LAUNCHER_NAME, _ALT_LAUNCHER_NAME):
        candidate = target_dir / name
        if candidate.exists():
            candidate.unlink()
            removed.append(name)

    if removed:
        return f"Removed {', '.join(removed)} from {target_dir}"
    return f"No startup launcher found in {target_dir}"
