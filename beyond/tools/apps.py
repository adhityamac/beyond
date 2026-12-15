"""Application launch, web search, and sandboxed file tools for Beyond."""

from __future__ import annotations

import os
import shlex
import subprocess
import webbrowser
from pathlib import Path
from typing import Callable, Mapping, Sequence
from urllib.parse import quote_plus

from beyond.safety import SandboxViolation, validate_path
from beyond.tools.meta import tool


def _strip_quotes(token: str) -> str:
    if len(token) >= 2 and token[0] == token[-1] and token[0] in ('"', "'"):
        return token[1:-1]
    return token


def _find_windows_app(exe_name: str) -> Path | str | None:
    """Locate common Windows GUI apps installed outside PATH."""
    key = exe_name.lower().strip()
    if key == "brave":
        for root in (
            os.environ.get("ProgramFiles", ""),
            os.environ.get("ProgramFiles(x86)", ""),
            os.environ.get("LocalAppData", ""),
        ):
            if root:
                candidate = Path(root) / "BraveSoftware" / "Brave-Browser" / "Application" / "brave.exe"
                if candidate.is_file():
                    return candidate
        return None
    if key == "spotify":
        candidates = [
            Path(os.environ.get("AppData", "")) / "Spotify" / "Spotify.exe",
            Path(os.environ.get("LocalAppData", "")) / "Microsoft" / "WindowsApps" / "Spotify.exe",
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return "spotify:"
    return None


def make_app_tools(
    apps: Mapping[str, str],
    allowed_dirs: Sequence[Path],
) -> tuple[Callable[[str], str], Callable[[str], str], Callable[[str, int], str], Callable[[str], str]]:
    """Create whitelisted app, web search, and sandboxed file tools.

    Args:
        apps: Mapping from friendly app names to whitelisted commands/executables.
        allowed_dirs: Directories that ``find_file`` and ``open_path`` are restricted to.

    Returns:
        Tuple of ``(open_app, search_web, find_file, open_path)``.
    """
    apps_map: dict[str, str] = {
        k.lower().strip(): str(v).strip()
        for k, v in apps.items()
        if str(k).strip() and str(v).strip()
    }
    resolved_dirs: tuple[Path, ...] = tuple(
        Path(d).expanduser().resolve() for d in allowed_dirs
    )

    @tool(tier=1, group="apps", timeout=10.0)
    def open_app(name: str) -> str:
        """Open a whitelisted application on this PC.

        Args:
            name: Friendly name of the app, for example notepad, calculator, chrome, or vscode.
        """
        key = (name or "").lower().strip()
        if not key:
            return f"Please specify an app name. Known apps: {', '.join(apps_map) or 'none'}."

        target = apps_map.get(key)
        if not target:
            for suffix in (" browser", " app"):
                if key.endswith(suffix):
                    target = apps_map.get(key[: -len(suffix)].strip())
                    if target:
                        break
        if not target:
            known = ", ".join(apps_map) or "none"
            return f"Unknown app {name}. Known apps: {known}."

        parts = [_strip_quotes(p) for p in shlex.split(target, posix=False)]
        parts = [p for p in parts if p]
        if not parts:
            return f"Configured command for '{name}' is empty."

        try:
            subprocess.Popen(parts, shell=False)
        except FileNotFoundError:
            if len(parts) == 1 and hasattr(os, "startfile"):
                try:
                    os.startfile(parts[0])
                except OSError as exc:
                    fallback = _find_windows_app(parts[0])
                    if isinstance(fallback, Path):
                        cmd = [str(fallback)]
                        if key == "spotify":
                            cmd.append("--force-renderer-accessibility")
                        subprocess.Popen(cmd, shell=False)
                        return f"Opened {name}."
                    if isinstance(fallback, str) and hasattr(os, "startfile"):
                        try:
                            os.startfile(fallback)
                            return f"Opened {name}."
                        except OSError:
                            pass
                    return f"Could not open {name}: {exc}"
            else:
                return f"Could not open {name}: executable '{parts[0]}' was not found."
        except OSError as exc:
            return f"Could not open {name}: {exc}"

        return f"Opened {name}."

    @tool(tier=0, group="apps", timeout=10.0)
    def search_web(query: str) -> str:
        """Search the web in the user's default browser.

        Args:
            query: Search terms to look up online.
        """
        cleaned = (query or "").strip()
        if not cleaned:
            return "Please provide a search query."
        webbrowser.open(f"https://www.google.com/search?q={quote_plus(cleaned)}")
        return f"Opened search results for {cleaned}."

    @tool(tier=0, group="files", timeout=10.0)
    def find_file(query: str, max_results: int = 5) -> str:
        """Search for files or folders by name inside allowed directories only.

        Args:
            query: Case-insensitive substring of the file or folder name to search for.
            max_results: Maximum number of matching paths to return (1 to 50).
        """
        cleaned = (query or "").strip()
        if not cleaned:
            return "Please provide a file name or search term."
        if not resolved_dirs:
            return "No allowed search directories are configured."

        limit = max(1, min(int(max_results), 50))
        needle = cleaned.lower()
        matches: list[str] = []

        for root_dir in resolved_dirs:
            if not root_dir.exists() or not root_dir.is_dir():
                continue
            for current_root, dirnames, filenames in os.walk(root_dir, followlinks=False):
                # Prune symlinked directories to avoid escaping allowed_dirs.
                dirnames[:] = [
                    d for d in dirnames
                    if not (Path(current_root) / d).is_symlink()
                ]
                for entry_name in (*filenames, *dirnames):
                    if needle not in entry_name.lower():
                        continue
                    try:
                        candidate = validate_path(
                            Path(current_root) / entry_name,
                            resolved_dirs,
                        )
                    except (SandboxViolation, OSError):
                        continue
                    matches.append(str(candidate))
                    if len(matches) >= limit:
                        return "Found files:\n" + "\n".join(matches)

        if not matches:
            return f"No files matching '{cleaned}' found in allowed directories."
        return "Found files:\n" + "\n".join(matches)

    @tool(tier=1, group="files", timeout=10.0)
    def open_path(path: str) -> str:
        """Open a file or folder inside the allowed directories.

        Args:
            path: Path to a file or folder within the allowed directories.
        """
        raw = (path or "").strip()
        if not raw or "\x00" in raw:
            return "Invalid path."
        if not resolved_dirs:
            return "Access denied: no allowed directories are configured."

        try:
            resolved = validate_path(
                Path(raw).expanduser(),
                resolved_dirs,
                must_exist=True,
            )
        except SandboxViolation as exc:
            return f"Access denied: {exc}"
        except FileNotFoundError:
            return f"Path not found: {raw}"
        except OSError as exc:
            return f"Invalid path '{path}': {exc}"

        try:
            if hasattr(os, "startfile"):
                os.startfile(str(resolved))
            else:
                subprocess.Popen(["xdg-open", str(resolved)], shell=False)
        except OSError as exc:
            return f"Could not open '{resolved}': {exc}"

        return f"Opened {resolved}."

    return open_app, search_web, find_file, open_path
