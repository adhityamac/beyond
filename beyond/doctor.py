"""Self-diagnostics for Beyond runtime dependencies and configuration."""

from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import ollama
import sounddevice as sd

__all__ = ["run_doctor"]


def _extract_model_names(listed: Any) -> list[str]:
    """Extract model name strings from an ollama.list() response or mock."""
    models = getattr(listed, "models", None)
    if models is None and isinstance(listed, dict):
        models = listed.get("models", [])
    if models is None:
        models = listed or []
    names: list[str] = []
    for item in models:
        if isinstance(item, str):
            names.append(item)
        elif isinstance(item, dict) and "model" in item:
            names.append(str(item["model"]))
        else:
            name = getattr(item, "model", None)
            if name is not None:
                names.append(str(name))
    return names


def _has_model(names: list[str], target: str) -> bool:
    want = target.strip()
    if not want:
        return False
    return want in names or f"{want}:latest" in names


def _check_python() -> tuple[bool, str]:
    ver = sys.version_info
    ver_str = f"{ver[0]}.{ver[1]}.{ver[2]}"
    if ver >= (3, 12):
        return True, f"[PASS] Python {ver_str} (>= 3.12)"
    return False, f"[FAIL] Python {ver_str} (< 3.12 required)"


def _check_ollama(
    config: Any,
    list_fn: Callable[[], Any] | None = None,
) -> tuple[bool, list[str]]:
    fn = list_fn or ollama.list
    try:
        listed = fn()
    except Exception as exc:
        return False, [f"[FAIL] Ollama unreachable: {exc}"]

    names = _extract_model_names(listed)
    model = str(getattr(config, "model", "") or "")
    embed_model = str(getattr(config, "embed_model", "") or "")

    lines = [f"[PASS] Ollama reachable ({len(names)} model(s) installed)"]
    ok = True

    if _has_model(names, model):
        lines.append(f"[PASS] Chat model available: {model}")
    else:
        ok = False
        lines.append(f"[FAIL] Chat model missing: {model}")

    if _has_model(names, embed_model):
        lines.append(f"[PASS] Embed model available: {embed_model}")
    else:
        ok = False
        lines.append(f"[FAIL] Embed model missing: {embed_model}")

    return ok, lines


def _check_audio_devices(devices_fn: Callable[[], Any] | None = None) -> tuple[bool, str]:
    fn = devices_fn or sd.query_devices
    try:
        raw = fn()
    except Exception as exc:
        return False, f"[FAIL] Audio devices query failed: {exc}"

    if isinstance(raw, dict):
        devices = [raw]
    else:
        devices = list(raw) if raw is not None else []

    if not devices:
        return False, "[FAIL] Audio devices: none found"

    inputs = sum(1 for d in devices if isinstance(d, dict) and d.get("max_input_channels", 0) > 0)
    outputs = sum(1 for d in devices if isinstance(d, dict) and d.get("max_output_channels", 0) > 0)
    return True, f"[PASS] Audio devices: {len(devices)} total ({inputs} input, {outputs} output)"


def _check_sqlite_path(label: str, path: Path) -> tuple[bool, str]:
    db_path = Path(path)
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=db_path.parent, prefix=".beyond_doc_", delete=True):
            pass
        if db_path.exists():
            if not os.access(db_path, os.W_OK):
                return False, f"[FAIL] SQLite {label} not writable: {db_path}"
            conn = sqlite3.connect(str(db_path))
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("ROLLBACK")
            finally:
                conn.close()
    except Exception as exc:
        return False, f"[FAIL] SQLite {label} not writable ({db_path}): {exc}"
    return True, f"[PASS] SQLite {label} writable: {db_path}"


def _check_optional_tts_vad(config: Any) -> list[str]:
    lines: list[str] = []
    tts_engine = getattr(config, "tts_engine", "auto")
    local_tts_model = getattr(config, "local_tts_model", None)
    if local_tts_model is not None:
        exists = Path(local_tts_model).exists()
        status = "found" if exists else "missing"
        lines.append(f"[INFO] TTS engine={tts_engine}, local_tts_model={local_tts_model} ({status})")
    else:
        lines.append(f"[INFO] TTS engine={tts_engine}")

    vad_path = getattr(config, "vad_model_path", None)
    if vad_path is not None:
        exists = Path(vad_path).exists()
        status = "found" if exists else "missing (RMS fallback)"
        lines.append(f"[INFO] VAD model={vad_path} ({status})")
    else:
        lines.append("[INFO] VAD model=none (RMS fallback)")

    return lines


def run_doctor(
    config: Any,
    list_fn: Callable[[], Any] | None = None,
    devices_fn: Callable[[], Any] | None = None,
) -> tuple[bool, str]:
    """Run Beyond self-diagnostics and return (all_ok, report_text)."""
    lines: list[str] = []
    all_ok = True

    py_ok, py_line = _check_python()
    lines.append(py_line)
    all_ok = all_ok and py_ok

    ollama_ok, ollama_lines = _check_ollama(config, list_fn=list_fn)
    lines.extend(ollama_lines)
    all_ok = all_ok and ollama_ok

    audio_ok, audio_line = _check_audio_devices(devices_fn=devices_fn)
    lines.append(audio_line)
    all_ok = all_ok and audio_ok

    db_checked = False
    for attr in ("memory_db_path", "knowledge_db_path"):
        db_val = getattr(config, attr, None)
        if db_val is not None:
            db_checked = True
            db_ok, db_line = _check_sqlite_path(attr, db_val)
            lines.append(db_line)
            all_ok = all_ok and db_ok
    if not db_checked:
        all_ok = False
        lines.append("[FAIL] No SQLite DB path configured")

    lines.extend(_check_optional_tts_vad(config))
    return all_ok, "\n".join(lines)
