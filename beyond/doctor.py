"""Self-diagnostics for Beyond runtime dependencies and configuration."""

from __future__ import annotations

import os
import sqlite3
import subprocess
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
                row = conn.execute("PRAGMA integrity_check").fetchone()
                if not row or str(row[0]).lower() != "ok":
                    return False, f"[FAIL] SQLite {label} integrity_check failed: {row}"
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


def _check_ollama_gpu_and_env(
    ps_fn: Callable[[], Any] | None = None,
) -> tuple[bool, list[str]]:
    lines: list[str] = []
    ok = True
    fn = ps_fn or ollama.ps
    try:
        ps = fn()
        models = getattr(ps, "models", None)
        if models is None and isinstance(ps, dict):
            models = ps.get("models", [])
        loaded = list(models or [])
        if not loaded:
            lines.append("[WARN] Ollama is idle (no model loaded); run a prompt to verify 100% GPU")
        for m in loaded:
            name = m.get("model") if isinstance(m, dict) else getattr(m, "model", "model")
            size = int((m.get("size") if isinstance(m, dict) else getattr(m, "size", 0)) or 0)
            vram = int((m.get("size_vram") if isinstance(m, dict) else getattr(m, "size_vram", 0)) or 0)
            if "embed" in str(name).lower() and vram > 0:
                ok = False
                lines.append(
                    f"[FAIL] Embed model {name} is using {vram / 1e6:.0f} MB VRAM; fix: options={{'num_gpu': 0}}"
                )
            elif size > 0 and vram < size:
                ok = False
                pct = int(round(100 * vram / size))
                lines.append(
                    f"[FAIL] {name} GPU split ({pct}% VRAM); fix: set num_ctx=8192 and restart Ollama"
                )
            elif size > 0:
                lines.append(f"[PASS] {name} running 100% GPU ({vram / 1e9:.1f} GB VRAM)")
    except Exception:
        lines.append("[INFO] Ollama ps skipped (server idle or unreachable)")

    fa = os.environ.get("OLLAMA_FLASH_ATTENTION", "")
    kv = os.environ.get("OLLAMA_KV_CACHE_TYPE", "")
    np_val = os.environ.get("OLLAMA_NUM_PARALLEL", "")
    if fa == "1" and kv == "q8_0" and np_val == "1":
        lines.append("[PASS] Ollama env (FLASH_ATTENTION=1, KV_CACHE=q8_0, NUM_PARALLEL=1)")
    else:
        lines.append(
            "[WARN] Ollama env suboptimal; fix: set OLLAMA_FLASH_ATTENTION=1, OLLAMA_KV_CACHE_TYPE=q8_0, OLLAMA_NUM_PARALLEL=1"
        )
    return ok, lines


def _check_git_hygiene(base_dir: Path | None) -> tuple[bool, str]:
    if base_dir is None or not (Path(base_dir) / ".git").exists():
        return True, "[INFO] Git hygiene skipped (not a git repository)"
    sensitive = ("memory.db", "memory.json", "config.toml", "logs/", "backups/", "models/")
    try:
        proc = subprocess.run(
            ["git", "-C", str(base_dir), "ls-files"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode != 0:
            return True, "[INFO] Git hygiene check skipped"
        bad = [
            f for f in proc.stdout.splitlines()
            if any(f == s or f.startswith(s) for s in sensitive)
        ]
        if bad:
            return False, f"[FAIL] Tracked local data files: {', '.join(bad)}; fix: git rm --cached <file>"
        return True, "[PASS] Git hygiene (no personal data files tracked)"
    except Exception:
        return True, "[INFO] Git hygiene check skipped"


def run_doctor(
    config: Any,
    list_fn: Callable[[], Any] | None = None,
    devices_fn: Callable[[], Any] | None = None,
    *,
    quick: bool = False,
    ps_fn: Callable[[], Any] | None = None,
) -> tuple[bool, str]:
    """Run Beyond self-diagnostics and return (all_ok, report_text)."""
    lines: list[str] = []
    all_ok = True

    py_ok, py_line = _check_python()
    lines.append(py_line)
    all_ok = all_ok and py_ok

    if not quick:
        ollama_ok, ollama_lines = _check_ollama(config, list_fn=list_fn)
        lines.extend(ollama_lines)
        all_ok = all_ok and ollama_ok

        gpu_ok, gpu_lines = _check_ollama_gpu_and_env(ps_fn=ps_fn)
        lines.extend(gpu_lines)
        all_ok = all_ok and gpu_ok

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

    git_ok, git_line = _check_git_hygiene(getattr(config, "base_dir", None))
    lines.append(git_line)
    all_ok = all_ok and git_ok

    lines.extend(_check_optional_tts_vad(config))
    return all_ok, "\n".join(lines)
