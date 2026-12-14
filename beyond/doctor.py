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

from beyond.ollama_probe import extract_model_names, extract_running_models, has_model

__all__ = ["run_doctor"]

_extract_model_names = extract_model_names
_has_model = has_model

_MIN_VRAM_HEADROOM_BYTES = 512 * 1024 * 1024  # 512 MiB minimum free VRAM


def _query_total_vram_bytes() -> int | None:
    """Return total GPU VRAM in bytes via nvidia-smi, or None if unavailable."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            shell=False,
        )
        if proc.returncode != 0:
            return None
        mib_values = [int(line.strip()) for line in proc.stdout.splitlines() if line.strip()]
        if not mib_values:
            return None
        return sum(mib_values) * 1024 * 1024
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _check_python() -> tuple[bool, str]:
    ver = sys.version_info
    ver_str = f"{ver[0]}.{ver[1]}.{ver[2]}"
    return (True, f"[PASS] Python {ver_str} (>= 3.12)") if ver >= (3, 12) else (False, f"[FAIL] Python {ver_str} (< 3.12 required)")


def _check_ollama(config: Any, list_fn: Callable[[], Any] | None = None) -> tuple[bool, list[str]]:
    fn = list_fn or ollama.list
    try:
        listed = fn()
    except Exception as exc:
        return False, [f"[FAIL] Ollama unreachable: {exc}"]

    names = extract_model_names(listed)
    model = str(getattr(config, "model", "") or "")
    embed_model = str(getattr(config, "embed_model", "") or "")
    lines = [f"[PASS] Ollama reachable ({len(names)} model(s) installed)"]
    ok = True
    for label, target in (("Chat", model), ("Embed", embed_model)):
        if has_model(names, target):
            lines.append(f"[PASS] {label} model available: {target}")
        else:
            ok = False
            lines.append(f"[FAIL] {label} model missing: {target}")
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
    vram_info_fn: Callable[[], int | None] | None = None,
    min_headroom_bytes: int = _MIN_VRAM_HEADROOM_BYTES,
) -> tuple[bool, list[str]]:
    """Verify 100% GPU placement (size_vram == size) and VRAM headroom via /api/ps."""
    lines: list[str] = []
    ok = True
    fn = ps_fn or ollama.ps
    try:
        loaded = extract_running_models(fn())
        total_vram_used = sum(m.size_vram for m in loaded)
        if not loaded:
            lines.append("[WARN] Ollama is idle (no model loaded); run a prompt to verify 100% GPU")
        for m in loaded:
            if "embed" in m.model.lower() and m.size_vram > 0:
                ok = False
                lines.append(
                    f"[FAIL] Embed model {m.model} is using {m.size_vram / 1e6:.0f} MB VRAM; fix: options={{'num_gpu': 0}}"
                )
            elif m.size > 0 and m.size_vram != m.size:
                ok = False
                pct = int(round(100 * m.size_vram / m.size))
                lines.append(
                    f"[FAIL] {m.model} GPU split ({pct}% VRAM); fix: set num_ctx=8192 and restart Ollama"
                )
            elif m.size > 0:
                lines.append(f"[PASS] {m.model} running 100% GPU ({m.size_vram / 1e9:.1f} GB VRAM)")
        if loaded:
            total_vram = vram_info_fn() if vram_info_fn is not None else _query_total_vram_bytes()
            if total_vram is not None and total_vram > 0:
                headroom = total_vram - total_vram_used
                used_gb, total_gb, free_gb = total_vram_used / 1e9, total_vram / 1e9, headroom / 1e9
                if headroom < min_headroom_bytes:
                    ok = False
                    lines.append(f"[FAIL] VRAM headroom low: {free_gb:.2f} GB free ({used_gb:.2f}/{total_gb:.2f} GB used)")
                else:
                    lines.append(f"[PASS] VRAM headroom: {free_gb:.2f} GB free ({used_gb:.2f}/{total_gb:.2f} GB used)")
            else:
                lines.append(f"[INFO] VRAM used by Ollama: {total_vram_used / 1e9:.2f} GB (GPU total unknown; headroom skipped)")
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
    vram_info_fn: Callable[[], int | None] | None = None,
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

        gpu_ok, gpu_lines = _check_ollama_gpu_and_env(ps_fn=ps_fn, vram_info_fn=vram_info_fn)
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
