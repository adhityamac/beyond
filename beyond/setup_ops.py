"""Setup and asset-bootstrapping helpers for ``beyond setup``."""

from __future__ import annotations

import importlib
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import ollama

from beyond import config
from beyond.ollama_probe import extract_model_names, has_model

_SILERO_VAD_URL = "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
_KOKORO_MODEL_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
_KOKORO_VOICES_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"


def _download_asset(url: str, dest: Path) -> Path:
    """Download a remote asset to dest, creating parent directories."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, str(dest))
    return dest


def run_setup(
    cfg: config.BeyondConfig,
    *,
    pull: bool = False,
    bootstrap: bool = False,
    strict: bool = False,
    list_fn: Callable[[], Any] | None = None,
    pull_fn: Callable[[str], Any] | None = None,
    import_fn: Callable[[str], Any] | None = None,
    download_fn: Callable[[str, Path], Any] | None = None,
) -> tuple[bool, str]:
    """Validate/bootstrap Whisper, Silero, Kokoro assets and check Ollama models."""
    lines: list[str] = []
    ok = True
    models_dir = cfg.base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    importer = import_fn or importlib.import_module
    downloader = download_fn or _download_asset
    opt_tag = "[FAIL]" if strict else "[WARN]"

    stt_size = getattr(cfg, "stt_size", "small.en")
    try:
        fw = importer("faster_whisper")
        if bootstrap:
            fw.WhisperModel(stt_size, device="cpu", compute_type="int8")
        lines.append(f"[PASS] Whisper STT ready (model={stt_size})")
    except Exception as exc:
        ok = False
        lines.append(f"[FAIL] Whisper STT unavailable ({stt_size}): {exc}")

    vad_path = cfg.vad_model_path or (models_dir / "silero_vad.onnx")
    if vad_path.exists() and vad_path.stat().st_size > 0:
        lines.append(f"[PASS] Silero VAD ready: {vad_path}")
    elif bootstrap:
        try:
            downloader(_SILERO_VAD_URL, vad_path)
            lines.append(f"[PASS] Silero VAD bootstrapped: {vad_path}")
        except Exception as exc:
            ok = False
            lines.append(f"[FAIL] Silero VAD bootstrap failed: {exc}")
    else:
        if strict:
            ok = False
        lines.append(f"{opt_tag} Silero VAD missing: {vad_path} (RMS fallback active)")

    tts_model = cfg.local_tts_model or (models_dir / "kokoro-v1.0.onnx")
    tts_voices = cfg.local_tts_voices or (models_dir / "voices-v1.0.bin")
    try:
        importer("kokoro_onnx")
        kokoro_pkg = True
    except Exception:
        kokoro_pkg = False
    if bootstrap:
        for url, target in ((_KOKORO_MODEL_URL, tts_model), (_KOKORO_VOICES_URL, tts_voices)):
            if not (target.exists() and target.stat().st_size > 0):
                try:
                    downloader(url, target)
                except Exception as exc:
                    ok = False
                    lines.append(f"[FAIL] Kokoro asset download failed ({target.name}): {exc}")
    if kokoro_pkg and tts_model.exists() and tts_voices.exists():
        lines.append(f"[PASS] Kokoro TTS ready: {tts_model}")
    else:
        if strict:
            ok = False
        missing = [
            name
            for name, present in (
                ("kokoro_onnx", kokoro_pkg),
                (tts_model.name, tts_model.exists()),
                (tts_voices.name, tts_voices.exists()),
            )
            if not present
        ]
        lines.append(f"{opt_tag} Kokoro TTS incomplete (missing: {', '.join(missing)}; Edge/SAPI fallback)")

    required_models = [m for m in (cfg.model, cfg.embed_model, cfg.heavy_model) if str(m or "").strip()]
    try:
        listed = (list_fn or ollama.list)()
        names = extract_model_names(listed)
        for target in required_models:
            if has_model(names, target):
                lines.append(f"[PASS] Ollama model ready: {target}")
            elif pull:
                try:
                    (pull_fn or ollama.pull)(target)
                    lines.append(f"[PASS] Ollama model pulled: {target}")
                except Exception as exc:
                    ok = False
                    lines.append(f"[FAIL] Ollama pull failed ({target}): {exc}")
            else:
                ok = False
                lines.append(f"[FAIL] Ollama model missing: {target} (run: ollama pull {target})")
    except Exception as exc:
        ok = False
        lines.append(f"[FAIL] Ollama unreachable: {exc}")

    return ok, "\n".join(lines)
