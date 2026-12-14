"""CLI entrypoint and subcommand dispatch for Beyond."""

from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import ollama

from beyond import app, config, doctor
from beyond.app import parse_args

__all__ = ["main", "parse_args", "run_setup"]

_SUBCOMMANDS = frozenset({"check", "doctor", "export", "restore", "privacy", "run", "setup"})

_SILERO_VAD_URL = "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
_KOKORO_MODEL_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
_KOKORO_VOICES_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"


def _data_files(cfg: config.BeyondConfig) -> list[Path]:
    """Return the local data and config files managed by export/privacy."""
    return [
        cfg.memory_db_path,
        cfg.memory_json_path,
        cfg.knowledge_db_path,
        cfg.base_dir / "config.toml",
    ]


def _cmd_check(rest: list[str]) -> int:
    """Run pytest and compileall checks without a shell."""
    parser = argparse.ArgumentParser(
        prog="beyond check",
        description="Run test suite and bytecode compilation checks.",
    )
    parser.parse_args(rest)
    pytest_res = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        shell=False,
        check=False,
    )
    compile_res = subprocess.run(
        [sys.executable, "-m", "compileall", "-q", "beyond"],
        shell=False,
        check=False,
    )
    return 0 if (pytest_res.returncode == 0 and compile_res.returncode == 0) else 1


def _cmd_doctor(rest: list[str]) -> int:
    """Delegate diagnostics to beyond.app.main(['--doctor'])."""
    parser = argparse.ArgumentParser(
        prog="beyond doctor",
        description="Run Beyond environment diagnostics.",
    )
    parser.parse_args(rest)
    return app.main(["--doctor"])


def _cmd_export(rest: list[str]) -> int:
    """Export Beyond local data files into a zip archive."""
    parser = argparse.ArgumentParser(
        prog="beyond export",
        description="Export Beyond local data files to a zip archive.",
    )
    parser.add_argument("out_zip", type=Path, help="Destination zip file path.")
    parsed = parser.parse_args(rest)
    cfg = config.load_config()
    from beyond import ops_privacy

    out_path = ops_privacy.export_data(_data_files(cfg), parsed.out_zip)
    print(f"Exported data to {out_path}")
    return 0


def _cmd_restore(rest: list[str]) -> int:
    """Restore Beyond local data files from a zip archive."""
    parser = argparse.ArgumentParser(
        prog="beyond restore",
        description="Restore Beyond local data files from a zip archive.",
    )
    parser.add_argument("zip_path", type=Path, help="Source zip archive path.")
    parser.add_argument(
        "target_dir",
        type=Path,
        nargs="?",
        default=None,
        help="Target directory (defaults to configured base_dir).",
    )
    parsed = parser.parse_args(rest)
    cfg = config.load_config()
    target = parsed.target_dir if parsed.target_dir is not None else cfg.base_dir
    from beyond import ops_privacy

    restored = ops_privacy.restore_data(parsed.zip_path, target)
    print(f"Restored {len(restored)} file(s) to {target}")
    return 0


def _cmd_privacy(rest: list[str]) -> int:
    """Wipe Beyond local data files (dry-run unless --confirm is passed)."""
    parser = argparse.ArgumentParser(
        prog="beyond privacy",
        description="Wipe Beyond local data files.",
    )
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Confirm deletion (default is dry-run).",
    )
    parsed = parser.parse_args(rest)
    cfg = config.load_config()
    from beyond import ops_privacy

    result = ops_privacy.privacy_wipe(_data_files(cfg), confirm=parsed.confirm)
    if result.get("dry_run", not parsed.confirm):
        targets = result.get("targets", [])
        print(f"Dry-run: {len(targets)} file(s) targeted. Pass --confirm to delete.")
    else:
        deleted = result.get("deleted", [])
        print(f"Deleted {len(deleted)} file(s).")
    return 0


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

    # 1. Whisper STT
    stt_size = getattr(cfg, "stt_size", "small.en")
    try:
        fw = importer("faster_whisper")
        if bootstrap:
            fw.WhisperModel(stt_size, device="cpu", compute_type="int8")
        lines.append(f"[PASS] Whisper STT ready (model={stt_size})")
    except Exception as exc:
        ok = False
        lines.append(f"[FAIL] Whisper STT unavailable ({stt_size}): {exc}")

    # 2. Silero VAD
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

    # 3. Kokoro TTS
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

    # 4. Ollama models
    required_models = [m for m in (cfg.model, cfg.embed_model, cfg.heavy_model) if str(m or "").strip()]
    try:
        listed = (list_fn or ollama.list)()
        names = doctor._extract_model_names(listed)
        for target in required_models:
            if doctor._has_model(names, target):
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


def _cmd_setup(rest: list[str]) -> int:
    """Validate/bootstrap local Whisper/Silero/Kokoro assets and check Ollama models."""
    parser = argparse.ArgumentParser(
        prog="beyond setup",
        description="Validate/bootstrap voice assets and check Ollama models.",
    )
    parser.add_argument("--pull", action="store_true", help="Pull missing Ollama models.")
    parser.add_argument("--bootstrap", action="store_true", help="Download/bootstrap missing local voice assets.")
    parser.add_argument("--strict", action="store_true", help="Fail if optional local voice assets are missing.")
    parsed = parser.parse_args(rest)
    cfg = config.load_config()
    ok, report = run_setup(cfg, pull=parsed.pull, bootstrap=parsed.bootstrap, strict=parsed.strict)
    print(report)
    return 0 if ok else 1


def _cmd_run(rest: list[str]) -> int:
    """Delegate execution to beyond.app.main with remaining arguments."""
    return app.main(rest)


_DISPATCH = {
    "check": _cmd_check,
    "doctor": _cmd_doctor,
    "export": _cmd_export,
    "restore": _cmd_restore,
    "privacy": _cmd_privacy,
    "run": _cmd_run,
    "setup": _cmd_setup,
}


def main(argv: list[str] | None = None) -> int:
    """Dispatch CLI subcommands or pass flags through to beyond.app.main."""
    args = sys.argv[1:] if argv is None else list(argv)
    if args and args[0] in _SUBCOMMANDS:
        return _DISPATCH[args[0]](args[1:])
    return app.main(argv)
