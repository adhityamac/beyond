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

from beyond import config
from beyond.setup_ops import run_setup

__all__ = ["main", "parse_args", "run_setup"]

_SUBCOMMANDS = frozenset({"check", "doctor", "export", "restore", "privacy", "run", "setup"})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for the Beyond assistant."""
    parser = argparse.ArgumentParser(
        prog="beyond",
        description="Beyond — local English voice assistant for Windows.",
    )
    parser.add_argument("--text", action="store_true", help="Run in text mode (type instead of speaking).")
    parser.add_argument("--config", type=Path, default=None, help="Optional path to config.toml.")
    parser.add_argument("--no-wake", action="store_true", help="Disable wake-word detection in voice mode.")
    parser.add_argument("--no-pill", action="store_true", help="Disable the floating status pill overlay.")
    parser.add_argument("--no-tray", action="store_true", help="Disable the system tray icon.")
    parser.add_argument("--list-devices", action="store_true", help="Print available audio input/output devices and exit.")
    parser.add_argument("--doctor", action="store_true", help="Run self-diagnostics and exit.")
    parser.add_argument("--quick", action="store_true", help="Skip slow network/model checks during --doctor.")
    parser.add_argument("--install-startup", action="store_true", help="Install Beyond into the Windows Startup folder and exit.")
    parser.add_argument("--remove-startup", action="store_true", help="Remove Beyond from the Windows Startup folder and exit.")
    return parser.parse_args(argv)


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
    """Run Beyond environment diagnostics."""
    parser = argparse.ArgumentParser(
        prog="beyond doctor",
        description="Run Beyond environment diagnostics.",
    )
    parser.add_argument("--quick", action="store_true", help="Skip slow network/model checks.")
    parser.add_argument("--config", type=Path, default=None, help="Optional path to config.toml.")
    parsed = parser.parse_args(rest)
    from beyond.doctor import run_doctor

    cfg = config.load_config(config_path=parsed.config)
    ok, report = run_doctor(cfg, quick=True) if parsed.quick else run_doctor(cfg)
    print(report)
    return 0 if ok else 1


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


def _run_one_shot(args: argparse.Namespace) -> int | None:
    """Handle one-shot CLI flags; return exit code or None to launch assistant."""
    if args.list_devices:
        import sounddevice as sd

        print(sd.query_devices())
        return 0
    if args.install_startup:
        from beyond.autostart import install_startup

        script_path = Path(sys.argv[0]).resolve() if sys.argv and sys.argv[0] else Path(__file__).resolve()
        print(f"Installed startup launcher: {install_startup(Path(sys.executable), script_path)}")
        return 0
    if args.remove_startup:
        from beyond.autostart import remove_startup

        print(remove_startup())
        return 0
    if args.doctor:
        from beyond.doctor import run_doctor

        cfg = config.load_config(config_path=args.config)
        ok, report = run_doctor(cfg, quick=True) if args.quick else run_doctor(cfg)
        print(report)
        return 0 if ok else 1
    return None


def _cmd_run(rest: list[str]) -> int:
    """Delegate execution to beyond.app.main with remaining arguments."""
    parsed = parse_args(rest)
    if (rc := _run_one_shot(parsed)) is not None:
        return rc
    from beyond import app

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
    """Dispatch CLI subcommands, one-shot flags, or launch the assistant."""
    args = sys.argv[1:] if argv is None else list(argv)
    if args and args[0] in _SUBCOMMANDS:
        return _DISPATCH[args[0]](args[1:])
    parsed = parse_args(argv)
    if (rc := _run_one_shot(parsed)) is not None:
        return rc
    from beyond import app

    return app.main(argv)
