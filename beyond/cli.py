"""CLI entrypoint and subcommand dispatch for Beyond."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from beyond import app, config
from beyond.app import parse_args

__all__ = ["main", "parse_args"]

_SUBCOMMANDS = frozenset({"check", "doctor", "export", "restore", "privacy", "run"})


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
}


def main(argv: list[str] | None = None) -> int:
    """Dispatch CLI subcommands or pass flags through to beyond.app.main."""
    args = sys.argv[1:] if argv is None else list(argv)
    if args and args[0] in _SUBCOMMANDS:
        return _DISPATCH[args[0]](args[1:])
    return app.main(argv)
