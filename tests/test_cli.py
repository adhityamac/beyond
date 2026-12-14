"""Unit tests for CLI subcommand dispatch and backward compatibility."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import beyond
from beyond import app, cli, config


def _make_fake_config(tmp_path: Path) -> config.BeyondConfig:
    """Build a BeyondConfig rooted in tmp_path."""
    return config.BeyondConfig(
        base_dir=tmp_path,
        memory_db_path=tmp_path / "memory.db",
        memory_json_path=tmp_path / "memory.json",
        knowledge_db_path=tmp_path / "beyond_knowledge.db",
    )


def _install_fake_ops_privacy(
    monkeypatch: pytest.MonkeyPatch,
    *,
    export_fn=None,
    restore_fn=None,
    privacy_fn=None,
) -> SimpleNamespace:
    """Register a mock beyond.ops_privacy module for isolated CLI testing."""
    fake_mod = SimpleNamespace(
        export_data=export_fn or (lambda files, out_zip: out_zip),
        restore_data=restore_fn or (lambda zip_path, target_dir: []),
        privacy_wipe=privacy_fn
        or (lambda files, *, confirm=False: {"dry_run": not confirm, "targets": [], "deleted": []}),
    )
    monkeypatch.setitem(sys.modules, "beyond.ops_privacy", fake_mod)
    monkeypatch.setattr(beyond, "ops_privacy", fake_mod, raising=False)
    return fake_mod


def test_parse_args_reexport() -> None:
    """parse_args is exported from beyond.cli and matches beyond.app.parse_args."""
    assert cli.parse_args is app.parse_args
    parsed = cli.parse_args(["--text", "--no-wake"])
    assert parsed.text is True
    assert parsed.no_wake is True


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--text"],
        ["--no-wake", "--no-pill", "--no-tray"],
    ],
)
def test_default_passthrough(
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
) -> None:
    """Empty argv and flags pass through directly to beyond.app.main."""
    calls: list[list[str] | None] = []
    monkeypatch.setattr(app, "main", lambda a=None: calls.append(a) or 42)

    rc = cli.main(argv)

    assert rc == 42
    assert calls == [argv]


def test_default_passthrough_none_argv(monkeypatch: pytest.MonkeyPatch) -> None:
    """cli.main(None) passes None through when sys.argv has no subcommand."""
    calls: list[list[str] | None] = []
    monkeypatch.setattr(sys, "argv", ["beyond", "--text"])
    monkeypatch.setattr(app, "main", lambda a=None: calls.append(a) or 0)

    rc = cli.main(None)

    assert rc == 0
    assert calls == [None]


def test_doctor_subcommand_and_flag(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """`beyond doctor` and `beyond --doctor` invoke run_doctor directly without beyond.app."""
    from beyond import doctor

    cfg = _make_fake_config(tmp_path)
    monkeypatch.setattr(config, "load_config", lambda config_path=None: cfg)
    monkeypatch.setattr(
        app,
        "main",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("app.main should not run for doctor")),
    )

    calls: list[tuple[object, bool]] = []

    def fake_doctor(c: object, quick: bool = False) -> tuple[bool, str]:
        calls.append((c, quick))
        return (True, "[PASS] All good")

    monkeypatch.setattr(doctor, "run_doctor", fake_doctor)
    assert cli.main(["doctor"]) == 0
    assert "[PASS] All good" in capsys.readouterr().out
    assert cli.main(["doctor", "--quick"]) == 0
    assert cli.main(["--doctor", "--quick"]) == 0
    assert calls == [(cfg, False), (cfg, True), (cfg, True)]

    monkeypatch.setattr(doctor, "run_doctor", lambda c, quick=False: (False, "[FAIL] Broken"))
    assert cli.main(["--doctor"]) == 1
    assert "[FAIL] Broken" in capsys.readouterr().out


def test_list_devices_flag_exits_early(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`beyond --list-devices` prints devices directly without loading config or app."""
    import sounddevice as sd

    monkeypatch.setattr(sd, "query_devices", lambda: "0 Fake Mic (2 in, 0 out)")
    monkeypatch.setattr(
        config,
        "load_config",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("load_config should not run")),
    )
    monkeypatch.setattr(
        app,
        "main",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("app.main should not run")),
    )

    rc = cli.main(["--list-devices"])

    assert rc == 0
    assert "Fake Mic" in capsys.readouterr().out


def test_install_and_remove_startup_flags_exit_early(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """`beyond --install-startup` and `--remove-startup` run directly in cli."""
    from beyond import autostart

    monkeypatch.setattr(
        config,
        "load_config",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("load_config should not run")),
    )
    monkeypatch.setattr(
        app,
        "main",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("app.main should not run")),
    )
    installed_calls: list[tuple[Path, Path]] = []

    def fake_install(py_exe: Path, script_path: Path) -> Path:
        installed_calls.append((py_exe, script_path))
        return tmp_path / "Beyond.bat"

    monkeypatch.setattr(autostart, "install_startup", fake_install)
    monkeypatch.setattr(autostart, "remove_startup", lambda: "Removed Beyond.bat")

    assert cli.main(["--install-startup"]) == 0
    assert len(installed_calls) == 1
    assert "Beyond.bat" in capsys.readouterr().out

    assert cli.main(["--remove-startup"]) == 0
    assert "Removed Beyond.bat" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("rest", "expected"),
    [
        ([], []),
        (["--text", "--no-tray"], ["--text", "--no-tray"]),
    ],
)
def test_run_subcommand(
    monkeypatch: pytest.MonkeyPatch,
    rest: list[str],
    expected: list[str],
) -> None:
    """`beyond run [args...]` delegates remaining args to beyond.app.main."""
    calls: list[list[str] | None] = []
    monkeypatch.setattr(app, "main", lambda a=None: calls.append(a) or 7)

    rc = cli.main(["run", *rest])

    assert rc == 7
    assert calls == [expected]


@pytest.mark.parametrize(
    ("pytest_rc", "compile_rc", "expected_rc"),
    [
        (0, 0, 0),
        (1, 0, 1),
        (0, 1, 1),
        (2, 1, 1),
    ],
)
def test_check_subcommand(
    monkeypatch: pytest.MonkeyPatch,
    pytest_rc: int,
    compile_rc: int,
    expected_rc: int,
) -> None:
    """`beyond check` runs pytest and compileall with shell=False and returns 0 iff both pass."""
    invocations: list[tuple[list[str], bool]] = []
    codes = iter([pytest_rc, compile_rc])

    def fake_run(cmd: list[str], *, shell: bool = False, check: bool = False) -> SimpleNamespace:
        invocations.append((cmd, shell))
        return SimpleNamespace(returncode=next(codes))

    monkeypatch.setattr(cli.subprocess, "run", fake_run)

    rc = cli.main(["check"])

    assert rc == expected_rc
    assert invocations == [
        ([sys.executable, "-m", "pytest", "-q"], False),
        ([sys.executable, "-m", "compileall", "-q", "beyond"], False),
    ]


def test_export_subcommand(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """`beyond export <out_zip>` loads config and calls ops_privacy.export_data."""
    cfg = _make_fake_config(tmp_path)
    monkeypatch.setattr(config, "load_config", lambda: cfg)
    captured: list[tuple[list[Path], Path]] = []

    def fake_export(files: list[Path], out_zip: Path) -> Path:
        captured.append((list(files), out_zip))
        return out_zip

    _install_fake_ops_privacy(monkeypatch, export_fn=fake_export)
    out_zip = tmp_path / "backup.zip"

    rc = cli.main(["export", str(out_zip)])

    assert rc == 0
    assert captured == [
        (
            [
                cfg.memory_db_path,
                cfg.memory_json_path,
                cfg.knowledge_db_path,
                cfg.base_dir / "config.toml",
            ],
            out_zip,
        )
    ]


def test_restore_subcommand_default_and_explicit_target(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """`beyond restore` defaults target_dir to cfg.base_dir and honors explicit target_dir."""
    cfg = _make_fake_config(tmp_path)
    monkeypatch.setattr(config, "load_config", lambda: cfg)
    captured: list[tuple[Path, Path]] = []

    def fake_restore(zip_path: Path, target_dir: Path) -> list[Path]:
        captured.append((zip_path, target_dir))
        return [target_dir / "memory.db"]

    _install_fake_ops_privacy(monkeypatch, restore_fn=fake_restore)
    zip_path = tmp_path / "backup.zip"
    custom_dir = tmp_path / "custom"

    assert cli.main(["restore", str(zip_path)]) == 0
    assert cli.main(["restore", str(zip_path), str(custom_dir)]) == 0
    assert captured == [
        (zip_path, cfg.base_dir),
        (zip_path, custom_dir),
    ]


@pytest.mark.parametrize(
    ("args", "expected_confirm"),
    [
        (["privacy"], False),
        (["privacy", "--confirm"], True),
    ],
)
def test_privacy_subcommand(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    args: list[str],
    expected_confirm: bool,
) -> None:
    """`beyond privacy [--confirm]` passes confirm flag to ops_privacy.privacy_wipe."""
    cfg = _make_fake_config(tmp_path)
    monkeypatch.setattr(config, "load_config", lambda: cfg)
    captured: list[tuple[list[Path], bool]] = []

    def fake_privacy(files: list[Path], *, confirm: bool = False) -> dict[str, object]:
        captured.append((list(files), confirm))
        return {"dry_run": not confirm, "targets": files, "deleted": files if confirm else []}

    _install_fake_ops_privacy(monkeypatch, privacy_fn=fake_privacy)

    rc = cli.main(args)

    assert rc == 0
    assert captured == [
        (
            [
                cfg.memory_db_path,
                cfg.memory_json_path,
                cfg.knowledge_db_path,
                cfg.base_dir / "config.toml",
            ],
            expected_confirm,
        )
    ]


def test_setup_subcommand_ready_and_strict(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`beyond setup` validates Whisper/Silero/Kokoro/Ollama and honors --strict."""
    cfg = _make_fake_config(tmp_path)
    cfg.vad_model_path = tmp_path / "silero_vad.onnx"
    cfg.local_tts_model = tmp_path / "kokoro-v1.0.onnx"
    cfg.local_tts_voices = tmp_path / "voices-v1.0.bin"
    for p in (cfg.vad_model_path, cfg.local_tts_model, cfg.local_tts_voices):
        p.write_bytes(b"ok")
    monkeypatch.setattr(config, "load_config", lambda: cfg)
    monkeypatch.setattr(cli.ollama, "list", lambda: {"models": [cfg.model, cfg.embed_model]})
    monkeypatch.setattr(cli.importlib, "import_module", lambda name: SimpleNamespace(WhisperModel=lambda *a, **kw: None))

    assert cli.main(["setup"]) == 0
    out = capsys.readouterr().out
    assert "[PASS] Whisper STT ready" in out
    assert "[PASS] Silero VAD ready" in out
    assert "[PASS] Kokoro TTS ready" in out
    assert f"[PASS] Ollama model ready: {cfg.model}" in out

    cfg.vad_model_path.unlink()
    assert cli.main(["setup", "--strict"]) == 1


def test_setup_subcommand_bootstrap_and_pull(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`beyond setup --bootstrap --pull` downloads missing assets and pulls models."""
    cfg = _make_fake_config(tmp_path)
    pulled: list[str] = []
    monkeypatch.setattr(config, "load_config", lambda: cfg)
    monkeypatch.setattr(cli.ollama, "list", lambda: {"models": [cfg.model]})
    monkeypatch.setattr(cli.ollama, "pull", lambda m: pulled.append(m))
    monkeypatch.setattr(cli.importlib, "import_module", lambda name: SimpleNamespace(WhisperModel=lambda *a, **kw: None))
    monkeypatch.setattr(cli.urllib.request, "urlretrieve", lambda url, dest: Path(dest).write_bytes(b"data"))

    rc = cli.main(["setup", "--bootstrap", "--pull"])
    assert rc == 0
    assert pulled == [cfg.embed_model]
    assert (tmp_path / "models" / "silero_vad.onnx").exists()
    assert (tmp_path / "models" / "kokoro-v1.0.onnx").exists()
    assert "[PASS] Ollama model pulled" in capsys.readouterr().out
