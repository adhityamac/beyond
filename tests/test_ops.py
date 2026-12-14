"""Tests for Phase 10 operational modules: logging_setup, doctor, and autostart."""

from __future__ import annotations

import json
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from types import SimpleNamespace

import pytest

from beyond.autostart import get_startup_dir, install_startup, remove_startup
from beyond.config import BeyondConfig
from beyond.doctor import run_doctor
from beyond.logging_setup import setup_logging
from beyond.ollama_probe import (
    RunningModel,
    extract_capabilities,
    extract_model_names,
    extract_running_models,
    has_model,
)


def _close_beyond_handlers() -> None:
    logger = logging.getLogger("beyond")
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()


# ---------------------------------------------------------------------------
# logging_setup tests
# ---------------------------------------------------------------------------


def test_setup_logging_writes_single_line_jsonl(tmp_path: Path) -> None:
    try:
        logger = setup_logging(tmp_path, level=logging.INFO)
        logger.info("hello %s", "world")
        logger.warning("line1\nline2")
        for h in logger.handlers:
            h.flush()

        log_file = tmp_path / "beyond.jsonl"
        assert log_file.exists()

        lines = log_file.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2

        first = json.loads(lines[0])
        assert set(first.keys()) >= {"ts", "level", "logger", "msg"}
        assert first["level"] == "INFO"
        assert first["logger"] == "beyond"
        assert first["msg"] == "hello world"

        second = json.loads(lines[1])
        assert second["level"] == "WARNING"
        assert second["msg"] == "line1\nline2"
    finally:
        _close_beyond_handlers()


def test_setup_logging_rotation_config_and_idempotency(tmp_path: Path) -> None:
    try:
        logger = setup_logging(tmp_path, level=logging.WARNING)
        logger.info("should be filtered out")
        logger.error("should be recorded")

        # Calling setup_logging again should not duplicate handlers.
        logger = setup_logging(tmp_path, level=logging.WARNING)
        rotating = [h for h in logger.handlers if isinstance(h, RotatingFileHandler)]
        assert len(rotating) == 1
        assert rotating[0].maxBytes == 1_000_000
        assert rotating[0].backupCount == 3
        rotating[0].flush()

        lines = (tmp_path / "beyond.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1
        assert json.loads(lines[0])["level"] == "ERROR"
    finally:
        _close_beyond_handlers()


# ---------------------------------------------------------------------------
# doctor tests
# ---------------------------------------------------------------------------


def _make_config(tmp_path: Path) -> BeyondConfig:
    return BeyondConfig(
        base_dir=tmp_path,
        memory_db_path=tmp_path / "memory.db",
        knowledge_db_path=tmp_path / "knowledge.db",
        memory_json_path=tmp_path / "memory.json",
    )


def test_doctor_all_ok(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    fake_models = {
        "models": [
            {"model": f"{cfg.model}:latest"},
            SimpleNamespace(model=cfg.embed_model),
        ]
    }
    fake_devices = [
        {"name": "Mic", "max_input_channels": 1, "max_output_channels": 0},
        {"name": "Speakers", "max_input_channels": 0, "max_output_channels": 2},
    ]

    ok, report = run_doctor(
        cfg,
        list_fn=lambda: fake_models,
        devices_fn=lambda: fake_devices,
        ps_fn=lambda: {"models": []},
    )
    assert ok is True
    assert "[PASS] Python" in report
    assert "[PASS] Ollama reachable" in report
    assert f"[PASS] Chat model available: {cfg.model}" in report
    assert f"[PASS] Embed model available: {cfg.embed_model}" in report
    assert "[PASS] Audio devices: 2 total (1 input, 1 output)" in report
    assert "[PASS] SQLite memory_db_path writable" in report
    assert "[INFO] TTS engine=" in report
    assert "[INFO] VAD model=" in report


def test_doctor_gpu_split_fails_and_quick_skips_ollama(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_config(tmp_path)
    monkeypatch.setenv("OLLAMA_FLASH_ATTENTION", "1")
    monkeypatch.setenv("OLLAMA_KV_CACHE_TYPE", "q8_0")
    monkeypatch.setenv("OLLAMA_NUM_PARALLEL", "1")

    ok, report = run_doctor(
        cfg,
        list_fn=lambda: {"models": [cfg.model, cfg.embed_model]},
        devices_fn=lambda: [{"name": "Mic", "max_input_channels": 1, "max_output_channels": 1}],
        ps_fn=lambda: {"models": [{"model": cfg.model, "size": 3_000_000_000, "size_vram": 1_500_000_000}]},
    )
    assert ok is False
    assert "[FAIL] qwen35-abl-32k GPU split (50% VRAM)" in report
    assert "[PASS] Ollama env" in report

    ok_quick, report_quick = run_doctor(
        cfg,
        list_fn=lambda: (_ for _ in ()).throw(RuntimeError("should not run")),
        quick=True,
    )
    assert ok_quick is True
    assert "[PASS] Python" in report_quick


def test_doctor_fails_on_old_python(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_config(tmp_path)
    monkeypatch.setattr(sys, "version_info", (3, 11, 9, "final", 0))

    ok, report = run_doctor(
        cfg,
        list_fn=lambda: {"models": [cfg.model, cfg.embed_model]},
        devices_fn=lambda: [{"name": "Mic", "max_input_channels": 1, "max_output_channels": 1}],
        ps_fn=lambda: {"models": []},
    )
    assert ok is False
    assert "[FAIL] Python 3.11.9" in report


def test_doctor_fails_when_ollama_unreachable(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)

    def _boom() -> None:
        raise ConnectionError("connection refused")

    ok, report = run_doctor(
        cfg,
        list_fn=_boom,
        devices_fn=lambda: [{"name": "Mic", "max_input_channels": 1, "max_output_channels": 1}],
    )
    assert ok is False
    assert "[FAIL] Ollama unreachable" in report


def test_doctor_fails_when_models_missing(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    ok, report = run_doctor(
        cfg,
        list_fn=lambda: {"models": [cfg.model]},
        devices_fn=lambda: [{"name": "Mic", "max_input_channels": 1, "max_output_channels": 1}],
    )
    assert ok is False
    assert f"[PASS] Chat model available: {cfg.model}" in report
    assert f"[FAIL] Embed model missing: {cfg.embed_model}" in report


def test_doctor_fails_when_no_audio_devices(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    ok, report = run_doctor(
        cfg,
        list_fn=lambda: {"models": [cfg.model, cfg.embed_model]},
        devices_fn=lambda: [],
    )
    assert ok is False
    assert "[FAIL] Audio devices: none found" in report


def test_doctor_fails_when_db_path_unwritable(tmp_path: Path) -> None:
    blocking_file = tmp_path / "not_a_dir"
    blocking_file.write_text("x", encoding="utf-8")

    cfg = _make_config(tmp_path)
    cfg.memory_db_path = blocking_file / "memory.db"

    ok, report = run_doctor(
        cfg,
        list_fn=lambda: {"models": [cfg.model, cfg.embed_model]},
        devices_fn=lambda: [{"name": "Mic", "max_input_channels": 1, "max_output_channels": 1}],
        ps_fn=lambda: {"models": []},
    )
    assert ok is False
    assert "[FAIL] SQLite memory_db_path not writable" in report


def test_doctor_reports_optional_tts_and_vad_paths(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    vad_file = tmp_path / "silero_vad.onnx"
    vad_file.write_bytes(b"onnx")
    cfg.vad_model_path = vad_file
    cfg.local_tts_model = tmp_path / "missing_tts.onnx"

    ok, report = run_doctor(
        cfg,
        list_fn=lambda: {"models": [cfg.model, cfg.embed_model]},
        devices_fn=lambda: [{"name": "Mic", "max_input_channels": 1, "max_output_channels": 1}],
        ps_fn=lambda: {"models": []},
    )
    assert ok is True
    assert "local_tts_model=" in report and "(missing)" in report
    assert "VAD model=" in report and "(found)" in report


def test_doctor_vram_headroom_pass_and_low_fail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_config(tmp_path)
    monkeypatch.setenv("OLLAMA_FLASH_ATTENTION", "1")
    monkeypatch.setenv("OLLAMA_KV_CACHE_TYPE", "q8_0")
    monkeypatch.setenv("OLLAMA_NUM_PARALLEL", "1")
    list_fn = lambda: {"models": [cfg.model, cfg.embed_model]}
    devices_fn = lambda: [{"name": "Mic", "max_input_channels": 1, "max_output_channels": 1}]

    ok, report = run_doctor(
        cfg, list_fn=list_fn, devices_fn=devices_fn,
        ps_fn=lambda: {"models": [{"model": cfg.model, "size": 5_000_000_000, "size_vram": 5_000_000_000}]},
        vram_info_fn=lambda: 8_000_000_000,
    )
    assert ok is True
    assert f"[PASS] {cfg.model} running 100% GPU" in report
    assert "[PASS] VRAM headroom:" in report

    low_ok, low_report = run_doctor(
        cfg, list_fn=list_fn, devices_fn=devices_fn,
        ps_fn=lambda: {"models": [{"model": cfg.model, "size": 7_800_000_000, "size_vram": 7_800_000_000}]},
        vram_info_fn=lambda: 8_000_000_000,
    )
    assert low_ok is False
    assert "[FAIL] VRAM headroom low:" in low_report


# ---------------------------------------------------------------------------
# autostart tests
# ---------------------------------------------------------------------------


def test_get_startup_dir_uses_appdata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    startup = get_startup_dir()
    assert startup == tmp_path / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"


def test_install_and_remove_startup(tmp_path: Path) -> None:
    startup_dir = tmp_path / "Startup"
    py_exe = Path(r"D:\beyond\.venv\Scripts\pythonw.exe")
    script = Path(r"D:\beyond\beyond\app.py")

    launcher = install_startup(py_exe, script, startup_dir=startup_dir)
    assert launcher == startup_dir / "Beyond.bat"
    assert launcher.exists()

    text = launcher.read_text(encoding="utf-8")
    assert str(py_exe) in text
    assert str(script) in text

    msg_removed = remove_startup(startup_dir=startup_dir)
    assert "Removed" in msg_removed
    assert "Beyond.bat" in msg_removed
    assert not launcher.exists()

    msg_missing = remove_startup(startup_dir=startup_dir)
    assert "No startup launcher found" in msg_missing


# ---------------------------------------------------------------------------
# ollama_probe tests
# ---------------------------------------------------------------------------


def test_ollama_probe_extract_model_names_handles_sdk_and_dict_shapes() -> None:
    assert extract_model_names(None) == []
    assert extract_model_names({"models": None}) == []
    assert extract_model_names(["a", "b"]) == ["a", "b"]
    assert extract_model_names(
        SimpleNamespace(models=[SimpleNamespace(model="qwen3.5:4b"), {"model": "nomic"}, "raw"])
    ) == ["qwen3.5:4b", "nomic", "raw"]


def test_ollama_probe_has_model_matches_exact_and_latest() -> None:
    names = ["qwen3.5:4b", "nomic-embed-text:latest"]
    assert has_model(names, "qwen3.5:4b") is True
    assert has_model(names, "nomic-embed-text") is True
    assert has_model(names, "  ") is False
    assert has_model(names, "missing") is False


def test_ollama_probe_extract_capabilities_and_running_models() -> None:
    assert extract_capabilities({"capabilities": ["tools", "thinking"]}) == ["tools", "thinking"]
    assert extract_capabilities(SimpleNamespace(capabilities=["completion"])) == ["completion"]
    assert extract_capabilities(None) == []

    ps_obj = SimpleNamespace(
        models=[
            SimpleNamespace(model="qwen3.5:4b", size=4_000, size_vram=4_000),
            {"model": "embed", "size": 1_000, "size_vram": 0},
        ]
    )
    assert extract_running_models(ps_obj) == [
        RunningModel(model="qwen3.5:4b", size=4_000, size_vram=4_000),
        RunningModel(model="embed", size=1_000, size_vram=0),
    ]
    assert extract_running_models({"models": None}) == []
