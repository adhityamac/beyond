"""Unit tests for scripts/regress.py and Start Beyond.cmd."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil
import subprocess
import time
from types import SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
REGRESS_PATH = REPO_ROOT / "scripts" / "regress.py"
START_CMD_PATH = REPO_ROOT / "Start Beyond.cmd"


def _load_regress_module() -> Any:
    spec = importlib.util.spec_from_file_location("beyond_regress", REGRESS_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeOllamaClient:
    def __init__(
        self,
        *,
        embed_resp: Any = None,
        chat_resp: Any = None,
        embed_exc: Exception | None = None,
        chat_exc: Exception | None = None,
        delay: float = 0.0,
    ) -> None:
        self.embed_resp = embed_resp or {"embeddings": [[0.1, 0.2, 0.3]]}
        self.chat_resp = chat_resp or SimpleNamespace(
            message=SimpleNamespace(content="OK")
        )
        self.embed_exc = embed_exc
        self.chat_exc = chat_exc
        self.delay = delay
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def embed(self, **kwargs: Any) -> Any:
        self.calls.append(("embed", kwargs))
        if self.delay:
            time.sleep(self.delay)
        if self.embed_exc is not None:
            raise self.embed_exc
        return self.embed_resp

    def chat(self, **kwargs: Any) -> Any:
        self.calls.append(("chat", kwargs))
        if self.delay:
            time.sleep(self.delay)
        if self.chat_exc is not None:
            raise self.chat_exc
        return self.chat_resp


def test_run_regression_live_success(capsys: pytest.CaptureFixture[str]) -> None:
    regress = _load_regress_module()
    cmds: list[list[str]] = []
    client = _FakeOllamaClient()

    rc = regress.run_regression(
        offline=False,
        timeout=5.0,
        python_exe="py.exe",
        run_cmd=lambda cmd: cmds.append(cmd) or 0,
        client_factory=lambda _t: client,
    )

    assert rc == 0
    assert cmds == [
        ["py.exe", "-m", "beyond", "check"],
        ["py.exe", "-m", "beyond", "doctor"],
    ]
    assert [name for name, _ in client.calls] == ["embed", "chat"]
    assert client.calls[0][1]["options"] == {"num_gpu": 0}
    out = capsys.readouterr().out
    assert "[PASS] Ollama smoke" in out


def test_run_regression_offline_skips_ollama(capsys: pytest.CaptureFixture[str]) -> None:
    regress = _load_regress_module()
    cmds: list[list[str]] = []

    def _fail_factory(_t: float) -> Any:
        raise AssertionError("client_factory must not be called in --offline mode")

    rc = regress.run_regression(
        offline=True,
        python_exe="py.exe",
        run_cmd=lambda cmd: cmds.append(cmd) or 0,
        client_factory=_fail_factory,
    )

    assert rc == 0
    assert cmds == [
        ["py.exe", "-m", "beyond", "check"],
        ["py.exe", "-m", "beyond", "--doctor", "--quick"],
    ]
    assert "[SKIP]" in capsys.readouterr().out


def test_run_regression_stops_on_check_failure() -> None:
    regress = _load_regress_module()
    cmds: list[list[str]] = []

    def _run_cmd(cmd: list[str]) -> int:
        cmds.append(cmd)
        return 3

    rc = regress.run_regression(
        python_exe="py.exe",
        run_cmd=_run_cmd,
        client_factory=lambda _t: _FakeOllamaClient(),
    )

    assert rc == 3
    assert cmds == [["py.exe", "-m", "beyond", "check"]]


def test_run_regression_stops_on_doctor_failure() -> None:
    regress = _load_regress_module()
    cmds: list[list[str]] = []

    def _run_cmd(cmd: list[str]) -> int:
        cmds.append(cmd)
        return 1 if "doctor" in cmd else 0

    def _fail_factory(_t: float) -> Any:
        raise AssertionError("client_factory must not be called when doctor fails")

    rc = regress.run_regression(
        python_exe="py.exe",
        run_cmd=_run_cmd,
        client_factory=_fail_factory,
    )

    assert rc == 1
    assert len(cmds) == 2


def test_run_regression_live_fails_on_ollama_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    regress = _load_regress_module()
    client = _FakeOllamaClient(embed_exc=ConnectionError("connection refused"))

    rc = regress.run_regression(
        offline=False,
        timeout=2.0,
        python_exe="py.exe",
        run_cmd=lambda _cmd: 0,
        client_factory=lambda _t: client,
    )

    assert rc == 1
    assert "[FAIL] Ollama smoke check failed" in capsys.readouterr().err


def test_run_ollama_smoke_timeout() -> None:
    regress = _load_regress_module()
    client = _FakeOllamaClient(delay=0.4)

    t0 = time.monotonic()
    ok, msg = regress.run_ollama_smoke(
        timeout=0.05,
        client_factory=lambda _t: client,
        chat_model="qwen3:8b",
        embed_model="nomic-embed-text",
    )
    elapsed = time.monotonic() - t0

    assert not ok
    assert "timed out" in msg
    assert elapsed < 0.35


def test_run_ollama_smoke_rejects_empty_responses() -> None:
    regress = _load_regress_module()

    ok_embed, msg_embed = regress.run_ollama_smoke(
        client_factory=lambda _t: _FakeOllamaClient(embed_resp={"embeddings": []}),
        chat_model="qwen3:8b",
        embed_model="nomic-embed-text",
    )
    assert not ok_embed
    assert "empty embeddings" in msg_embed

    ok_chat, msg_chat = regress.run_ollama_smoke(
        client_factory=lambda _t: _FakeOllamaClient(
            chat_resp={"message": {"content": "   "}}
        ),
        chat_model="qwen3:8b",
        embed_model="nomic-embed-text",
    )
    assert not ok_chat
    assert "empty response" in msg_chat


def test_default_run_command_uses_shell_false(monkeypatch: pytest.MonkeyPatch) -> None:
    regress = _load_regress_module()
    seen: dict[str, Any] = {}

    def _fake_run(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        seen["cmd"] = cmd
        seen["kwargs"] = kwargs
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", _fake_run)
    rc = regress._default_run_command(["python", "-m", "beyond", "check"])

    assert rc == 0
    assert seen["cmd"] == ["python", "-m", "beyond", "check"]
    assert seen["kwargs"]["shell"] is False
    assert seen["kwargs"]["cwd"] == REPO_ROOT


def test_start_beyond_cmd_missing_venv_returns_error(tmp_path: Path) -> None:
    assert START_CMD_PATH.is_file()
    content = START_CMD_PATH.read_text(encoding="utf-8")
    assert "%~dp0" in content
    assert r".venv\Scripts\pythonw.exe" in content
    assert "-m beyond" in content

    copied = tmp_path / "Start Beyond.cmd"
    shutil.copy2(START_CMD_PATH, copied)
    proc = subprocess.run(
        ["cmd.exe", "/c", str(copied)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        shell=False,
        check=False,
    )
    assert proc.returncode == 1
    assert "Missing virtual environment" in proc.stderr
