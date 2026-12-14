"""Tests for beyond.tools.coding sandboxed coding agent tools."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from unittest.mock import MagicMock

import pytest

from beyond.tools.coding import make_coding_tools
from beyond.tools.meta import get_tool_meta


def _setup_project(tmp_path: Path):
    project = tmp_path / "proj"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("TOP_SECRET", encoding="utf-8")
    backup_dir = tmp_path / "backups"

    (project / ".git").mkdir()
    (project / ".git" / "config").write_text("git-internal", encoding="utf-8")
    (project / ".venv").mkdir()
    (project / ".venv" / "pyvenv.cfg").write_text("venv-internal", encoding="utf-8")
    (project / "__pycache__").mkdir()
    (project / "__pycache__" / "mod.cpython-312.pyc").write_text("pyc", encoding="utf-8")

    src = project / "src"
    src.mkdir()
    (src / "app.py").write_text(
        "def greet(name: str) -> str:\n"
        "    return f'Hello, {name}!'\n"
        "\n"
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n",
        encoding="utf-8",
    )
    (project / "README.md").write_text("# Demo Project\n", encoding="utf-8")

    tools = make_coding_tools([project], backup_dir=backup_dir)
    by_name = {fn.__name__: fn for fn in tools}
    return project, outside, backup_dir, by_name


def test_tool_metadata(tmp_path: Path) -> None:
    _, _, _, tools = _setup_project(tmp_path)
    assert set(tools) == {"code_tree", "code_search", "code_read", "code_patch", "run_tests"}

    expected = {
        "code_tree": (0, "coding", 10.0),
        "code_search": (0, "coding", 10.0),
        "code_read": (0, "coding", 10.0),
        "code_patch": (1, "coding", 15.0),
        "run_tests": (1, "coding", 30.0),
    }
    for name, (tier, group, timeout) in expected.items():
        meta = get_tool_meta(tools[name])
        assert meta is not None
        assert (meta.tier, meta.group, meta.timeout) == (tier, group, timeout)


@pytest.mark.parametrize(
    "bad_path",
    [
        "../outside",
        "../outside/secret.txt",
        "src/../../outside/secret.txt",
        r"\\server\share\file.txt",
        "CON",
        "src/app.py:stream",
        "",
        "bad\x00path",
    ],
)
def test_sandbox_escape_rejected_across_tools(tmp_path: Path, bad_path: str) -> None:
    _, outside, _, tools = _setup_project(tmp_path)
    abs_outside = str(outside / "secret.txt")

    for target in (bad_path, abs_outside):
        assert "Access denied" in tools["code_tree"](target)
        assert "Access denied" in tools["code_search"]("SECRET", target)
        assert "Access denied" in tools["code_read"](target)
        assert "Access denied" in tools["code_patch"](target, "a", "b")
        assert "Access denied" in tools["run_tests"](target)


def test_code_tree_skips_ignored_dirs_and_respects_depth(tmp_path: Path) -> None:
    _, _, _, tools = _setup_project(tmp_path)
    tree = tools["code_tree"](".", max_depth=3)

    assert "proj/" in tree
    assert "src/" in tree
    assert "app.py" in tree
    assert "README.md" in tree
    assert ".git" not in tree
    assert ".venv" not in tree
    assert "__pycache__" not in tree

    shallow = tools["code_tree"](".", max_depth=1)
    assert "src/" in shallow
    assert "app.py" not in shallow


def test_code_search_regex_literal_and_skip_dirs(tmp_path: Path) -> None:
    project, _, _, tools = _setup_project(tmp_path)
    res = tools["code_search"](r"def \w+\(")
    assert "src/app.py:1: def greet" in res
    assert "src/app.py:4: def add" in res

    # Should not search inside .git / .venv / __pycache__
    assert "No matches" in tools["code_search"]("git-internal")
    assert "No matches" in tools["code_search"]("venv-internal")

    # Invalid regex falls back to literal substring search
    (project / "notes.txt").write_text("value = items[0\n", encoding="utf-8")
    lit = tools["code_search"]("items[0")
    assert "notes.txt:1: value = items[0" in lit

    # Respects max_results
    capped = tools["code_search"]("def ", max_results=1)
    assert len(capped.splitlines()) == 1


def test_code_read_bounded_lines(tmp_path: Path) -> None:
    project, _, _, tools = _setup_project(tmp_path)
    (project / "many.txt").write_text(
        "\n".join(f"line-{i}" for i in range(1, 31)),
        encoding="utf-8",
    )

    out = tools["code_read"]("many.txt", start_line=5, end_line=8)
    assert "[many.txt lines 5-8 of 30]" in out
    assert "5: line-5" in out
    assert "8: line-8" in out
    assert "4: line-4" not in out
    assert "9: line-9" not in out

    assert "Not found" in tools["code_read"]("missing.txt")
    assert "Not a file" in tools["code_read"]("src")


def test_code_patch_rejects_over_200_lines_and_invalid_targets(tmp_path: Path) -> None:
    project, _, _, tools = _setup_project(tmp_path)
    big_target = "\n".join(f"line {i}" for i in range(201))
    res_target = tools["code_patch"]("src/app.py", big_target, "x")
    assert "Patch rejected" in res_target
    assert "200 lines" in res_target

    res_repl = tools["code_patch"]("src/app.py", "def greet", big_target)
    assert "Patch rejected" in res_repl
    assert "200 lines" in res_repl

    assert "Patch failed" in tools["code_patch"]("src/app.py", "NON_EXISTENT", "x")

    (project / "dup.txt").write_text("dup\ndup\n", encoding="utf-8")
    ambiguous = tools["code_patch"]("dup.txt", "dup", "one")
    assert "matched 2 times" in ambiguous


def test_code_patch_applies_atomically_with_backup(tmp_path: Path) -> None:
    project, _, backup_dir, tools = _setup_project(tmp_path)
    app_file = project / "src" / "app.py"
    original = app_file.read_text(encoding="utf-8")

    res = tools["code_patch"](
        "src/app.py",
        "    return a + b",
        "    return a + b + 1",
    )
    assert "Patched" in res
    updated = app_file.read_text(encoding="utf-8")
    assert "return a + b + 1" in updated
    assert "return a + b\n" not in updated

    backups = list(backup_dir.glob("app.*.py.bak"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == original


def test_run_tests_allowlist_and_mocked_subprocess(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, _, _, tools = _setup_project(tmp_path)

    for bad_runner in ("bash", "python", "pytest -k foo", "rm"):
        res = tools["run_tests"](".", runner=bad_runner)
        assert "Rejected" in res

    calls: list[tuple[list[str], dict]] = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return MagicMock(returncode=0, stdout="1 passed", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    out = tools["run_tests"](".", runner="pytest")
    assert "Exit code 0" in out
    assert "1 passed" in out
    assert len(calls) == 1
    cmd, kwargs = calls[0]
    assert cmd == [sys.executable, "-m", "pytest"]
    assert kwargs["cwd"] == project.resolve()
    assert kwargs["capture_output"] is True
    assert kwargs["text"] is True
    assert kwargs["timeout"] == 25
    assert kwargs["shell"] is False

    def fake_timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="pytest", timeout=25)

    monkeypatch.setattr(subprocess, "run", fake_timeout)
    timed_out = tools["run_tests"](".", runner="unittest")
    assert "timed out" in timed_out.lower()


def test_run_tests_real_unittest(tmp_path: Path) -> None:
    project, _, _, tools = _setup_project(tmp_path)
    (project / "test_sample.py").write_text(
        "import unittest\n\n"
        "class SampleTest(unittest.TestCase):\n"
        "    def test_ok(self):\n"
        "        self.assertEqual(1 + 1, 2)\n",
        encoding="utf-8",
    )
    out = tools["run_tests"](".", runner="unittest")
    assert "Exit code 0" in out
    assert "OK" in out
