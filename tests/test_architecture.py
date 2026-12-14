"""Architecture enforcement tests for Beyond."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BEYOND_DIR = REPO_ROOT / "beyond"
CORE_DIR = BEYOND_DIR / "core"
PORTS_FILE = BEYOND_DIR / "ports.py"

FORBIDDEN_CORE_IMPORTS = (
    "beyond.adapters",
    "beyond.agent",
    "beyond.tools",
    "beyond.plugins",
    "beyond.memory",
    "beyond.safety",
    "beyond.proactive",
    "beyond.knowledge",
    "beyond.app",
    "beyond.cli",
    "beyond.brain",
    "beyond.voice_in",
    "beyond.voice_out",
)

SUBPROCESS_FUNCS = frozenset(
    {"run", "Popen", "call", "check_call", "check_output", "getoutput", "getstatusoutput"}
)


def _iter_py_files(directory: Path) -> list[Path]:
    return sorted(p for p in directory.rglob("*.py") if "__pycache__" not in p.parts)


def _parse_ast(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _resolve_relative_import(file_path: Path, level: int, module: str | None) -> str:
    rel_parts = file_path.relative_to(REPO_ROOT).with_suffix("").parts
    pkg_parts = rel_parts[:-1]  # strip filename
    if level > len(pkg_parts):
        return module or ""
    base_parts = pkg_parts[: len(pkg_parts) - (level - 1)]
    if module:
        return ".".join((*base_parts, module))
    return ".".join(base_parts)


def _matches_prefix(name: str, prefixes: tuple[str, ...]) -> bool:
    return any(name == prefix or name.startswith(f"{prefix}.") for prefix in prefixes)


def _iter_imported_modules(tree: ast.Module, file_path: Path) -> list[tuple[int, str]]:
    """Return (lineno, full_module_name) pairs for all imports in an AST."""
    results: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                results.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                base = node.module or ""
            else:
                base = _resolve_relative_import(file_path, node.level, node.module)

            if base == "beyond":
                for alias in node.names:
                    results.append((node.lineno, f"beyond.{alias.name}"))
            elif base:
                results.append((node.lineno, base))
    return results


def test_core_imports_nothing_outside_core() -> None:
    """Every module under beyond/core/ must not import higher layers or adapters."""
    assert CORE_DIR.is_dir(), f"Missing core directory: {CORE_DIR}"
    violations: list[str] = []

    for py_file in _iter_py_files(CORE_DIR):
        tree = _parse_ast(py_file)
        rel_path = py_file.relative_to(REPO_ROOT)
        for lineno, mod in _iter_imported_modules(tree, py_file):
            if _matches_prefix(mod, FORBIDDEN_CORE_IMPORTS):
                violations.append(f"{rel_path}:{lineno} imports forbidden module {mod!r}")

    assert not violations, "Core layer boundary violations:\n" + "\n".join(violations)


def test_no_shell_true_anywhere_in_beyond() -> None:
    """No subprocess.* call anywhere under beyond/ may pass shell=True."""
    assert BEYOND_DIR.is_dir(), f"Missing beyond directory: {BEYOND_DIR}"
    violations: list[str] = []

    for py_file in _iter_py_files(BEYOND_DIR):
        tree = _parse_ast(py_file)
        rel_path = py_file.relative_to(REPO_ROOT)

        subprocess_aliases: set[str] = set()
        direct_funcs: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "subprocess":
                        subprocess_aliases.add(alias.asname or "subprocess")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "subprocess":
                for alias in node.names:
                    if alias.name in SUBPROCESS_FUNCS:
                        direct_funcs.add(alias.asname or alias.name)

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            is_subprocess_call = False
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.value.id in subprocess_aliases:
                    is_subprocess_call = True
            elif isinstance(node.func, ast.Name) and node.func.id in direct_funcs:
                is_subprocess_call = True

            if not is_subprocess_call:
                continue

            for kw in node.keywords:
                if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    violations.append(f"{rel_path}:{node.lineno} passes shell=True to subprocess")

    assert not violations, "shell=True violations found:\n" + "\n".join(violations)


def test_ports_only_imports_core_and_stdlib() -> None:
    """beyond/ports.py may only import stdlib/typing and beyond.core.*."""
    assert PORTS_FILE.is_file(), f"Missing ports file: {PORTS_FILE}"
    tree = _parse_ast(PORTS_FILE)
    allowed_stdlib = sys.stdlib_module_names | {"__future__"}
    violations: list[str] = []

    for lineno, mod in _iter_imported_modules(tree, PORTS_FILE):
        top = mod.split(".")[0]
        is_stdlib = top in allowed_stdlib
        is_core = mod == "beyond.core" or mod.startswith("beyond.core.")
        if not (is_stdlib or is_core):
            violations.append(f"beyond/ports.py:{lineno} imports disallowed module {mod!r}")

    assert not violations, "ports.py import violations:\n" + "\n".join(violations)
