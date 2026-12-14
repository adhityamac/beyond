"""Adversarial test suite for Beyond path sandboxing."""

from __future__ import annotations

import _winapi
from pathlib import Path
import pytest

from beyond.safety.sandbox import SandboxViolation, validate_path


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        " ",
        "   \t\n  ",
    ],
)
def test_rejects_empty_and_whitespace(tmp_path: Path, bad_path: str) -> None:
    """Empty and whitespace-only paths must be rejected."""
    with pytest.raises(SandboxViolation):
        validate_path(bad_path, [tmp_path])


@pytest.mark.parametrize(
    "bad_path",
    [
        "\x00",
        "file\x00.txt",
        "sub/dir\x00/file.txt",
    ],
)
def test_rejects_null_bytes(tmp_path: Path, bad_path: str) -> None:
    """Paths containing null bytes must be rejected."""
    with pytest.raises(SandboxViolation):
        validate_path(str(tmp_path / bad_path), [tmp_path])


@pytest.mark.parametrize(
    "unc_path",
    [
        r"\\server\share",
        r"\\server\share\file.txt",
        "//server/share",
        "//server/share/file.txt",
        r"\/server\share\file.txt",
        r"/\server\share\file.txt",
    ],
)
def test_rejects_unc_paths(tmp_path: Path, unc_path: str) -> None:
    """UNC network paths must be rejected regardless of slash style."""
    with pytest.raises(SandboxViolation):
        validate_path(unc_path, [tmp_path])


@pytest.mark.parametrize(
    "device_path",
    [
        r"\\?\C:\Windows\System32\cmd.exe",
        r"\\?\D:\beyond\file.txt",
        "//?/C:/Windows/System32",
        r"\\.\PhysicalDrive0",
        r"\\.\pipe\my_pipe",
        "//./NUL",
        r"\\?\UNC\server\share\file.txt",
    ],
)
def test_rejects_win32_device_and_extended_prefixes(
    tmp_path: Path, device_path: str
) -> None:
    """Win32 device and extended-length prefixes must be rejected."""
    with pytest.raises(SandboxViolation):
        validate_path(device_path, [tmp_path])


@pytest.mark.parametrize(
    "ads_suffix",
    [
        "file.txt:stream",
        "file.txt:Zone.Identifier",
        "file.txt::$DATA",
        "sub:stream/file.txt",
        ":hidden",
    ],
)
def test_rejects_alternate_data_streams(tmp_path: Path, ads_suffix: str) -> None:
    """Any colon after the drive prefix (ADS) must be rejected."""
    with pytest.raises(SandboxViolation):
        validate_path(f"{tmp_path}\\{ads_suffix}", [tmp_path])


def test_rejects_relative_ads_without_drive(tmp_path: Path) -> None:
    """Relative path containing a colon (ADS) must be rejected."""
    with pytest.raises(SandboxViolation):
        validate_path("foo.txt:stream", [tmp_path])


@pytest.mark.parametrize(
    "reserved",
    [
        "CON",
        "con",
        "Con",
        "PRN",
        "AUX",
        "NUL",
        "nul",
        "COM1",
        "com5",
        "COM9",
        "LPT1",
        "lpt4",
        "LPT9",
        "CON.txt",
        "nul.log",
        "aux.tar.gz",
        "COM1.py",
        "LPT2.dat",
        "sub/CON/file.txt",
        "sub/NUL.txt",
    ],
)
def test_rejects_reserved_windows_device_names(
    tmp_path: Path, reserved: str
) -> None:
    """Windows reserved device names (with/without extensions or case) must fail."""
    with pytest.raises(SandboxViolation):
        validate_path(f"{tmp_path}\\{reserved}", [tmp_path])


@pytest.mark.parametrize(
    "trailing",
    [
        "CON .txt",
        "CON.",
        "NUL .",
        "file.txt ",
        "file.txt.",
        "file...",
        "sub /file.txt",
        "sub./file.txt",
    ],
)
def test_rejects_trailing_dots_and_spaces(tmp_path: Path, trailing: str) -> None:
    """Segments with trailing dots or spaces must be rejected."""
    with pytest.raises(SandboxViolation):
        validate_path(f"{tmp_path}\\{trailing}", [tmp_path])


@pytest.mark.parametrize(
    "traversal",
    [
        "..",
        "../secret.txt",
        "sub/../../secret.txt",
        r"sub\..\file.txt",
        "../outside/file.txt",
    ],
)
def test_rejects_dotdot_traversal(tmp_path: Path, traversal: str) -> None:
    """Any '..' traversal segment must be rejected."""
    with pytest.raises(SandboxViolation):
        validate_path(f"{tmp_path}\\{traversal}", [tmp_path])


@pytest.mark.parametrize(
    "short_name",
    [
        r"C:\PROGRA~1\secret.txt",
        "NONEXI~1",
        "LONGFI~1.TXT",
        "sub/DOCUME~1/file.txt",
        "~1",
        "backup~2.zip",
    ],
)
def test_rejects_8_3_short_names(tmp_path: Path, short_name: str) -> None:
    """Unresolved or escaping 8.3 short-name tilde segments must be rejected."""
    target = short_name if ":" in short_name else f"{tmp_path}\\{short_name}"
    with pytest.raises(SandboxViolation):
        validate_path(target, [tmp_path])


def test_rejects_outside_allowed_dirs(tmp_path: Path) -> None:
    """Paths outside allowed_dirs must be rejected."""
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("secret", encoding="utf-8")

    with pytest.raises(SandboxViolation):
        validate_path(secret, [allowed])


def test_rejects_empty_allowed_dirs(tmp_path: Path) -> None:
    """Empty allowed_dirs sequence must be rejected."""
    with pytest.raises(SandboxViolation):
        validate_path(tmp_path / "file.txt", [])


def test_rejects_drive_relative_path(tmp_path: Path) -> None:
    """Drive-relative paths like 'C:foo.txt' must be rejected."""
    drive = str(tmp_path)[:2]
    with pytest.raises(SandboxViolation):
        validate_path(f"{drive}relative.txt", [tmp_path])


def test_rejects_junction_escape(tmp_path: Path) -> None:
    """NTFS junction inside allowed_dir pointing outside must be rejected."""
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("top-secret", encoding="utf-8")

    junction = allowed / "escape_link"
    _winapi.CreateJunction(str(outside), str(junction))
    try:
        with pytest.raises(SandboxViolation):
            validate_path(junction / "secret.txt", [allowed])
    finally:
        junction.rmdir()


def test_rejects_realpath_vs_resolve_divergence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Escape detected by os.path.realpath alone must still be rejected."""
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    target = allowed / "file.txt"

    monkeypatch.setattr(
        "beyond.safety.sandbox.os.path.realpath",
        lambda p, *, strict=False: (
            str(outside / "escaped.txt") if str(p) == str(target) else str(p)
        ),
    )
    monkeypatch.setattr(Path, "resolve", lambda self, strict=False: self)
    with pytest.raises(SandboxViolation):
        validate_path(target, [allowed])


def test_allows_valid_nested_paths_and_case_variations(tmp_path: Path) -> None:
    """Valid nested paths, dotfiles, and case variations must succeed."""
    nested = tmp_path / "a" / "b" / "c.txt"
    nested.parent.mkdir(parents=True)
    nested.write_text("ok", encoding="utf-8")

    res_exact = validate_path(nested, [tmp_path], must_exist=True)
    assert res_exact == nested.resolve()

    res_upper = validate_path(str(nested).upper(), [tmp_path], must_exist=True)
    assert res_upper == nested.resolve()

    dotfile = validate_path(tmp_path / ".gitignore", [tmp_path], must_exist=False)
    assert dotfile == (tmp_path / ".gitignore").resolve(strict=False)


def test_must_exist_raises_file_not_found(tmp_path: Path) -> None:
    """Missing valid path raises FileNotFoundError when must_exist=True."""
    missing = tmp_path / "does_not_exist.txt"
    with pytest.raises(FileNotFoundError):
        validate_path(missing, [tmp_path], must_exist=True)
