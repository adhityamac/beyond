"""Unit tests for beyond.ops_privacy (export, zip-slip-safe restore, privacy wipe)."""

from __future__ import annotations

from pathlib import Path
import zipfile

import pytest

from beyond import ops_privacy
from beyond.ops_privacy import ZipSlipError, export_data, privacy_wipe, restore_data


def _make_malicious_zip(zip_path: Path, entries: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(zip_path, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return zip_path


def test_export_data_archives_existing_and_skips_missing(tmp_path: Path) -> None:
    f1 = tmp_path / "memory.db"
    f2 = tmp_path / "nested" / "config.toml"
    f2.parent.mkdir(parents=True)
    missing = tmp_path / "does_not_exist.txt"

    f1.write_text("db-bytes", encoding="utf-8")
    f2.write_text("key = 'val'", encoding="utf-8")

    out_zip = tmp_path / "exports" / "backup.zip"
    result = export_data([f1, missing, f2], out_zip)

    assert result == out_zip
    assert out_zip.is_file()
    with zipfile.ZipFile(out_zip, "r") as zf:
        assert sorted(zf.namelist()) == ["config.toml", "memory.db"]
        assert zf.read("memory.db") == b"db-bytes"
        assert zf.read("config.toml") == b"key = 'val'"


def test_restore_data_extracts_valid_archive(tmp_path: Path) -> None:
    src_a = tmp_path / "src" / "a.txt"
    src_b = tmp_path / "src" / "b.txt"
    src_a.parent.mkdir(parents=True)
    src_a.write_text("alpha", encoding="utf-8")
    src_b.write_text("beta", encoding="utf-8")

    archive = export_data([src_a, src_b], tmp_path / "archive.zip")
    target_dir = tmp_path / "restored"

    restored = restore_data(archive, target_dir)

    expected_a = (target_dir / "a.txt").resolve()
    expected_b = (target_dir / "b.txt").resolve()
    assert sorted(restored) == sorted([expected_a, expected_b])
    assert expected_a.read_text(encoding="utf-8") == "alpha"
    assert expected_b.read_text(encoding="utf-8") == "beta"


@pytest.mark.parametrize(
    "bad_member",
    [
        "../../evil.txt",
        r"..\..\evil.txt",
        "sub/../../../evil.txt",
        "/etc/passwd",
        r"\Windows\System32\evil.dll",
        r"C:\evil.txt",
        "D:evil.txt",
    ],
)
def test_restore_data_rejects_zip_slip(tmp_path: Path, bad_member: str) -> None:
    archive = _make_malicious_zip(
        tmp_path / "evil.zip",
        {
            "safe.txt": b"ok",
            bad_member: b"pwned",
        },
    )
    target_dir = tmp_path / "target"

    with pytest.raises(ZipSlipError):
        restore_data(archive, target_dir)

    # Validation must happen before any extraction occurs.
    assert not (target_dir / "safe.txt").exists()


def test_privacy_wipe_dry_run_does_not_delete(tmp_path: Path) -> None:
    f1 = tmp_path / "secret.txt"
    missing = tmp_path / "missing.txt"
    f1.write_text("sensitive", encoding="utf-8")

    report = privacy_wipe([f1, missing])

    assert report == {
        "dry_run": True,
        "targets": [str(f1)],
        "deleted": [],
    }
    assert f1.exists()


def test_privacy_wipe_confirm_uses_trash_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f1 = tmp_path / "history.json"
    f1.write_text("{}", encoding="utf-8")
    trashed: list[Path] = []

    def fake_trash(path: Path) -> Path:
        trashed.append(path)
        path.unlink()
        return path

    monkeypatch.setattr(ops_privacy, "trash_file", fake_trash)

    report = privacy_wipe([f1], confirm=True)

    assert report == {
        "dry_run": False,
        "targets": [str(f1)],
        "deleted": [str(f1)],
    }
    assert trashed == [f1]
    assert not f1.exists()


def test_privacy_wipe_confirm_falls_back_to_unlink_on_trash_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f1 = tmp_path / "voice.wav"
    f1.write_bytes(b"RIFF")

    def broken_trash(path: Path) -> Path:
        raise OSError("recycle bin disabled")

    monkeypatch.setattr(ops_privacy, "trash_file", broken_trash)

    report = privacy_wipe([f1], confirm=True)

    assert report == {
        "dry_run": False,
        "targets": [str(f1)],
        "deleted": [str(f1)],
    }
    assert not f1.exists()
