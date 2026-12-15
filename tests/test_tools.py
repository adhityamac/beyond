"""Unit tests for beyond.tools.* modules and registry."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from beyond.jobs import JobManager
from beyond.timers import TimerManager
from beyond.tools import apps as apps_mod
from beyond.tools import clipboard as clipboard_mod
from beyond.tools import system as system_mod
from beyond.tools.registry import build_tool_registry


# ------------------------- apps & sandbox -------------------------

def test_open_app_whitelist_and_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    popen_mock = MagicMock()
    monkeypatch.setattr(apps_mod.subprocess, "Popen", popen_mock)

    open_app, _, _, _ = apps_mod.make_app_tools(
        {"notepad": "notepad", "vscode": "code"},
        [],
    )

    assert open_app("Notepad") == "Opened Notepad."
    popen_mock.assert_called_once_with(["notepad"], shell=False)

    rejected = open_app("notepad && calc")
    assert "Unknown app" in rejected
    assert popen_mock.call_count == 1


def test_open_app_falls_back_to_startfile_on_file_not_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    popen_mock = MagicMock(side_effect=FileNotFoundError("not on PATH"))
    startfile_mock = MagicMock()
    monkeypatch.setattr(apps_mod.subprocess, "Popen", popen_mock)
    monkeypatch.setattr(apps_mod.os, "startfile", startfile_mock, raising=False)

    open_app, _, _, _ = apps_mod.make_app_tools({"chrome": "chrome"}, [])
    assert open_app("chrome") == "Opened chrome."
    startfile_mock.assert_called_once_with("chrome")


def test_search_web_opens_encoded_url(monkeypatch: pytest.MonkeyPatch) -> None:
    web_mock = MagicMock()
    monkeypatch.setattr(apps_mod.webbrowser, "open", web_mock)

    _, search_web, _, _ = apps_mod.make_app_tools({}, [])
    res = search_web("python pathlib relative_to")
    assert "Opened search results" in res
    web_mock.assert_called_once_with(
        "https://www.google.com/search?q=python+pathlib+relative_to"
    )
    assert "provide a search query" in search_web("   ")


def test_find_file_respects_allowed_dirs_and_limit(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    sub = allowed / "nested"
    outside = tmp_path / "secret"
    sub.mkdir(parents=True)
    outside.mkdir(parents=True)

    (allowed / "Report_Q1.txt").write_text("ok", encoding="utf-8")
    (sub / "report_q2.txt").write_text("ok", encoding="utf-8")
    (sub / "report_q3.txt").write_text("ok", encoding="utf-8")
    (outside / "report_secret.txt").write_text("nope", encoding="utf-8")

    _, _, find_file, _ = apps_mod.make_app_tools({}, [allowed])

    res = find_file("REPORT", max_results=2)
    lines = res.splitlines()[1:]
    assert len(lines) == 2
    assert all("secret" not in line for line in lines)

    none_res = find_file("secret")
    assert "No files matching" in none_res


def test_open_path_allows_inside_and_rejects_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    allowed = tmp_path / "docs"
    allowed.mkdir()
    inside_file = allowed / "notes.txt"
    inside_file.write_text("hello", encoding="utf-8")

    outside = tmp_path / "outside"
    outside.mkdir()
    outside_file = outside / "passwords.txt"
    outside_file.write_text("secret", encoding="utf-8")

    startfile_mock = MagicMock()
    monkeypatch.setattr(apps_mod.os, "startfile", startfile_mock, raising=False)

    _, _, _, open_path = apps_mod.make_app_tools({}, [allowed])

    ok_res = open_path(str(inside_file))
    assert ok_res.startswith("Opened ")
    startfile_mock.assert_called_once_with(str(inside_file.resolve()))

    traversal = str(allowed / ".." / "outside" / "passwords.txt")
    denied_traversal = open_path(traversal)
    assert "Access denied" in denied_traversal

    denied_outside = open_path(str(outside_file))
    assert "Access denied" in denied_outside

    missing = open_path(str(allowed / "missing.txt"))
    assert "Path not found" in missing
    assert startfile_mock.call_count == 1


# ------------------------- clipboard -------------------------

def test_clipboard_read_success_empty_and_locked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user32 = MagicMock()
    kernel32 = MagicMock()
    monkeypatch.setattr(clipboard_mod, "_get_win32_libs", lambda: (user32, kernel32))

    # Locked clipboard
    user32.OpenClipboard.return_value = 0
    assert "locked" in clipboard_mod.clipboard_read().lower()

    # Empty / unavailable format
    user32.OpenClipboard.return_value = 1
    user32.IsClipboardFormatAvailable.return_value = 0
    assert "empty" in clipboard_mod.clipboard_read().lower()
    user32.CloseClipboard.assert_called()

    # Valid Unicode text
    user32.IsClipboardFormatAvailable.return_value = 1
    user32.GetClipboardData.return_value = 1234
    kernel32.GlobalLock.return_value = 5678
    monkeypatch.setattr(clipboard_mod.ctypes, "wstring_at", lambda ptr: "hello world")

    assert clipboard_mod.clipboard_read() == "hello world"
    kernel32.GlobalUnlock.assert_called_with(1234)


def test_clipboard_write_success_and_locked(monkeypatch: pytest.MonkeyPatch) -> None:
    user32 = MagicMock()
    kernel32 = MagicMock()
    monkeypatch.setattr(clipboard_mod, "_get_win32_libs", lambda: (user32, kernel32))
    memmove_mock = MagicMock()
    monkeypatch.setattr(clipboard_mod.ctypes, "memmove", memmove_mock)

    kernel32.GlobalAlloc.return_value = 111
    kernel32.GlobalLock.return_value = 222
    user32.OpenClipboard.return_value = 1
    user32.SetClipboardData.return_value = 111

    res = clipboard_mod.clipboard_write("abc")
    assert "Copied 3 characters" in res
    user32.EmptyClipboard.assert_called_once()
    user32.SetClipboardData.assert_called_once_with(clipboard_mod.CF_UNICODETEXT, 111)
    user32.CloseClipboard.assert_called_once()
    kernel32.GlobalFree.assert_not_called()

    # Locked on write frees allocated handle
    user32.OpenClipboard.return_value = 0
    locked_res = clipboard_mod.clipboard_write("abc")
    assert "locked" in locked_res.lower()
    kernel32.GlobalFree.assert_called_once_with(111)


# ------------------------- system tools -------------------------

def test_system_status_formats_psutil_data(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(system_mod.psutil, "cpu_percent", lambda interval=0.1: 23.4)
    monkeypatch.setattr(
        system_mod.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(percent=52.0, used=8 * 1024**3, total=16 * 1024**3),
    )
    monkeypatch.setattr(
        system_mod.psutil,
        "sensors_battery",
        lambda: SimpleNamespace(percent=87.0, power_plugged=True),
    )
    monkeypatch.setattr(
        system_mod.psutil,
        "net_if_stats",
        lambda: {
            "Wi-Fi": SimpleNamespace(isup=True),
            "Loopback Pseudo-Interface 1": SimpleNamespace(isup=True),
            "Ethernet": SimpleNamespace(isup=False),
        },
    )

    out = system_mod.system_status()
    assert "CPU usage is 23%" in out
    assert "RAM usage is 52%" in out
    assert "87% (plugged in)" in out
    assert "Wi-Fi" in out
    assert "Loopback" not in out


def test_volume_control_actions_and_com_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    co_init = MagicMock()
    co_uninit = MagicMock()
    monkeypatch.setattr(system_mod.comtypes, "CoInitialize", co_init)
    monkeypatch.setattr(system_mod.comtypes, "CoUninitialize", co_uninit)

    endpoint = MagicMock()
    endpoint.GetMasterVolumeLevelScalar.return_value = 0.40
    endpoint.GetMute.return_value = 0
    speaker_dev = SimpleNamespace(EndpointVolume=endpoint)
    monkeypatch.setattr(system_mod.AudioUtilities, "GetSpeakers", lambda: speaker_dev)

    assert system_mod.volume_control("get") == "Volume is at 40%."
    assert system_mod.volume_control("set", 75) == "Volume set to 75%."
    endpoint.SetMasterVolumeLevelScalar.assert_called_with(0.75, None)

    assert system_mod.volume_control("up") == "Volume increased to 50%."
    assert system_mod.volume_control("down", 15) == "Volume decreased to 25%."
    assert system_mod.volume_control("mute") == "Volume muted."
    endpoint.SetMute.assert_called_with(1, None)
    assert system_mod.volume_control("unmute") == "Volume unmuted."
    endpoint.SetMute.assert_called_with(0, None)

    assert co_init.call_count == 6
    assert co_uninit.call_count == 6

    # Even if GetSpeakers raises, CoUninitialize still runs
    monkeypatch.setattr(
        system_mod.AudioUtilities,
        "GetSpeakers",
        MagicMock(side_effect=RuntimeError("COM boom")),
    )
    err = system_mod.volume_control("get")
    assert "Could not control volume" in err
    assert co_init.call_count == 7
    assert co_uninit.call_count == 7

    assert "Unknown volume action" in system_mod.volume_control("bogus")
    assert "between 0 and 100" in system_mod.volume_control("set", 150)


def test_media_control_keybd_events(monkeypatch: pytest.MonkeyPatch) -> None:
    keybd = MagicMock()
    fake_windll = SimpleNamespace(user32=SimpleNamespace(keybd_event=keybd))
    monkeypatch.setattr(system_mod.ctypes, "windll", fake_windll, raising=False)

    assert "play_pause" in system_mod.media_control("play_pause")
    assert keybd.call_count == 2
    assert keybd.call_args_list[0].args[0] == 0xB3
    assert keybd.call_args_list[1].args[0] == 0xB3

    assert "next" in system_mod.media_control("next")
    assert keybd.call_args_list[2].args[0] == 0xB0

    assert "Unknown media action" in system_mod.media_control("eject")


def test_brightness_control_success_and_unsupported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_mock = MagicMock(return_value=SimpleNamespace(returncode=0, stdout="", stderr=""))
    monkeypatch.setattr(system_mod.subprocess, "run", run_mock)

    assert system_mod.brightness_control(60) == "Brightness set to 60%."
    cmd = run_mock.call_args.args[0]
    assert cmd[0] == "powershell"
    assert "WmiMonitorBrightnessMethods" in cmd[-1]
    assert "Brightness = 60" in cmd[-1]

    run_mock.return_value = SimpleNamespace(
        returncode=1, stdout="", stderr="Not supported"
    )
    err = system_mod.brightness_control(50)
    assert "not supported" in err.lower()

    assert "between 0 and 100" in system_mod.brightness_control(101)


def test_system_power_confirmation_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    lock_mock = MagicMock(return_value=1)
    suspend_mock = MagicMock(return_value=1)
    fake_windll = SimpleNamespace(
        user32=SimpleNamespace(LockWorkStation=lock_mock),
        powrprof=SimpleNamespace(SetSuspendState=suspend_mock),
    )
    monkeypatch.setattr(system_mod.ctypes, "windll", fake_windll, raising=False)
    run_mock = MagicMock()
    monkeypatch.setattr(system_mod.subprocess, "run", run_mock)

    # Lock executes immediately without confirmation
    assert system_mod.system_power("lock") == "Workstation locked."
    lock_mock.assert_called_once()

    # Sleep, restart, shutdown MUST refuse without confirm=True
    for action in ("sleep", "restart", "shutdown"):
        msg = system_mod.system_power(action)
        assert "confirm" in msg.lower()
    suspend_mock.assert_not_called()
    run_mock.assert_not_called()

    # With confirm=True, each executes
    assert "sleep" in system_mod.system_power("sleep", confirm=True).lower()
    suspend_mock.assert_called_once_with(0, 1, 0)

    assert "Restarting" in system_mod.system_power("restart", confirm=True)
    run_mock.assert_called_with(["shutdown", "/r", "/t", "0"], check=True)

    assert "Shutting down" in system_mod.system_power("shutdown", confirm=True)
    run_mock.assert_called_with(["shutdown", "/s", "/t", "0"], check=True)


# ------------------------- registry -------------------------

def test_build_tool_registry_contains_all_tools(tmp_path: Path) -> None:
    manager = TimerManager()

    def remember(fact: str) -> str:
        """Save fact."""
        return fact

    try:
        registry = build_tool_registry(
            apps={"notepad": "notepad"},
            allowed_dirs=[tmp_path],
            timer_manager=manager,
            memory_tools=[remember],
        )
        expected = {
            "open_app",
            "search_web",
            "find_file",
            "open_path",
            "create_folder",
            "move_file",
            "write_note",
            "delete_file",
            "clipboard_read",
            "clipboard_write",
            "system_status",
            "volume_control",
            "media_control",
            "play_spotify",
            "brightness_control",
            "system_power",
            "fetch_webpage",
            "set_timer",
            "list_timers",
            "cancel_timer",
            "remember",
            "get_active_window",
            "ui_inspect_window",
            "ui_click_control",
            "ui_type_control",
        }
        assert set(registry.keys()) == expected
        for fn in registry.values():
            assert callable(fn)
            assert fn.__doc__
    finally:
        manager.shutdown()


def test_build_tool_registry_with_vision_model_registers_inspect_screen(
    tmp_path: Path,
) -> None:
    from beyond import tools as tools_pkg

    assert callable(tools_pkg.get_active_window)
    assert callable(tools_pkg.make_vision_tools)
    assert callable(tools_pkg.make_file_extra_tools)

    manager = TimerManager()
    try:
        registry = build_tool_registry(
            apps={"notepad": "notepad"},
            allowed_dirs=[tmp_path],
            timer_manager=manager,
            vision_model="qwen3.5:4b",
        )
        assert {"get_active_window", "inspect_screen"}.issubset(registry.keys())
        for name in ("get_active_window", "inspect_screen"):
            assert callable(registry[name])
            assert registry[name].__doc__
    finally:
        manager.shutdown()


def test_build_tool_registry_accepts_proactive_tools(tmp_path: Path) -> None:
    from beyond import tools as tools_pkg

    assert callable(tools_pkg.make_proactive_tools)

    def set_dnd(enabled: bool) -> str:
        """Toggle DND."""
        return str(enabled)

    def watch_process(target: str) -> str:
        """Watch process."""
        return target

    manager = TimerManager()
    try:
        registry = build_tool_registry(
            apps={"notepad": "notepad"},
            allowed_dirs=[tmp_path],
            timer_manager=manager,
            proactive_tools=[set_dnd, watch_process],
        )
        assert registry["set_dnd"] is set_dnd
        assert registry["watch_process"] is watch_process
    finally:
        manager.shutdown()


def test_build_tool_registry_accepts_knowledge_tools(tmp_path: Path) -> None:
    from beyond import tools as tools_pkg

    assert callable(tools_pkg.make_knowledge_tools)

    def search_notes(query: str, limit: int = 5) -> str:
        """Search notes."""
        return query

    def recall_conversations(query: str) -> str:
        """Recall conversations."""
        return query

    manager = TimerManager()
    try:
        registry = build_tool_registry(
            apps={"notepad": "notepad"},
            allowed_dirs=[tmp_path],
            timer_manager=manager,
            knowledge_tools=[search_notes, recall_conversations],
        )
        assert registry["search_notes"] is search_notes
        assert registry["recall_conversations"] is recall_conversations
    finally:
        manager.shutdown()


def test_build_tool_registry_accepts_extra_tools_and_exports_fetch_webpage(
    tmp_path: Path,
) -> None:
    from beyond import tools as tools_pkg

    assert callable(tools_pkg.fetch_webpage)

    def mcp_demo_ping(host: str) -> str:
        """Ping a host via MCP."""
        return f"pong:{host}"

    manager = TimerManager()
    try:
        registry = build_tool_registry(
            apps={"notepad": "notepad"},
            allowed_dirs=[tmp_path],
            timer_manager=manager,
            extra_tools={"mcp_demo_ping": mcp_demo_ping},
        )
        assert callable(registry["fetch_webpage"])
        assert registry["fetch_webpage"].__name__ == "fetch_webpage"
        assert registry["mcp_demo_ping"] is mcp_demo_ping
    finally:
        manager.shutdown()


def test_all_registered_tools_convert_to_ollama_schemas(tmp_path: Path) -> None:
    from ollama._utils import convert_function_to_tool

    manager = TimerManager()
    try:
        registry = build_tool_registry(
            apps={"notepad": "notepad"},
            allowed_dirs=[tmp_path],
            timer_manager=manager,
            routines={"focus mode": {"apps": ["notepad"]}},
            vision_model="qwen35-abl-32k",
        )
        for name, fn in registry.items():
            schema = convert_function_to_tool(fn)
            assert schema.function.name == name
    finally:
        manager.shutdown()


def test_build_tool_registry_with_job_manager_registers_job_tools(tmp_path: Path) -> None:
    from ollama._utils import convert_function_to_tool

    timer_manager = TimerManager()
    job_manager = JobManager()
    try:
        registry = build_tool_registry(
            apps={"notepad": "notepad"},
            allowed_dirs=[tmp_path],
            timer_manager=timer_manager,
            job_manager=job_manager,
        )
        for name in ("start_job", "list_jobs", "cancel_job"):
            assert name in registry
            assert callable(registry[name])
            schema = convert_function_to_tool(registry[name])
            assert schema.function.name == name
    finally:
        job_manager.shutdown()
        timer_manager.shutdown()
