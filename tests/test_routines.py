"""Unit tests for beyond.tools.routines and registry integration."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from beyond.timers import TimerManager
from beyond.tools.registry import build_tool_registry
from beyond.tools.routines import make_routine_tools


def test_list_routines_empty_and_populated() -> None:
    list_empty, _ = make_routine_tools({}, {})
    assert list_empty() == "No routines are configured."

    list_fn, _ = make_routine_tools(
        {
            "Focus Mode": {
                "description": "Deep work setup",
                "open_apps": ["vscode"],
            },
            "Chill": {
                "volume": 30,
                "media": "play_pause",
            },
        },
        {},
    )
    out = list_fn()
    assert "focus mode (Deep work setup)" in out
    assert "chill [volume, media]" in out


def test_run_routine_executes_whitelisted_steps_and_ignores_unknown() -> None:
    open_app = MagicMock(side_effect=lambda name: f"Opened {name}.")
    volume_control = MagicMock(side_effect=lambda act, lvl=None: f"Vol {act} {lvl}")
    media_control = MagicMock(side_effect=lambda act: f"Media {act}")
    brightness_control = MagicMock(side_effect=lambda lvl: f"Brightness {lvl}%")
    snap_window = MagicMock(side_effect=lambda q, pos: f"Snapped {q} {pos}")
    set_timer = MagicMock(side_effect=lambda dur, lbl="timer": f"Timer {lbl} {dur}")
    say_fn = MagicMock()

    routines = {
        "Focus Mode": {
            "description": "Work setup",
            "open_apps": ["vscode", "spotify"],
            "volume": 25,
            "media": "play_pause",
            "brightness": 70,
            "snap": {"vscode": "left", "spotify": "right"},
            "timer": {"duration": "25m", "label": "focus"},
            "say": "Focus mode ready.",
            "shell": "rm -rf /",
        }
    }
    actions = {
        "open_app": open_app,
        "volume_control": volume_control,
        "media_control": media_control,
        "brightness_control": brightness_control,
        "snap_window": snap_window,
        "set_timer": set_timer,
    }

    _, run_routine = make_routine_tools(routines, actions, say_fn=say_fn)
    out = run_routine("focus mode")

    assert "Routine 'focus mode' completed" in out
    assert open_app.call_count == 2
    open_app.assert_any_call("vscode")
    open_app.assert_any_call("spotify")
    volume_control.assert_called_once_with("set", 25)
    media_control.assert_called_once_with("play_pause")
    brightness_control.assert_called_once_with(70)
    snap_window.assert_any_call("vscode", "left")
    snap_window.assert_any_call("spotify", "right")
    set_timer.assert_called_once_with("25m", "focus")
    say_fn.assert_called_once_with("Focus mode ready.")
    assert "Ignored unsupported step 'shell'" in out


def test_run_routine_variants_and_error_handling() -> None:
    volume_control = MagicMock(return_value="Volume muted.")
    set_timer = MagicMock(return_value="Timer set.")
    snap_window = MagicMock(side_effect=RuntimeError("no display"))

    routines = {
        "quick": {
            "volume": "mute",
            "timer": "10m",
            "snap": [("chrome", "maximize")],
            "say": "Done.",
        },
        "bad_action": {
            "media": "play_pause",
        },
    }
    actions = {
        "volume_control": volume_control,
        "set_timer": set_timer,
        "snap_window": snap_window,
    }

    _, run_routine = make_routine_tools(routines, actions, say_fn=None)
    res = run_routine("QUICK")
    assert "Volume muted." in res
    assert "Timer set." in res
    assert "Error in snap: no display" in res
    assert "Said: Done." in res
    volume_control.assert_called_once_with("mute")
    set_timer.assert_called_once_with("10m")

    missing_action_res = run_routine("bad_action")
    assert "Action 'media_control' is not available." in missing_action_res

    unknown_res = run_routine("nonexistent")
    assert "Unknown routine 'nonexistent'" in unknown_res

    empty_res = run_routine("  ")
    assert "Please specify a routine name" in empty_res


def test_build_tool_registry_with_routines_registers_windows_and_routines(
    tmp_path: Path,
) -> None:
    manager = TimerManager()
    spoken: list[str] = []
    try:
        registry = build_tool_registry(
            apps={"notepad": "notepad"},
            allowed_dirs=[tmp_path],
            timer_manager=manager,
            routines={"morning": {"say": "Good morning!"}},
            say_fn=spoken.append,
        )
        expected_new = {
            "list_windows",
            "focus_window",
            "snap_window",
            "close_window",
            "list_routines",
            "run_routine",
        }
        assert expected_new.issubset(registry.keys())
        for fn in registry.values():
            assert callable(fn)
            assert fn.__doc__

        assert "morning" in registry["list_routines"]()
        res = registry["run_routine"]("morning")
        assert "Said: Good morning!" in res
        assert spoken == ["Good morning!"]
    finally:
        manager.shutdown()
