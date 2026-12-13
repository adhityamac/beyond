"""Unit tests for beyond.app."""

from __future__ import annotations

import builtins
import importlib
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_app_module():
    """Import beyond.app, stubbing missing sibling modules temporarily if needed."""
    stub_specs: dict[str, dict[str, object]] = {
        "beyond.config": {"load_config": lambda *a, **kw: None},
        "beyond.memory": {
            "MemoryStore": object,
            "make_memory_tools": lambda *a, **kw: (),
        },
        "beyond.voice_out": {"Speaker": object},
        "beyond.voice_in": {"SpeechInput": object},
        "beyond.timers": {"TimerManager": object},
        "beyond.tools": {},
        "beyond.tools.registry": {"build_tool_registry": lambda *a, **kw: {}},
    }
    added_stubs: list[str] = []
    try:
        for mod_name, attrs in stub_specs.items():
            if mod_name in sys.modules:
                continue
            try:
                spec = importlib.util.find_spec(mod_name)
            except ModuleNotFoundError:
                spec = None
            if spec is None:
                mod = types.ModuleType(mod_name)
                if mod_name == "beyond.tools":
                    mod.__path__ = []  # type: ignore[attr-defined]
                for attr_name, attr_val in attrs.items():
                    setattr(mod, attr_name, attr_val)
                sys.modules[mod_name] = mod
                added_stubs.append(mod_name)
        return importlib.import_module("beyond.app")
    finally:
        for mod_name in added_stubs:
            sys.modules.pop(mod_name, None)


app_mod = _load_app_module()


def _fake_config(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        name="Beyond",
        model="qwen35-abl-32k",
        model_explicit=False,
        embed_model="qwen3-embedding:0.6b",
        num_ctx=32768,
        keep_alive="20m",
        max_history=20,
        hotkey="f9",
        wake_enabled=True,
        wake_word="beyond",
        voice="en-GB-RyanNeural",
        tts_rate="+5%",
        stt_size="small.en",
        sample_rate=16000,
        speech_rms=None,
        top_k_memories=6,
        memory_dedup_threshold=0.90,
        allowed_search_dirs=(tmp_path,),
        apps={"notepad": "notepad"},
        base_dir=tmp_path,
        memory_json_path=tmp_path / "memory.json",
        memory_db_path=tmp_path / "memory.db",
    )


def test_parse_args_defaults_and_flags() -> None:
    default_args = app_mod.parse_args([])
    assert default_args.text is False
    assert default_args.config is None
    assert default_args.no_wake is False
    assert default_args.list_devices is False

    parsed = app_mod.parse_args(
        ["--text", "--config", "custom.toml", "--no-wake", "--list-devices"]
    )
    assert parsed.text is True
    assert parsed.config == Path("custom.toml")
    assert parsed.no_wake is True
    assert parsed.list_devices is True


def test_main_list_devices_prints_and_exits_early(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(app_mod.sd, "query_devices", lambda: "0 Fake Mic (2 in, 0 out)")
    called = False

    def fail_load_config(*args: object, **kwargs: object) -> object:
        nonlocal called
        called = True
        raise AssertionError("load_config should not be called for --list-devices")

    monkeypatch.setattr(app_mod, "load_config", fail_load_config)

    rc = app_mod.main(["--list-devices"])

    assert rc == 0
    assert called is False
    assert "Fake Mic" in capsys.readouterr().out


def test_main_text_mode_wires_subsystems_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = _fake_config(tmp_path)
    events: list[str] = []
    hotkeys: list[tuple[str, object]] = []
    think_calls: list[str] = []

    class FakeMemoryStore:
        def __init__(self, **kwargs: object) -> None:
            events.append("memory:init")

        def close(self) -> None:
            events.append("memory:close")

    class FakeSpeaker:
        def __init__(self, **kwargs: object) -> None:
            self.spoken: list[str] = []
            events.append("speaker:init")

        def say(self, text: str) -> int:
            self.spoken.append(text)
            return 0

        def wait_idle(self) -> bool:
            return True

        def interrupt(self) -> None:
            events.append("speaker:interrupt")

        def close(self) -> None:
            events.append("speaker:close")

    class FakeTimerManager:
        def __init__(self, on_fire=None) -> None:
            self.on_fire = on_fire
            events.append("timers:init")

        def shutdown(self) -> None:
            events.append("timers:shutdown")

    class FakeBrain:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs
            events.append("brain:init")

        def think(self, history: list[dict[str, object]], text: str) -> str:
            think_calls.append(text)
            history.append({"role": "user", "content": text})
            return "ok"

    class FailSpeechInput:
        def __init__(self, **kwargs: object) -> None:
            raise AssertionError("SpeechInput must not be created in --text mode")

    monkeypatch.setattr(app_mod, "load_config", lambda config_path=None: cfg)
    monkeypatch.setattr(app_mod, "pick_model", lambda m, explicit=False: "qwen3.5:4b")
    monkeypatch.setattr(app_mod, "detect_capabilities", lambda m: (True, False))
    monkeypatch.setattr(app_mod.ollama, "generate", lambda **kw: None)
    monkeypatch.setattr(app_mod, "MemoryStore", FakeMemoryStore)
    monkeypatch.setattr(app_mod, "make_memory_tools", lambda mem: ("mem_tool",))
    monkeypatch.setattr(app_mod, "Speaker", FakeSpeaker)
    monkeypatch.setattr(app_mod, "TimerManager", FakeTimerManager)
    monkeypatch.setattr(app_mod, "build_tool_registry", lambda **kw: {"t": lambda: "x"})
    monkeypatch.setattr(app_mod, "BeyondBrain", FakeBrain)
    monkeypatch.setattr(app_mod, "SpeechInput", FailSpeechInput)
    monkeypatch.setattr(
        app_mod.keyboard, "add_hotkey", lambda key, cb: hotkeys.append((key, cb))
    )

    inputs = iter(["hello beyond", ""])

    def fake_input(_prompt: str = "") -> str:
        try:
            return next(inputs)
        except StopIteration as exc:
            raise EOFError from exc

    monkeypatch.setattr(builtins, "input", fake_input)

    cfg_path = tmp_path / "custom.toml"
    rc = app_mod.main(["--text", "--no-wake", "--config", str(cfg_path)])

    assert rc == 0
    assert cfg.wake_enabled is False
    assert cfg.model == "qwen3.5:4b"
    assert think_calls == ["hello beyond"]
    assert hotkeys and hotkeys[0][0] == "esc"
    assert events == [
        "memory:init",
        "speaker:init",
        "timers:init",
        "brain:init",
        "timers:shutdown",
        "speaker:close",
        "memory:close",
    ]


def test_main_voice_mode_and_timer_callback_cleanup_on_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = _fake_config(tmp_path)
    cleanup_order: list[str] = []
    spoken_msgs: list[str] = []
    captured_timer_cb: list[object] = []

    class FakeMemoryStore:
        def __init__(self, **kwargs: object) -> None:
            pass

        def close(self) -> None:
            cleanup_order.append("memory")

    class FakeSpeaker:
        def __init__(self, **kwargs: object) -> None:
            pass

        def say(self, text: str) -> int:
            spoken_msgs.append(text)
            return 0

        def wait_idle(self) -> bool:
            return True

        def interrupt(self) -> None:
            pass

        def close(self) -> None:
            cleanup_order.append("speaker")

    class FakeTimerManager:
        def __init__(self, on_fire=None) -> None:
            captured_timer_cb.append(on_fire)

        def shutdown(self) -> None:
            cleanup_order.append("timers")

    class FakeSpeechInput:
        loaded = False

        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

        def load_models(self) -> None:
            FakeSpeechInput.loaded = True

        def listen_text(self) -> str:
            raise RuntimeError("mic disconnected")

    class FakeBrain:
        def __init__(self, **kwargs: object) -> None:
            pass

        def think(self, history: list[dict[str, object]], text: str) -> str:
            return "ok"

    monkeypatch.setattr(app_mod, "load_config", lambda config_path=None: cfg)
    monkeypatch.setattr(app_mod, "pick_model", lambda m, explicit=False: m)
    monkeypatch.setattr(app_mod, "detect_capabilities", lambda m: (True, True))
    monkeypatch.setattr(app_mod.ollama, "generate", lambda **kw: None)
    monkeypatch.setattr(app_mod, "MemoryStore", FakeMemoryStore)
    monkeypatch.setattr(app_mod, "make_memory_tools", lambda mem: ())
    monkeypatch.setattr(app_mod, "Speaker", FakeSpeaker)
    monkeypatch.setattr(app_mod, "TimerManager", FakeTimerManager)
    monkeypatch.setattr(app_mod, "build_tool_registry", lambda **kw: {})
    monkeypatch.setattr(app_mod, "BeyondBrain", FakeBrain)
    monkeypatch.setattr(app_mod, "SpeechInput", FakeSpeechInput)
    monkeypatch.setattr(app_mod.keyboard, "add_hotkey", lambda key, cb: None)

    with pytest.raises(RuntimeError, match="mic disconnected"):
        app_mod.main([])

    assert FakeSpeechInput.loaded is True
    assert cleanup_order == ["timers", "speaker", "memory"]

    # Verify timer fire callback announces via speaker.say
    cb = captured_timer_cb[0]
    assert callable(cb)
    cb("pasta")
    assert any("pasta" in msg for msg in spoken_msgs)
