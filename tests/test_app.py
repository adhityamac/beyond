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
        "beyond.knowledge": {"KnowledgeBase": object},
        "beyond.memory": {
            "MemoryStore": object,
            "make_memory_tools": lambda *a, **kw: (),
        },
        "beyond.voice_out": {"Speaker": object},
        "beyond.voice_in": {"SpeechInput": object},
        "beyond.ui_pill": {"StatusPill": object},
        "beyond.tray": {"TrayController": object},
        "beyond.logging_setup": {"setup_logging": lambda *a, **kw: None},
        "beyond.doctor": {"run_doctor": lambda *a, **kw: (True, "")},
        "beyond.autostart": {
            "install_startup": lambda *a, **kw: Path("Beyond.bat"),
            "remove_startup": lambda *a, **kw: "Removed",
        },
        "beyond.proactive": {"ProactiveEngine": object},
        "beyond.timers": {"TimerManager": object},
        "beyond.plugins": {},
        "beyond.plugins.mcp_bridge": {"load_mcp_tools": lambda *a, **kw: ([], {})},
        "beyond.tools": {},
        "beyond.tools.knowledge_tools": {"make_knowledge_tools": lambda *a, **kw: ()},
        "beyond.tools.proactive_tools": {"make_proactive_tools": lambda *a, **kw: ()},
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
        tts_engine="auto",
        local_tts_model=None,
        local_tts_voices=None,
        stt_size="small.en",
        sample_rate=16000,
        speech_rms=None,
        vad_model_path=None,
        vad_threshold=0.5,
        top_k_memories=6,
        memory_dedup_threshold=0.90,
        pill_enabled=True,
        tray_enabled=True,
        routines={"focus": {"volume": 35}},
        mcp_servers={},
        low_battery_threshold=20,
        high_ram_threshold=90,
        briefing_times=("09:00",),
        allowed_search_dirs=(tmp_path,),
        knowledge_dirs=(tmp_path,),
        apps={"notepad": "notepad"},
        base_dir=tmp_path,
        memory_json_path=tmp_path / "memory.json",
        memory_db_path=tmp_path / "memory.db",
        knowledge_db_path=tmp_path / "beyond_knowledge.db",
    )


def test_parse_args_defaults_and_flags() -> None:
    default_args = app_mod.parse_args([])
    assert default_args.text is False
    assert default_args.config is None
    assert default_args.no_wake is False
    assert default_args.no_pill is False
    assert default_args.no_tray is False
    assert default_args.list_devices is False
    assert default_args.doctor is False
    assert default_args.install_startup is False
    assert default_args.remove_startup is False

    parsed = app_mod.parse_args(
        [
            "--text",
            "--config",
            "custom.toml",
            "--no-wake",
            "--no-pill",
            "--no-tray",
            "--list-devices",
            "--doctor",
            "--install-startup",
            "--remove-startup",
        ]
    )
    assert parsed.text is True
    assert parsed.config == Path("custom.toml")
    assert parsed.no_wake is True
    assert parsed.no_pill is True
    assert parsed.no_tray is True
    assert parsed.list_devices is True
    assert parsed.doctor is True
    assert parsed.install_startup is True
    assert parsed.remove_startup is True


def test_main_text_mode_wires_subsystems_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = _fake_config(tmp_path)
    events: list[str] = []
    hotkeys: list[tuple[str, object]] = []
    think_calls: list[str] = []

    saved_summaries: list[tuple[str, int]] = []
    kb_init_kwargs: dict[str, object] = {}

    class FakeMemoryStore:
        def __init__(self, **kwargs: object) -> None:
            events.append("memory:init")

        def close(self) -> None:
            events.append("memory:close")

    class FakeKnowledgeBase:
        def __init__(self, **kwargs: object) -> None:
            kb_init_kwargs.update(kwargs)
            events.append("kb:init")

        def save_session_summary(self, summary: str, turns_count: int = 0, *, embed: bool = True) -> int:
            saved_summaries.append((summary, turns_count))
            events.append("kb:save_session_summary")
            return 1

        def close(self) -> None:
            events.append("kb:close")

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

        def list_timers(self) -> list[dict[str, object]]:
            return []

        def shutdown(self) -> None:
            events.append("timers:shutdown")

    class FakeProactiveEngine:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs
            events.append("proactive:init")

        def start(self) -> None:
            events.append("proactive:start")

        def stop(self) -> None:
            events.append("proactive:stop")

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
    monkeypatch.setattr(app_mod, "KnowledgeBase", FakeKnowledgeBase)
    monkeypatch.setattr(
        app_mod, "make_knowledge_tools", lambda kb, dirs: ("kb_tool",)
    )
    monkeypatch.setattr(app_mod, "Speaker", FakeSpeaker)
    monkeypatch.setattr(app_mod, "TimerManager", FakeTimerManager)
    monkeypatch.setattr(app_mod, "ProactiveEngine", FakeProactiveEngine)
    monkeypatch.setattr(app_mod, "make_proactive_tools", lambda eng: ("pro_tool",))
    monkeypatch.setattr(app_mod, "build_tool_registry", lambda **kw: {"t": lambda: "x"})
    monkeypatch.setattr(app_mod, "AgentSession", FakeBrain)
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
        "kb:init",
        "speaker:init",
        "timers:init",
        "proactive:init",
        "brain:init",
        "proactive:start",
        "proactive:stop",
        "timers:shutdown",
        "speaker:close",
        "memory:close",
        "kb:save_session_summary",
        "kb:close",
    ]
    assert kb_init_kwargs == {
        "db_path": cfg.knowledge_db_path,
        "embed_model": cfg.embed_model,
    }
    assert len(saved_summaries) == 1
    assert "user: hello beyond" in saved_summaries[0][0]
    assert saved_summaries[0][1] == 1


def test_main_voice_mode_and_timer_callback_cleanup_on_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = _fake_config(tmp_path)
    cleanup_order: list[str] = []
    spoken_msgs: list[str] = []
    captured_timer_cb: list[object] = []

    kb_saved: list[str] = []

    class FakeMemoryStore:
        def __init__(self, **kwargs: object) -> None:
            pass

        def close(self) -> None:
            cleanup_order.append("memory")

    class FakeKnowledgeBase:
        def __init__(self, **kwargs: object) -> None:
            pass

        def save_session_summary(self, summary: str, turns_count: int = 0, *, embed: bool = True) -> int:
            kb_saved.append(summary)
            return 1

        def close(self) -> None:
            cleanup_order.append("kb")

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

        def list_timers(self) -> list[dict[str, object]]:
            return []

        def shutdown(self) -> None:
            cleanup_order.append("timers")

    class FakeProactiveEngine:
        def __init__(self, **kwargs: object) -> None:
            pass

        def start(self) -> None:
            pass

        def stop(self) -> None:
            cleanup_order.append("proactive")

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
    monkeypatch.setattr(app_mod, "KnowledgeBase", FakeKnowledgeBase)
    monkeypatch.setattr(app_mod, "make_knowledge_tools", lambda kb, dirs: ())
    monkeypatch.setattr(app_mod, "Speaker", FakeSpeaker)
    monkeypatch.setattr(app_mod, "TimerManager", FakeTimerManager)
    monkeypatch.setattr(app_mod, "ProactiveEngine", FakeProactiveEngine)
    monkeypatch.setattr(app_mod, "make_proactive_tools", lambda eng: ())
    monkeypatch.setattr(app_mod, "build_tool_registry", lambda **kw: {})
    monkeypatch.setattr(app_mod, "AgentSession", FakeBrain)
    monkeypatch.setattr(app_mod, "SpeechInput", FakeSpeechInput)
    monkeypatch.setattr(app_mod, "StatusPill", None)
    monkeypatch.setattr(app_mod.keyboard, "add_hotkey", lambda key, cb: None)

    with pytest.raises(RuntimeError, match="mic disconnected"):
        app_mod.main([])

    assert FakeSpeechInput.loaded is True
    assert kb_saved == []
    assert cleanup_order == ["proactive", "timers", "speaker", "memory", "kb"]

    # Verify timer fire callback announces via speaker.say
    cb = captured_timer_cb[0]
    assert callable(cb)
    cb("pasta")
    assert any("pasta" in msg for msg in spoken_msgs)


def test_main_voice_mode_wires_pill_routines_and_closes_pill(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = _fake_config(tmp_path)
    events: list[str] = []
    captured_tool_kw: dict[str, object] = {}
    captured_brain_kw: dict[str, object] = {}
    captured_speech_kw: dict[str, object] = {}
    captured_proactive_kw: dict[str, object] = {}
    pill_instances: list[object] = []

    class FakeMemoryStore:
        def __init__(self, **kwargs: object) -> None:
            pass

        def close(self) -> None:
            events.append("memory:close")

    class FakeKnowledgeBase:
        def __init__(self, **kwargs: object) -> None:
            pass

        def save_session_summary(self, summary: str, turns_count: int = 0, *, embed: bool = True) -> int:
            return 1

        def close(self) -> None:
            events.append("kb:close")

    class FakeSpeaker:
        def __init__(self, **kwargs: object) -> None:
            pass

        def say(self, text: str) -> int:
            return 0

        def wait_idle(self) -> bool:
            return True

        def interrupt(self) -> None:
            pass

        def close(self) -> None:
            events.append("speaker:close")

    class FakeTimerManager:
        def __init__(self, on_fire=None) -> None:
            pass

        def list_timers(self) -> list[dict[str, object]]:
            return []

        def shutdown(self) -> None:
            events.append("timers:shutdown")

    class FakeProactiveEngine:
        def __init__(self, **kwargs: object) -> None:
            captured_proactive_kw.update(kwargs)

        def start(self) -> None:
            events.append("proactive:start")

        def stop(self) -> None:
            events.append("proactive:stop")

    class FakeStatusPill:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs
            self.states: list[str] = []
            pill_instances.append(self)

        def start(self) -> None:
            events.append("pill:start")

        def set_state(self, state: str) -> None:
            self.states.append(state)

        def close(self) -> None:
            events.append("pill:close")

    class FakeSpeechInput:
        def __init__(self, **kwargs: object) -> None:
            captured_speech_kw.update(kwargs)

        def load_models(self) -> None:
            pass

        def listen_text(self) -> str:
            raise KeyboardInterrupt

    class FakeBrain:
        def __init__(self, **kwargs: object) -> None:
            captured_brain_kw.update(kwargs)

        def think(self, history: list[dict[str, object]], text: str) -> str:
            return "ok"

    def fake_build_tool_registry(**kwargs: object) -> dict[str, object]:
        captured_tool_kw.update(kwargs)
        return {}

    monkeypatch.setattr(app_mod, "load_config", lambda config_path=None: cfg)
    monkeypatch.setattr(app_mod, "pick_model", lambda m, explicit=False: m)
    monkeypatch.setattr(app_mod, "detect_capabilities", lambda m: (True, True))
    monkeypatch.setattr(app_mod.ollama, "generate", lambda **kw: None)
    monkeypatch.setattr(app_mod, "MemoryStore", FakeMemoryStore)
    monkeypatch.setattr(app_mod, "make_memory_tools", lambda mem: ())
    monkeypatch.setattr(app_mod, "KnowledgeBase", FakeKnowledgeBase)
    monkeypatch.setattr(
        app_mod, "make_knowledge_tools", lambda kb, dirs: ("search_notes",)
    )
    monkeypatch.setattr(app_mod, "Speaker", FakeSpeaker)
    monkeypatch.setattr(app_mod, "TimerManager", FakeTimerManager)
    monkeypatch.setattr(app_mod, "ProactiveEngine", FakeProactiveEngine)
    monkeypatch.setattr(app_mod, "make_proactive_tools", lambda eng: ("set_dnd",))
    monkeypatch.setattr(app_mod, "StatusPill", FakeStatusPill)
    monkeypatch.setattr(app_mod, "build_tool_registry", fake_build_tool_registry)
    monkeypatch.setattr(app_mod, "AgentSession", FakeBrain)
    monkeypatch.setattr(app_mod, "SpeechInput", FakeSpeechInput)
    monkeypatch.setattr(app_mod.keyboard, "add_hotkey", lambda key, cb: None)

    rc = app_mod.main([])

    assert rc == 0
    assert len(pill_instances) == 1
    pill = pill_instances[0]
    assert captured_tool_kw["routines"] == {"focus": {"volume": 35}}
    assert captured_tool_kw["vision_model"] == cfg.model
    assert captured_tool_kw["proactive_tools"] == ("set_dnd",)
    assert captured_tool_kw["knowledge_tools"] == ("search_notes",)
    assert callable(captured_tool_kw["say_fn"])
    assert callable(captured_brain_kw["on_state"])
    assert captured_speech_kw["on_state"] is captured_brain_kw["on_state"]
    assert captured_proactive_kw["on_state"] is captured_brain_kw["on_state"]
    captured_brain_kw["on_state"]("listening")
    assert pill.states[-1] == "listening"
    assert callable(captured_proactive_kw["on_alert"])
    assert callable(captured_proactive_kw["timers_fn"])
    assert captured_proactive_kw["low_battery_threshold"] == 20
    assert captured_proactive_kw["high_ram_threshold"] == 90
    assert captured_proactive_kw["briefing_times"] == ("09:00",)
    assert "proactive:start" in events
    assert "proactive:stop" in events
    assert "pill:start" in events
    assert "pill:close" in events


def test_main_no_pill_flag_skips_status_pill(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = _fake_config(tmp_path)
    captured_brain_kw: dict[str, object] = {}
    captured_speech_kw: dict[str, object] = {}

    class FakeMemoryStore:
        def __init__(self, **kwargs: object) -> None:
            pass

        def close(self) -> None:
            pass

    class FakeKnowledgeBase:
        def __init__(self, **kwargs: object) -> None:
            pass

        def save_session_summary(self, summary: str, turns_count: int = 0, *, embed: bool = True) -> int:
            return 1

        def close(self) -> None:
            pass

    class FakeSpeaker:
        def __init__(self, **kwargs: object) -> None:
            pass

        def say(self, text: str) -> int:
            return 0

        def wait_idle(self) -> bool:
            return True

        def interrupt(self) -> None:
            pass

        def close(self) -> None:
            pass

    class FakeTimerManager:
        def __init__(self, on_fire=None) -> None:
            pass

        def list_timers(self) -> list[dict[str, object]]:
            return []

        def list_timers(self) -> list[str]:
            return []

        def shutdown(self) -> None:
            pass

    class FakeProactiveEngine:
        def __init__(self, **kwargs: object) -> None:
            pass

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

    class FailStatusPill:
        def __init__(self, **kwargs: object) -> None:
            raise AssertionError("StatusPill must not be created with --no-pill")

    class FakeSpeechInput:
        def __init__(self, **kwargs: object) -> None:
            captured_speech_kw.update(kwargs)

        def load_models(self) -> None:
            pass

        def listen_text(self) -> str:
            raise EOFError

    class FakeBrain:
        def __init__(self, **kwargs: object) -> None:
            captured_brain_kw.update(kwargs)

        def think(self, history: list[dict[str, object]], text: str) -> str:
            return "ok"

    monkeypatch.setattr(app_mod, "load_config", lambda config_path=None: cfg)
    monkeypatch.setattr(app_mod, "pick_model", lambda m, explicit=False: m)
    monkeypatch.setattr(app_mod, "detect_capabilities", lambda m: (True, True))
    monkeypatch.setattr(app_mod.ollama, "generate", lambda **kw: None)
    monkeypatch.setattr(app_mod, "MemoryStore", FakeMemoryStore)
    monkeypatch.setattr(app_mod, "make_memory_tools", lambda mem: ())
    monkeypatch.setattr(app_mod, "KnowledgeBase", FakeKnowledgeBase)
    monkeypatch.setattr(app_mod, "make_knowledge_tools", lambda kb, dirs: ())
    monkeypatch.setattr(app_mod, "Speaker", FakeSpeaker)
    monkeypatch.setattr(app_mod, "TimerManager", FakeTimerManager)
    monkeypatch.setattr(app_mod, "ProactiveEngine", FakeProactiveEngine)
    monkeypatch.setattr(app_mod, "make_proactive_tools", lambda eng: ())
    monkeypatch.setattr(app_mod, "StatusPill", FailStatusPill)
    monkeypatch.setattr(app_mod, "build_tool_registry", lambda **kw: {})
    monkeypatch.setattr(app_mod, "AgentSession", FakeBrain)
    monkeypatch.setattr(app_mod, "SpeechInput", FakeSpeechInput)
    monkeypatch.setattr(app_mod.keyboard, "add_hotkey", lambda key, cb: None)

    rc = app_mod.main(["--no-pill"])

    assert rc == 0
    assert callable(captured_brain_kw["on_state"])
    assert captured_speech_kw["on_state"] is captured_brain_kw["on_state"]
    captured_brain_kw["on_state"]("listening")


def test_main_loads_mcp_tools_and_closes_clients_in_finally(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = _fake_config(tmp_path)
    cfg.mcp_servers = {
        "filesystem": {"command": "npx", "args": ["-y", "server-fs"]},
    }
    captured_tool_kw: dict[str, object] = {}
    closed_clients: list[str] = []

    class FakeMCPClient:
        def __init__(self, name: str, fail_close: bool = False) -> None:
            self.name = name
            self.fail_close = fail_close

        def close(self) -> None:
            closed_clients.append(self.name)
            if self.fail_close:
                raise RuntimeError("close failed")

    def fake_mcp_tool(path: str) -> str:
        """Read via MCP."""
        return path

    client_a = FakeMCPClient("fs", fail_close=True)
    client_b = FakeMCPClient("git")
    load_calls: list[object] = []

    def fake_load_mcp_tools(servers_cfg: object) -> tuple[list[FakeMCPClient], dict[str, object]]:
        load_calls.append(servers_cfg)
        return [client_a, client_b], {"mcp_filesystem_read": fake_mcp_tool}

    class FakeMemoryStore:
        def __init__(self, **kwargs: object) -> None:
            pass

        def close(self) -> None:
            pass

    class FakeKnowledgeBase:
        def __init__(self, **kwargs: object) -> None:
            pass

        def save_session_summary(self, summary: str, turns_count: int = 0, *, embed: bool = True) -> int:
            return 1

        def close(self) -> None:
            pass

    class FakeSpeaker:
        def __init__(self, **kwargs: object) -> None:
            pass

        def say(self, text: str) -> int:
            return 0

        def wait_idle(self) -> bool:
            return True

        def interrupt(self) -> None:
            pass

        def close(self) -> None:
            pass

    class FakeTimerManager:
        def __init__(self, on_fire=None) -> None:
            pass

        def list_timers(self) -> list[dict[str, object]]:
            return []

        def list_timers(self) -> list[str]:
            return []

        def shutdown(self) -> None:
            pass

    class FakeProactiveEngine:
        def __init__(self, **kwargs: object) -> None:
            pass

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

    class FakeBrain:
        def __init__(self, **kwargs: object) -> None:
            pass

        def think(self, history: list[dict[str, object]], text: str) -> str:
            return "ok"

    def fake_build_tool_registry(**kwargs: object) -> dict[str, object]:
        captured_tool_kw.update(kwargs)
        return {}

    monkeypatch.setattr(app_mod, "load_config", lambda config_path=None: cfg)
    monkeypatch.setattr(app_mod, "pick_model", lambda m, explicit=False: m)
    monkeypatch.setattr(app_mod, "detect_capabilities", lambda m: (True, True))
    monkeypatch.setattr(app_mod.ollama, "generate", lambda **kw: None)
    monkeypatch.setattr(app_mod, "MemoryStore", FakeMemoryStore)
    monkeypatch.setattr(app_mod, "make_memory_tools", lambda mem: ())
    monkeypatch.setattr(app_mod, "KnowledgeBase", FakeKnowledgeBase)
    monkeypatch.setattr(app_mod, "make_knowledge_tools", lambda kb, dirs: ())
    monkeypatch.setattr(app_mod, "Speaker", FakeSpeaker)
    monkeypatch.setattr(app_mod, "TimerManager", FakeTimerManager)
    monkeypatch.setattr(app_mod, "ProactiveEngine", FakeProactiveEngine)
    monkeypatch.setattr(app_mod, "make_proactive_tools", lambda eng: ())
    monkeypatch.setattr(app_mod, "load_mcp_tools", fake_load_mcp_tools)
    monkeypatch.setattr(app_mod, "build_tool_registry", fake_build_tool_registry)
    monkeypatch.setattr(app_mod, "AgentSession", FakeBrain)
    monkeypatch.setattr(app_mod.keyboard, "add_hotkey", lambda key, cb: None)
    monkeypatch.setattr(builtins, "input", lambda prompt="": (_ for _ in ()).throw(EOFError))

    rc = app_mod.main(["--text", "--no-pill"])

    assert rc == 0
    assert load_calls == [cfg.mcp_servers]
    assert captured_tool_kw["extra_tools"] == {"mcp_filesystem_read": fake_mcp_tool}
    assert closed_clients == ["fs", "git"]


def test_main_passes_phase9_tts_and_vad_kwargs_with_compatibility(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = _fake_config(tmp_path)
    cfg.tts_engine = "local"
    cfg.local_tts_model = tmp_path / "kokoro.onnx"
    cfg.local_tts_voices = tmp_path / "voices.bin"
    cfg.vad_model_path = tmp_path / "silero_vad.onnx"
    cfg.vad_threshold = 0.72

    captured_speaker_kw: dict[str, object] = {}
    captured_speech_kw: dict[str, object] = {}

    class FakeMemoryStore:
        def __init__(self, **kwargs: object) -> None:
            pass

        def close(self) -> None:
            pass

    class FakeKnowledgeBase:
        def __init__(self, **kwargs: object) -> None:
            pass

        def save_session_summary(self, summary: str, turns_count: int = 0, *, embed: bool = True) -> int:
            return 1

        def close(self) -> None:
            pass

    class FakeSpeaker:
        def __init__(self, **kwargs: object) -> None:
            captured_speaker_kw.update(kwargs)

        def say(self, text: str) -> int:
            return 0

        def wait_idle(self) -> bool:
            return True

        def interrupt(self) -> None:
            pass

        def close(self) -> None:
            pass

    class FakeTimerManager:
        def __init__(self, on_fire=None) -> None:
            pass

        def list_timers(self) -> list[dict[str, object]]:
            return []

        def list_timers(self) -> list[str]:
            return []

        def shutdown(self) -> None:
            pass

    class FakeProactiveEngine:
        def __init__(self, **kwargs: object) -> None:
            pass

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

    class FakeSpeechInput:
        def __init__(self, **kwargs: object) -> None:
            captured_speech_kw.update(kwargs)

        def load_models(self) -> None:
            pass

        def listen_text(self) -> str:
            raise EOFError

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
    monkeypatch.setattr(app_mod, "KnowledgeBase", FakeKnowledgeBase)
    monkeypatch.setattr(app_mod, "make_knowledge_tools", lambda kb, dirs: ())
    monkeypatch.setattr(app_mod, "Speaker", FakeSpeaker)
    monkeypatch.setattr(app_mod, "TimerManager", FakeTimerManager)
    monkeypatch.setattr(app_mod, "ProactiveEngine", FakeProactiveEngine)
    monkeypatch.setattr(app_mod, "make_proactive_tools", lambda eng: ())
    monkeypatch.setattr(app_mod, "StatusPill", None)
    monkeypatch.setattr(app_mod, "build_tool_registry", lambda **kw: {})
    monkeypatch.setattr(app_mod, "AgentSession", FakeBrain)
    monkeypatch.setattr(app_mod, "SpeechInput", FakeSpeechInput)
    monkeypatch.setattr(app_mod.keyboard, "add_hotkey", lambda key, cb: None)

    rc = app_mod.main([])

    assert rc == 0
    assert captured_speaker_kw["tts_engine"] == "local"
    assert captured_speaker_kw["local_tts_model"] == tmp_path / "kokoro.onnx"
    assert captured_speaker_kw["local_tts_voices"] == tmp_path / "voices.bin"
    assert captured_speech_kw["vad_model_path"] == tmp_path / "silero_vad.onnx"
    assert captured_speech_kw["vad_threshold"] == pytest.approx(0.72)


def test_config_tray_enabled_default_and_env_override(tmp_path: Path) -> None:
    from beyond.config import BeyondConfig, load_config

    assert BeyondConfig().tray_enabled is True
    cfg_default = load_config(base_dir=tmp_path, env={})
    assert cfg_default.tray_enabled is True
    cfg_off = load_config(base_dir=tmp_path, env={"BEYOND_TRAY_ENABLED": "false"})
    assert cfg_off.tray_enabled is False


def test_main_wires_logging_and_tray_callbacks_and_respects_no_tray(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = _fake_config(tmp_path)
    log_dirs: list[Path] = []
    tray_instances: list[object] = []
    events: list[str] = []

    class FakeMemoryStore:
        def __init__(self, **kwargs: object) -> None:
            pass

        def close(self) -> None:
            pass

    class FakeKnowledgeBase:
        def __init__(self, **kwargs: object) -> None:
            pass

        def save_session_summary(self, summary: str, turns_count: int = 0, *, embed: bool = True) -> int:
            return 1

        def close(self) -> None:
            pass

    class FakeSpeaker:
        def __init__(self, **kwargs: object) -> None:
            pass

        def say(self, text: str) -> int:
            return 0

        def wait_idle(self) -> bool:
            return True

        def interrupt(self) -> None:
            events.append("speaker:interrupt")

        def close(self) -> None:
            pass

    class FakeTimerManager:
        def __init__(self, on_fire=None) -> None:
            pass

        def list_timers(self) -> list[dict[str, object]]:
            return []

        def list_timers(self) -> list[str]:
            return []

        def shutdown(self) -> None:
            pass

    class FakeProactiveEngine:
        def __init__(self, **kwargs: object) -> None:
            self.dnd = False

        def set_dnd(self, enabled: bool) -> str:
            self.dnd = enabled
            events.append(f"dnd:{enabled}")
            return ""

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

    class FakeStatusPill:
        def __init__(self, **kwargs: object) -> None:
            self.visible = True

        def start(self) -> None:
            pass

        def set_state(self, state: str) -> None:
            pass

        def set_visible(self, visible: bool) -> None:
            self.visible = visible
            events.append(f"pill_visible:{visible}")

        def close(self) -> None:
            pass

    class FakeSpeechInput:
        def __init__(self, **kwargs: object) -> None:
            self.wake_enabled = bool(kwargs.get("wake_enabled", True))
            self.calls = 0

        def load_models(self) -> None:
            pass

        def listen_text(self) -> str:
            self.calls += 1
            if self.calls == 1:
                tray = tray_instances[-1]
                tray.on_toggle_pill()
                tray.on_toggle_dnd()
                tray.on_toggle_wake()
                tray.on_quit()
            return ""

    class FakeBrain:
        def __init__(self, **kwargs: object) -> None:
            pass

        def think(self, history: list[dict[str, object]], text: str) -> str:
            return "ok"

    class FakeTrayController:
        def __init__(
            self,
            enabled: bool = True,
            on_toggle_pill=None,
            on_toggle_dnd=None,
            on_toggle_wake=None,
            on_stop=None,
            on_quit=None,
        ) -> None:
            self.enabled = enabled
            self.on_toggle_pill = on_toggle_pill
            self.on_toggle_dnd = on_toggle_dnd
            self.on_toggle_wake = on_toggle_wake
            self.on_stop = on_stop
            self.on_quit = on_quit
            self.started = False
            self.stopped = False
            tray_instances.append(self)

        def start(self) -> None:
            self.started = True
            events.append("tray:start")

        def stop(self) -> None:
            self.stopped = True
            events.append("tray:stop")

    monkeypatch.setattr(app_mod, "load_config", lambda config_path=None: cfg)
    monkeypatch.setattr(app_mod, "setup_logging", lambda log_dir: log_dirs.append(log_dir))
    monkeypatch.setattr(app_mod, "pick_model", lambda m, explicit=False: m)
    monkeypatch.setattr(app_mod, "detect_capabilities", lambda m: (True, True))
    monkeypatch.setattr(app_mod.ollama, "generate", lambda **kw: None)
    monkeypatch.setattr(app_mod, "MemoryStore", FakeMemoryStore)
    monkeypatch.setattr(app_mod, "make_memory_tools", lambda mem: ())
    monkeypatch.setattr(app_mod, "KnowledgeBase", FakeKnowledgeBase)
    monkeypatch.setattr(app_mod, "make_knowledge_tools", lambda kb, dirs: ())
    monkeypatch.setattr(app_mod, "Speaker", FakeSpeaker)
    monkeypatch.setattr(app_mod, "TimerManager", FakeTimerManager)
    monkeypatch.setattr(app_mod, "ProactiveEngine", FakeProactiveEngine)
    monkeypatch.setattr(app_mod, "make_proactive_tools", lambda eng: ())
    monkeypatch.setattr(app_mod, "StatusPill", FakeStatusPill)
    monkeypatch.setattr(app_mod, "TrayController", FakeTrayController)
    monkeypatch.setattr(app_mod, "build_tool_registry", lambda **kw: {})
    monkeypatch.setattr(app_mod, "AgentSession", FakeBrain)
    monkeypatch.setattr(app_mod, "SpeechInput", FakeSpeechInput)
    monkeypatch.setattr(app_mod.keyboard, "add_hotkey", lambda key, cb: None)

    rc = app_mod.main([])

    assert rc == 0
    assert log_dirs == [cfg.base_dir / "logs"]
    assert len(tray_instances) == 1
    assert tray_instances[0].started is True
    assert tray_instances[0].stopped is True
    assert cfg.wake_enabled is False
    assert events == [
        "tray:start",
        "pill_visible:False",
        "dnd:True",
        "speaker:interrupt",
        "tray:stop",
    ]

    # --no-tray skips TrayController creation
    tray_instances.clear()
    monkeypatch.setattr(
        app_mod,
        "SpeechInput",
        type(
            "EOFSpeech",
            (FakeSpeechInput,),
            {"listen_text": lambda self: (_ for _ in ()).throw(EOFError)},
        ),
    )
    assert app_mod.main(["--no-tray"]) == 0
    assert tray_instances == []


def test_ctrl_c_shutdown_saves_session_without_blocking_on_embed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Ctrl+C shutdown saves session summary immediately without calling ollama.embed()."""
    import time
    import beyond.knowledge as kb_mod
    from beyond.knowledge import KnowledgeBase

    cfg = _fake_config(tmp_path)
    embed_calls: list[object] = []

    class BlockingClient:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def embed(self, **kwargs: object) -> object:
            embed_calls.append(kwargs)
            time.sleep(5.0)
            raise AssertionError("embed should not be called during Ctrl+C shutdown")

    monkeypatch.setattr(kb_mod, "_EMBED_CLIENT", None)
    monkeypatch.setattr(kb_mod.ollama, "Client", BlockingClient)

    class FakeMemoryStore:
        def __init__(self, **kwargs: object) -> None:
            pass

        def close(self) -> None:
            pass

    class FakeSpeaker:
        def __init__(self, **kwargs: object) -> None:
            pass

        def wait_idle(self) -> None:
            pass

        def say(self, text: str) -> None:
            pass

        def interrupt(self) -> None:
            pass

        def close(self) -> None:
            pass

    class FakeTimerManager:
        def __init__(self, **kwargs: object) -> None:
            pass

        def list_timers(self) -> list[str]:
            return []

        def shutdown(self) -> None:
            pass

    class FakeProactiveEngine:
        def __init__(self, **kwargs: object) -> None:
            self.dnd = False

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

    class FakeBrain:
        def __init__(self, **kwargs: object) -> None:
            pass

        def think(self, history: list[dict[str, str]], text: str) -> str:
            history.append({"role": "user", "content": text})
            history.append({"role": "assistant", "content": "ok"})
            return "ok"

    prompts = iter(["hello before ctrl-c"])

    def fake_input(_prompt: str = "") -> str:
        try:
            return next(prompts)
        except StopIteration as exc:
            raise KeyboardInterrupt from exc

    monkeypatch.setattr(app_mod, "load_config", lambda config_path=None: cfg)
    monkeypatch.setattr(app_mod, "setup_logging", lambda log_dir: None)
    monkeypatch.setattr(app_mod, "pick_model", lambda m, explicit=False: m)
    monkeypatch.setattr(app_mod, "detect_capabilities", lambda m: (True, True))
    monkeypatch.setattr(app_mod.ollama, "generate", lambda **kw: None)
    monkeypatch.setattr(app_mod, "MemoryStore", FakeMemoryStore)
    monkeypatch.setattr(app_mod, "make_memory_tools", lambda mem: ())
    monkeypatch.setattr(app_mod, "KnowledgeBase", KnowledgeBase)
    monkeypatch.setattr(app_mod, "make_knowledge_tools", lambda kb, dirs: ())
    monkeypatch.setattr(app_mod, "Speaker", FakeSpeaker)
    monkeypatch.setattr(app_mod, "TimerManager", FakeTimerManager)
    monkeypatch.setattr(app_mod, "ProactiveEngine", FakeProactiveEngine)
    monkeypatch.setattr(app_mod, "make_proactive_tools", lambda eng: ())
    monkeypatch.setattr(app_mod, "StatusPill", lambda **kw: None)
    monkeypatch.setattr(app_mod, "build_tool_registry", lambda **kw: {})
    monkeypatch.setattr(app_mod, "AgentSession", FakeBrain)
    monkeypatch.setattr(app_mod.keyboard, "add_hotkey", lambda key, cb: None)
    monkeypatch.setattr(builtins, "input", fake_input)

    start = time.monotonic()
    rc = app_mod.main(["--text", "--no-wake", "--no-tray"])
    elapsed = time.monotonic() - start

    assert rc == 0
    assert elapsed < 1.0
    assert embed_calls == []

    with KnowledgeBase(db_path=cfg.knowledge_db_path) as check_kb:
        sessions = check_kb.recall_sessions("", limit=5)
        assert len(sessions) == 1
        assert "hello before ctrl-c" in sessions[0]["summary"]


def test_build_runtime_and_run_session_split(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """build_runtime returns AppRuntime and run_session executes and cleans up."""
    cfg = _fake_config(tmp_path)
    events: list[str] = []

    class FakeMemory:
        def __init__(self, **kwargs: object) -> None:
            pass

        def close(self) -> None:
            events.append("memory:close")

    class FakeKB:
        def __init__(self, **kwargs: object) -> None:
            pass

        def save_session_summary(self, summary: str, turns_count: int = 0, *, embed: bool = True) -> int:
            events.append(f"kb:save:{embed}")
            return 1

        def close(self) -> None:
            events.append("kb:close")

    class FakeSpeaker:
        def __init__(self, **kwargs: object) -> None:
            pass

        def say(self, text: str) -> int:
            return 0

        def wait_idle(self) -> bool:
            return True

        def interrupt(self) -> None:
            pass

        def close(self) -> None:
            events.append("speaker:close")

    class FakeTimerManager:
        def __init__(self, on_fire=None) -> None:
            pass

        def list_timers(self) -> list[dict[str, object]]:
            return []

        def shutdown(self) -> None:
            events.append("timers:shutdown")

    class FakeProactiveEngine:
        def __init__(self, **kwargs: object) -> None:
            pass

        def start(self) -> None:
            events.append("proactive:start")

        def stop(self) -> None:
            events.append("proactive:stop")

    class FakeBrain:
        def __init__(self, **kwargs: object) -> None:
            pass

        def think(self, history: list[dict[str, object]], text: str) -> str:
            history.append({"role": "user", "content": text})
            return "ok"

    monkeypatch.setattr(app_mod, "setup_logging", lambda log_dir: None)
    monkeypatch.setattr(app_mod, "pick_model", lambda m, explicit=False: m)
    monkeypatch.setattr(app_mod, "detect_capabilities", lambda m: (True, True))
    monkeypatch.setattr(app_mod.ollama, "generate", lambda **kw: None)
    monkeypatch.setattr(app_mod, "MemoryStore", FakeMemory)
    monkeypatch.setattr(app_mod, "make_memory_tools", lambda mem: ())
    monkeypatch.setattr(app_mod, "KnowledgeBase", FakeKB)
    monkeypatch.setattr(app_mod, "make_knowledge_tools", lambda kb, dirs: ())
    monkeypatch.setattr(app_mod, "Speaker", FakeSpeaker)
    monkeypatch.setattr(app_mod, "TimerManager", FakeTimerManager)
    monkeypatch.setattr(app_mod, "ProactiveEngine", FakeProactiveEngine)
    monkeypatch.setattr(app_mod, "make_proactive_tools", lambda eng: ())
    monkeypatch.setattr(app_mod, "StatusPill", None)
    monkeypatch.setattr(app_mod, "build_tool_registry", lambda **kw: {})
    monkeypatch.setattr(app_mod, "AgentSession", FakeBrain)
    monkeypatch.setattr(app_mod.keyboard, "add_hotkey", lambda key, cb: None)

    args = app_mod.parse_args(["--text", "--no-wake", "--no-tray"])
    runtime = app_mod.build_runtime(cfg, args)
    assert isinstance(runtime, app_mod.AppRuntime)
    assert events == []

    prompts = iter(["ping"])

    def fake_input(_prompt: str = "") -> str:
        try:
            return next(prompts)
        except StopIteration as exc:
            raise EOFError from exc

    monkeypatch.setattr(builtins, "input", fake_input)
    rc = app_mod.run_session(runtime, args)
    assert rc == 0
    assert events == [
        "proactive:start",
        "proactive:stop",
        "timers:shutdown",
        "speaker:close",
        "memory:close",
        "kb:save:False",
        "kb:close",
    ]
