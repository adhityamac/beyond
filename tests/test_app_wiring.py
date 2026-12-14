"""Unit tests for P15-T2 live runtime wiring (JobManager, plugins, barge-in, partial STT)."""

from __future__ import annotations

import queue
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from beyond.agent.session import AgentSession  # noqa: E402
from beyond.app_helpers import cleanup_runtime, start_pill_or_hud  # noqa: E402
from beyond.app_wiring import (  # noqa: E402
    build_job_manager,
    build_speech_input,
    load_runtime_plugins,
    wire_barge_in_state,
)
from beyond.core.events import EventBus, StateChanged, TurnToken  # noqa: E402
from beyond.ui.session import attach_hud_events, run_hud_loop  # noqa: E402


def test_build_job_manager_tracks_idle_state_and_shuts_down() -> None:
    bus = EventBus()
    spoken: list[str] = []
    speaker = SimpleNamespace(say=spoken.append)
    jm = build_job_manager(bus, speaker)

    assert jm._is_idle_fn is not None
    assert jm._is_idle_fn() is True

    bus.publish(StateChanged(previous="IDLE", current="SPEAKING"))
    assert jm._is_idle_fn() is False

    bus.publish(StateChanged(previous="SPEAKING", current="IDLE"))
    assert jm._is_idle_fn() is True

    runtime = SimpleNamespace(
        mcp_clients=[],
        tray=None,
        proactive_engine=None,
        pill=None,
        timer_manager=None,
        speaker=None,
        memory=None,
        kb=None,
        job_manager=jm,
    )
    cleanup_runtime(runtime)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="shut down"):
        jm.submit("late", lambda _tok: "x")


def test_start_pill_or_hud_forwards_job_manager(tmp_path: Path) -> None:
    captured: dict[str, Any] = {}

    class FakeHud:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)
            self._widget = object()

        def start(self) -> None:
            pass

    cfg = SimpleNamespace(name="Beyond", pill_enabled=True, base_dir=tmp_path)
    args = SimpleNamespace(text=False, no_pill=False, config=None)
    sentinel_jm = object()

    hud, using_qt = start_pill_or_hud(
        config=cfg,
        args=args,
        speaker=SimpleNamespace(interrupt=lambda: None),
        turn_queue=queue.Queue(),
        beyond_hud_cls=FakeHud,
        status_pill_cls=None,
        default_status_pill=None,
        job_manager=sentinel_jm,
    )
    assert hud is not None
    assert using_qt is True
    assert captured["job_manager"] is sentinel_jm


def test_load_runtime_plugins_loads_allowlisted_and_enforces_policy(tmp_path: Path) -> None:
    plugins_dir = tmp_path / "plugins"
    plug_dir = plugins_dir / "greeter"
    plug_dir.mkdir(parents=True)
    (plug_dir / "manifest.toml").write_text(
        'name = "greeter"\nversion = "0.1.0"\nentrypoint = "mod:register"\n'
        "enabled = true\npermissions = []\n",
        encoding="utf-8",
    )
    (plug_dir / "mod.py").write_text(
        "from beyond.tools.meta import tool\n"
        '@tool(tier=0, group="files_read", timeout=5.0)\n'
        'def greet(name: str) -> str:\n    return f"hi {name}"\n'
        "def register():\n    return [greet]\n",
        encoding="utf-8",
    )

    cfg = SimpleNamespace(base_dir=tmp_path, enabled_plugins=("greeter",))
    tools, policy_fn = load_runtime_plugins(cfg)
    assert "greet" in tools
    assert policy_fn is not None

    # Plugin tool without "files" permission in manifest is denied by policy_fn
    decision = policy_fn("greet", {"name": "ada"}, meta=tools["greet"]._tool_meta)
    assert decision.allowed is False

    # Non-plugin tool falls back to session_policy_bridge
    builtin_decision = policy_fn("get_time", {})
    assert builtin_decision.allowed is True

    # AgentSession accepts policy_fn without breaking
    session = AgentSession(
        llm=lambda _m, **_kw: "ok",
        config=SimpleNamespace(name="Beyond", model="m", top_k_memories=2),
        memory=SimpleNamespace(top_relevant=lambda _q, k=2: []),
        speaker=SimpleNamespace(current_generation=lambda: 0, is_interrupted=lambda _g: False, say=lambda _t: 0),
        tools=tools,
        policy_fn=policy_fn,
    )
    assert session.dispatcher._policy_fn is policy_fn


def test_load_runtime_plugins_handles_bad_plugin_gracefully(tmp_path: Path) -> None:
    plugins_dir = tmp_path / "plugins"
    bad_dir = plugins_dir / "broken"
    bad_dir.mkdir(parents=True)
    (bad_dir / "manifest.toml").write_text("not valid toml === [", encoding="utf-8")

    cfg = SimpleNamespace(base_dir=tmp_path, enabled_plugins=("broken",))
    tools, policy_fn = load_runtime_plugins(cfg)
    assert tools == {}
    assert policy_fn is None


def test_build_speech_input_wires_barge_in_and_partial_bus(tmp_path: Path) -> None:
    captured: dict[str, Any] = {}
    speaking_states: list[bool] = []
    loaded_flag = {"called": False}

    class FakeSpeechInput:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

        def set_speaking(self, speaking: bool) -> None:
            speaking_states.append(speaking)

        def load_models(self) -> None:
            loaded_flag["called"] = True

    bus = EventBus()
    speaker = object()
    pill = SimpleNamespace(push_level=lambda _lvl: None)
    cfg = SimpleNamespace(
        stt_size="small.en",
        wake_word="beyond",
        wake_enabled=True,
        hotkey="f9",
        sample_rate=16000,
        speech_rms=None,
        vad_model_path=None,
        vad_threshold=0.5,
        aec_enabled=True,
        barge_in_enabled=True,
    )

    si = build_speech_input(
        FakeSpeechInput,
        cfg,
        on_state=lambda _s: None,
        pill=pill,
        speaker=speaker,
        event_bus=bus,
    )
    assert si is not None
    assert loaded_flag["called"] is True
    assert captured["speaker"] is speaker
    assert captured["bus"] is bus
    assert captured["aec_enabled"] is True
    assert captured["barge_in_enabled"] is True

    bus.publish(StateChanged(previous="IDLE", current="SPEAKING"))
    bus.publish(StateChanged(previous="SPEAKING", current="IDLE"))
    assert speaking_states == [True, False]

    # Partial TurnToken reaches HUD via attach_hud_events
    tokens: list[tuple[str, str, bool]] = []
    hud = SimpleNamespace(push_token=lambda text, role="assistant", done=False: tokens.append((text, role, done)))
    attach_hud_events(bus, hud)
    bus.publish(TurnToken(text="hello wor", role="user", done=False))
    assert tokens == [("hello wor", "user", False)]


def test_run_hud_loop_resets_speaking_after_turn() -> None:
    speaking_calls: list[bool] = []
    stop_ev = threading.Event()
    turn_q: queue.Queue[tuple[str, str]] = queue.Queue()
    turn_q.put(("text", "hi"))

    class FakeHud:
        def exec_loop(self) -> int:
            # Wait briefly for brain worker to process the queued turn
            for _ in range(50):
                if speaking_calls:
                    break
                threading.Event().wait(0.02)
            stop_ev.set()
            return 0

    speech = SimpleNamespace(
        muted=True,
        set_speaking=speaking_calls.append,
        listen_text=lambda: "",
    )
    brain = SimpleNamespace(think=lambda _h, _t: "ok")
    speaker = SimpleNamespace(wait_idle=lambda: True, interrupt=lambda: None)

    run_hud_loop(
        hud=FakeHud(),
        turn_queue=turn_q,
        stop_requested=stop_ev,
        speech_input=speech,
        brain=brain,
        speaker=speaker,
        history=[],
    )
    assert False in speaking_calls
