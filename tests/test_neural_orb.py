"""Unit tests for the Neural Orb state machine, geometry, widget, and HUD wiring."""

from __future__ import annotations

import os

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from beyond.core.events import EventBus, StateChanged, ToolExecuted, TurnCompleted
from beyond.ui.hud import BeyondHud
from beyond.ui.neural_orb import NeuralOrbWidget
from beyond.ui.orb_geometry import build_web_points, make_dust, make_grains, make_web
from beyond.ui.orb_states import (
    ORB_PARAMS,
    PARAM_INDEX,
    OrbInputs,
    OrbParams,
    hue_angle,
    resolve_orb_state,
)
from beyond.ui.session import attach_hud_events


def test_resolve_orb_state_priority() -> None:
    base = OrbInputs(phase="idle", effort="normal", tools=0, now=100.0)
    assert resolve_orb_state(base) == "idle"
    assert resolve_orb_state(OrbInputs(phase="listening", now=100.0)) == "listen"
    assert resolve_orb_state(OrbInputs(phase="thinking", effort="hard", now=100.0)) == "hard"
    assert resolve_orb_state(OrbInputs(phase="thinking", effort="hard", tools=1, now=100.0)) == "tool"
    assert resolve_orb_state(OrbInputs(phase="speaking", now=100.0)) == "speak"
    assert resolve_orb_state(OrbInputs(phase="idle", done_at=99.5, now=100.0)) == "success"
    assert resolve_orb_state(OrbInputs(phase="thinking", wake_at=99.8, now=100.0)) == "wake"
    assert resolve_orb_state(OrbInputs(phase="thinking", wake_at=99.8, error_at=99.9, now=100.0)) == "error"


def test_orb_params_easing_and_hue() -> None:
    params = OrbParams(tau=0.32)
    assert params.get("morph") == ORB_PARAMS["idle"][PARAM_INDEX["morph"]]
    for _ in range(30):
        params.step("hard", 0.1)
    assert params.get("morph") > 0.95
    assert params.get("heat") > 0.90
    assert abs(hue_angle("#ff2a1f") - hue_angle("#ff2a1f")) < 1e-9
    assert abs(hue_angle("#10b981") - hue_angle("#ff2a1f")) > 0.5


def test_orb_geometry_and_web_projection() -> None:
    grains = make_grains(256)
    dust = make_dust(64)
    assert grains.shape == (256, 12) and grains.dtype == np.float32
    assert dust.shape == (64, 12) and dust.dtype == np.float32

    web = make_web(7)
    assert web.nn == 230
    assert web.ne > 100

    out = np.zeros((60000, 4), dtype=np.float32)
    n = build_web_points(
        web,
        out,
        th=0.5,
        phi=1.0,
        yaw=0.2,
        pitch=0.4,
        pulse=0.3,
        radius=48.0,
        center=100.0,
        size=200,
        amp=0.5,
        flash=0.2,
        morph=0.7,
        ring=0.0,
        heat=0.4,
        fire=0.8,
        scatter=0.0,
        state_age=0.2,
    )
    assert n > 0
    assert np.all((out[:n, 0] >= 0.0) & (out[:n, 0] < 200.0))
    assert np.all((out[:n, 1] >= 0.0) & (out[:n, 1] < 200.0))


def test_neural_orb_widget_offscreen_lifecycle() -> None:
    app = QApplication.instance() or QApplication([])
    orb = NeuralOrbWidget(size=84)
    try:
        orb.set_state("listening")
        orb.set_level(0.7)
        orb.trigger_wake()
        orb.set_tool_active(True)
        orb.set_effort("hard")
        orb.set_accent("#10b981")
        orb.trigger_done()
        orb.trigger_error()
        orb.set_state("dnd")
        orb.repaint()
        app.processEvents()
    finally:
        orb.stop()
        orb.close()


def test_attach_hud_events_wires_orb_beats() -> None:
    events: list[tuple[str, object]] = []

    class FakeOrbHud:
        def trigger_wake(self) -> None:
            events.append(("wake", True))

        def trigger_done(self) -> None:
            events.append(("done", True))

        def trigger_error(self) -> None:
            events.append(("error", True))

        def set_tool_active(self, active: bool) -> None:
            events.append(("tool", active))

    bus = EventBus()
    attach_hud_events(bus, FakeOrbHud())
    bus.publish(StateChanged(previous="idle", current="listening"))
    bus.publish(ToolExecuted(tool_name="search", tier="safe", decision="allow", ok=False))
    bus.publish(TurnCompleted(user_text="hi", reply_text="hello"))

    assert ("wake", True) in events
    assert ("tool", True) in events
    assert ("error", True) in events
    assert ("tool", False) in events
    assert ("done", True) in events


def test_hud_orb_accent_and_dock_toggle() -> None:
    hud = BeyondHud(enabled=True, title="Beyond")
    hud.start()
    try:
        assert hud._widget is not None
        assert hud._widget._expanded is False
        init_geo = hud._widget.geometry()
        hud._widget.toggle_expanded()
        QApplication.instance().processEvents()
        assert hud._widget._expanded is True
        hud._widget.toggle_expanded()
        QApplication.instance().processEvents()
        assert hud._widget._expanded is False
        end_geo = hud._widget._anim.endValue()
        assert end_geo.width() == init_geo.width()
        assert end_geo.height() == init_geo.height()
        assert hud._widget.orb.isVisible()
        hud.set_orb_accent("#06b6d4")
        hud.trigger_wake()
        hud.set_tool_active(True)
        hud.trigger_done()
        QApplication.instance().processEvents()
    finally:
        hud.close()
        QApplication.instance().processEvents()
