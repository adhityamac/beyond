"""Table-driven unit tests for beyond.core.state."""

from __future__ import annotations

import pytest

from beyond.core.events import EventBus, StateChanged
from beyond.core.state import (
    ALLOWED_TRANSITIONS,
    InvalidStateTransition,
    VoiceState,
    VoiceStateMachine,
)

_PATHS_FROM_IDLE: dict[VoiceState, tuple[VoiceState, ...]] = {
    VoiceState.IDLE: (),
    VoiceState.LISTENING: (VoiceState.LISTENING,),
    VoiceState.TRANSCRIBING: (VoiceState.LISTENING, VoiceState.TRANSCRIBING),
    VoiceState.THINKING: (
        VoiceState.LISTENING,
        VoiceState.TRANSCRIBING,
        VoiceState.THINKING,
    ),
    VoiceState.ACTING: (
        VoiceState.LISTENING,
        VoiceState.TRANSCRIBING,
        VoiceState.THINKING,
        VoiceState.ACTING,
    ),
    VoiceState.SPEAKING: (
        VoiceState.LISTENING,
        VoiceState.TRANSCRIBING,
        VoiceState.THINKING,
        VoiceState.SPEAKING,
    ),
    VoiceState.INTERRUPTED: (VoiceState.LISTENING, VoiceState.INTERRUPTED),
}

_LEGAL_PAIRS: list[tuple[VoiceState, VoiceState]] = [
    (src, dst)
    for src, targets in ALLOWED_TRANSITIONS.items()
    for dst in sorted(targets, key=lambda s: s.value)
]

_ILLEGAL_PAIRS: list[tuple[VoiceState, VoiceState]] = [
    (src, dst)
    for src in VoiceState
    for dst in VoiceState
    if dst not in ALLOWED_TRANSITIONS[src]
]


def _make_machine_at(
    target: VoiceState, bus: EventBus | None = None
) -> VoiceStateMachine:
    sm = VoiceStateMachine(bus=bus)
    for step in _PATHS_FROM_IDLE[target]:
        sm.transition(step)
    return sm


def test_initial_state_and_enum_members() -> None:
    sm = VoiceStateMachine()
    assert sm.state is VoiceState.IDLE
    assert {s.value for s in VoiceState} == {
        "IDLE",
        "LISTENING",
        "TRANSCRIBING",
        "THINKING",
        "ACTING",
        "SPEAKING",
        "INTERRUPTED",
    }
    assert set(ALLOWED_TRANSITIONS) == set(VoiceState)


@pytest.mark.parametrize(("src", "dst"), _LEGAL_PAIRS)
def test_legal_transitions_and_bus_emission(src: VoiceState, dst: VoiceState) -> None:
    bus = EventBus()
    events: list[StateChanged] = []
    sm = _make_machine_at(src, bus=bus)

    bus.subscribe(StateChanged, events.append)
    result = sm.transition(dst)

    assert result is dst
    assert sm.state is dst
    assert len(events) == 1
    assert events[0].previous == src.value
    assert events[0].current == dst.value


@pytest.mark.parametrize(("src", "dst"), _ILLEGAL_PAIRS)
def test_illegal_transitions_raise_and_do_not_emit(
    src: VoiceState, dst: VoiceState
) -> None:
    bus = EventBus()
    events: list[StateChanged] = []
    sm = _make_machine_at(src, bus=bus)

    bus.subscribe(StateChanged, events.append)
    with pytest.raises(InvalidStateTransition):
        sm.transition(dst)

    assert sm.state is src
    assert events == []


def test_unknown_state_raises_invalid_transition() -> None:
    sm = VoiceStateMachine()
    with pytest.raises(InvalidStateTransition):
        sm.transition("BOGUS")  # type: ignore[arg-type]
    assert sm.state is VoiceState.IDLE


@pytest.mark.parametrize(
    ("src", "expected_dst", "should_emit"),
    [
        (VoiceState.IDLE, VoiceState.IDLE, False),
        (VoiceState.LISTENING, VoiceState.INTERRUPTED, True),
        (VoiceState.TRANSCRIBING, VoiceState.INTERRUPTED, True),
        (VoiceState.THINKING, VoiceState.INTERRUPTED, True),
        (VoiceState.ACTING, VoiceState.INTERRUPTED, True),
        (VoiceState.SPEAKING, VoiceState.INTERRUPTED, True),
        (VoiceState.INTERRUPTED, VoiceState.INTERRUPTED, False),
    ],
)
def test_interrupt_behavior_across_all_states(
    src: VoiceState, expected_dst: VoiceState, should_emit: bool
) -> None:
    bus = EventBus()
    events: list[StateChanged] = []
    sm = _make_machine_at(src, bus=bus)

    bus.subscribe(StateChanged, events.append)
    result = sm.interrupt()

    assert result is expected_dst
    assert sm.state is expected_dst
    if should_emit:
        assert len(events) == 1
        assert events[0].previous == src.value
        assert events[0].current == VoiceState.INTERRUPTED.value
    else:
        assert events == []


def test_full_turn_and_tool_loop_without_bus() -> None:
    sm = VoiceStateMachine()
    sequence = [
        VoiceState.LISTENING,
        VoiceState.TRANSCRIBING,
        VoiceState.THINKING,
        VoiceState.ACTING,
        VoiceState.THINKING,
        VoiceState.SPEAKING,
        VoiceState.IDLE,
    ]
    for target in sequence:
        assert sm.transition(target) is target
    assert sm.state is VoiceState.IDLE
