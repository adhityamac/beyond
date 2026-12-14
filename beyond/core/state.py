"""Explicit voice-assistant state machine for Beyond core."""

from __future__ import annotations

from enum import Enum

from beyond.core.events import EventBus, StateChanged


class VoiceState(str, Enum):
    """Discrete lifecycle states of a voice assistant turn."""

    IDLE = "IDLE"
    LISTENING = "LISTENING"
    TRANSCRIBING = "TRANSCRIBING"
    THINKING = "THINKING"
    ACTING = "ACTING"
    SPEAKING = "SPEAKING"
    INTERRUPTED = "INTERRUPTED"


class InvalidStateTransition(ValueError):
    """Raised when a VoiceStateMachine transition is not permitted."""


ALLOWED_TRANSITIONS: dict[VoiceState, frozenset[VoiceState]] = {
    VoiceState.IDLE: frozenset({VoiceState.LISTENING}),
    VoiceState.LISTENING: frozenset(
        {VoiceState.TRANSCRIBING, VoiceState.IDLE, VoiceState.INTERRUPTED}
    ),
    VoiceState.TRANSCRIBING: frozenset(
        {VoiceState.THINKING, VoiceState.IDLE, VoiceState.INTERRUPTED}
    ),
    VoiceState.THINKING: frozenset(
        {VoiceState.ACTING, VoiceState.SPEAKING, VoiceState.IDLE, VoiceState.INTERRUPTED}
    ),
    VoiceState.ACTING: frozenset(
        {VoiceState.THINKING, VoiceState.SPEAKING, VoiceState.IDLE, VoiceState.INTERRUPTED}
    ),
    VoiceState.SPEAKING: frozenset(
        {VoiceState.IDLE, VoiceState.LISTENING, VoiceState.INTERRUPTED}
    ),
    VoiceState.INTERRUPTED: frozenset({VoiceState.IDLE, VoiceState.LISTENING}),
}


class VoiceStateMachine:
    """Explicit state machine governing voice assistant turn transitions."""

    def __init__(self, bus: EventBus | None = None) -> None:
        self._state: VoiceState = VoiceState.IDLE
        self._bus: EventBus | None = bus

    @property
    def state(self) -> VoiceState:
        """Return the current voice state."""
        return self._state

    def transition(self, target: VoiceState) -> VoiceState:
        """Transition to ``target`` if permitted, emitting ``StateChanged`` on the bus."""
        if not isinstance(target, VoiceState):
            try:
                target = VoiceState(target)
            except ValueError as exc:
                raise InvalidStateTransition(f"Unknown voice state: {target!r}") from exc

        allowed = ALLOWED_TRANSITIONS[self._state]
        if target not in allowed:
            raise InvalidStateTransition(
                f"Cannot transition from {self._state.value} to {target.value}"
            )

        previous = self._state
        self._state = target
        if self._bus is not None:
            self._bus.publish(StateChanged(previous=previous.value, current=target.value))
        return self._state

    def interrupt(self) -> VoiceState:
        """Interrupt active processing or return current state if already idle/interrupted.

        - In ``THINKING``, ``ACTING``, ``SPEAKING``, ``LISTENING``, or ``TRANSCRIBING``:
          transitions to ``INTERRUPTED`` and emits ``StateChanged``.
        - In ``IDLE`` or ``INTERRUPTED``: no-op; returns current state without emitting.
        """
        if self._state in {VoiceState.IDLE, VoiceState.INTERRUPTED}:
            return self._state
        return self.transition(VoiceState.INTERRUPTED)
