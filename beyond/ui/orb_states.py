"""Neural orb state definitions, parameter table, easing, and hue math."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

OrbState = Literal[
    "idle",
    "wake",
    "listen",
    "easy",
    "normal",
    "hard",
    "tool",
    "speak",
    "success",
    "error",
]
Effort = Literal["easy", "normal", "hard"]

PARAM_NAMES: tuple[str, ...] = (
    "morph",
    "ring",
    "spin",
    "flow",
    "fire",
    "pulse",
    "heat",
    "ember",
    "ripple",
    "glitch",
    "bright",
    "core",
    "effort",
    "energy",
    "flush",
    "scatter",
)
PARAM_INDEX: dict[str, int] = {name: i for i, name in enumerate(PARAM_NAMES)}

# morph: dust cloud -> curling sheets; ring: tool gyroscope; spin/flow/pulse: speeds;
# fire: synapses firing; heat/ember: molten core; ripple: voice ripples; glitch: error bands;
# bright/core: light; effort: meter steps; energy: amber swirl; flush: amber surface; scatter: wisps.
ORB_PARAMS: dict[str, tuple[float, ...]] = {
    "idle":    (0.00, 0.0, 0.35, 0.10, 0.10, 0.5, 0.00, 0.00, 0.0, 0.0, 0.85, 0.15, 0.0, 0.05, 0.00, 0.00),
    "wake":    (0.04, 0.0, 0.70, 0.20, 0.35, 1.0, 0.15, 0.00, 0.3, 0.0, 1.15, 0.45, 0.0, 0.60, 1.00, 0.00),
    "listen":  (0.08, 0.0, 0.45, 0.20, 0.20, 0.8, 0.05, 0.00, 1.0, 0.0, 1.00, 0.30, 0.0, 0.20, 0.00, 0.12),
    "easy":    (0.40, 0.0, 0.60, 0.35, 0.25, 1.0, 0.12, 0.00, 0.0, 0.0, 1.00, 0.35, 1.0, 0.30, 0.00, 0.00),
    "normal":  (0.70, 0.0, 1.00, 0.60, 0.50, 1.6, 0.35, 0.15, 0.0, 0.0, 1.10, 0.50, 2.0, 0.55, 0.00, 0.00),
    "hard":    (1.00, 0.0, 2.00, 1.10, 0.97, 2.8, 0.95, 1.00, 0.0, 0.0, 1.30, 1.00, 3.0, 0.80, 0.00, 0.00),
    "tool":    (0.35, 0.9, 1.20, 0.80, 0.45, 2.0, 0.35, 0.00, 0.0, 0.0, 1.10, 0.55, 0.0, 0.45, 0.00, 0.00),
    "speak":   (0.62, 0.0, 0.80, 0.50, 0.60, 1.6, 0.30, 0.10, 0.0, 0.0, 1.15, 0.60, 0.0, 0.60, 0.00, 0.00),
    "success": (0.04, 0.0, 0.60, 0.30, 0.30, 1.0, 0.20, 0.00, 0.0, 0.0, 1.30, 0.70, 0.0, 0.80, 0.60, 0.00),
    "error":   (0.20, 0.0, 0.20, 0.10, 0.05, 0.3, 0.00, 0.00, 0.0, 1.0, 0.70, 0.10, 0.0, 0.00, 0.00, 1.00),
}

WAKE_S = 0.7
DONE_S = 1.8
ERROR_S = 2.6
DEFAULT_ORB_ACCENT = "#3b82f6"


@dataclass(frozen=True, slots=True)
class OrbInputs:
    """Live inputs used to resolve the active Neural Orb state."""

    phase: str = "idle"
    effort: str = "normal"
    tools: int = 0
    wake_at: float = -math.inf
    done_at: float = -math.inf
    error_at: float = -math.inf
    now: float = 0.0


def resolve_orb_state(inputs: OrbInputs) -> OrbState:
    """Resolve the active orb state: error > wake > active work > success > listen/idle."""
    if inputs.now - inputs.error_at < ERROR_S:
        return "error"
    if inputs.now - inputs.wake_at < WAKE_S:
        return "wake"
    phase = inputs.phase.strip().lower()
    if phase == "thinking":
        if inputs.tools > 0:
            return "tool"
        effort = inputs.effort.strip().lower()
        return effort if effort in ("easy", "normal", "hard") else "normal"  # type: ignore[return-value]
    if phase == "speaking":
        return "speak"
    if inputs.now - inputs.done_at < DONE_S:
        return "success"
    if phase == "listening":
        return "listen"
    return "idle"


class OrbParams:
    """Live 16-float parameter vector eased exponentially toward target state."""

    def __init__(self, tau: float = 0.32) -> None:
        self.tau = float(tau)
        self.v: list[float] = list(ORB_PARAMS["idle"])

    def step(self, state: str, dt: float) -> list[float]:
        """Advance parameters toward ``state`` by ``dt`` seconds."""
        target = ORB_PARAMS.get(state, ORB_PARAMS["idle"])
        clamped_dt = max(0.0, min(float(dt), 0.25))
        k = 1.0 - math.exp(-clamped_dt / self.tau)
        for j, tgt in enumerate(target):
            self.v[j] += (tgt - self.v[j]) * k
        return self.v

    def get(self, name: str) -> float:
        """Return the current smoothed value for parameter ``name``."""
        return self.v[PARAM_INDEX[name]]


def hue_angle(hex_color: str) -> float:
    """Compute the YIQ hue angle (radians) of a ``#rrggbb`` hex color."""
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) < 6:
        return 0.0
    try:
        n = int(cleaned[:6], 16)
    except ValueError:
        return 0.0
    r = ((n >> 16) & 255) / 255.0
    g = ((n >> 8) & 255) / 255.0
    b = (n & 255) / 255.0
    i_comp = 0.596 * r - 0.274 * g - 0.322 * b
    q_comp = 0.211 * r - 0.523 * g + 0.312 * b
    return math.atan2(q_comp, i_comp)


ULTRON_RED_HUE = hue_angle(DEFAULT_ORB_ACCENT)


class OrbStateTracker:
    """Shared state, easing, and timing tracker for GL and 2D orb renderers."""

    def __init__(self) -> None:
        import time

        self.phase = "idle"
        self.effort = "normal"
        self.tools = 0
        self.accent = DEFAULT_ORB_ACCENT
        self.amp = 0.0
        self.listen = 0.0
        self.target_level = 0.0
        self.dimmed = False

        now = time.monotonic()
        self.start_t = now
        self.last_t = now
        self.wake_at = -math.inf
        self.done_at = -math.inf
        self.error_at = -math.inf
        self.last_orb_state = "idle"
        self.state_changed_at = now

        self.params = OrbParams(tau=0.32)
        self.yaw = 0.0
        self.field = 0.0
        self.pulse = 0.0
        self.ringspin = 0.0
        self.swirl = 0.0

    def step(self) -> tuple[float, float, str, list[float], float]:
        import time

        now = time.monotonic()
        dt = min(max(now - self.last_t, 0.0), 0.1)
        self.last_t = now
        t = now - self.start_t

        target_amp = self.target_level if self.phase == "speaking" else 0.0
        target_listen = max(0.15, self.target_level) if self.phase == "listening" else 0.0
        self.amp += (target_amp - self.amp) * 0.25
        self.listen += (target_listen - self.listen) * 0.25

        orb_state = resolve_orb_state(
            OrbInputs(
                phase=self.phase,
                effort=self.effort,
                tools=self.tools,
                wake_at=self.wake_at,
                done_at=self.done_at,
                error_at=self.error_at,
                now=now,
            )
        )
        if orb_state != self.last_orb_state:
            self.last_orb_state = orb_state
            self.state_changed_at = now

        p = self.params.step(orb_state, dt)
        self.yaw += p[PARAM_INDEX["spin"]] * 0.55 * dt
        self.field += p[PARAM_INDEX["flow"]] * 0.32 * dt
        self.pulse += p[PARAM_INDEX["pulse"]] * dt
        self.ringspin += p[PARAM_INDEX["ring"]] * 1.2 * dt
        self.swirl += p[PARAM_INDEX["spin"]] * 0.3 * dt
        return t, dt, orb_state, p, now - self.state_changed_at
