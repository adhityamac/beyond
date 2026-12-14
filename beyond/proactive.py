"""Proactive background monitoring, alerts, and briefings for Beyond."""

from __future__ import annotations

import datetime
import logging
import threading
from collections.abc import Sequence
from typing import Any, Callable

import psutil

logger = logging.getLogger(__name__)

__all__ = ["ProactiveEngine"]


def _default_metrics() -> dict[str, Any]:
    """Collect current CPU, RAM, and battery metrics via psutil."""
    cpu = float(psutil.cpu_percent(interval=None))
    mem = psutil.virtual_memory()
    battery = psutil.sensors_battery()
    return {
        "cpu_percent": cpu,
        "ram_percent": float(mem.percent),
        "battery_percent": float(battery.percent) if battery is not None else None,
        "battery_plugged": bool(battery.power_plugged) if battery is not None else None,
    }


def _normalize_hhmm(raw: str) -> str:
    """Normalize an ``HH:MM`` time string to zero-padded ``HH:MM``."""
    cleaned = raw.strip()
    parts = cleaned.split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid briefing time {raw!r}; expected HH:MM.")
    hour = int(parts[0])
    minute = int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Invalid briefing time {raw!r}; hour/minute out of range.")
    return f"{hour:02d}:{minute:02d}"


def _parse_hhmm(raw: str) -> datetime.time:
    """Parse a normalized ``HH:MM`` string into a ``datetime.time``."""
    normalized = _normalize_hhmm(raw)
    hour_str, minute_str = normalized.split(":")
    return datetime.time(int(hour_str), int(minute_str))


def _is_pid_running(pid: int) -> bool:
    """Return True if ``pid`` refers to a live, non-zombie process."""
    if not psutil.pid_exists(pid):
        return False
    try:
        proc = psutil.Process(pid)
        if not proc.is_running():
            return False
        return proc.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied:
        return True


class ProactiveEngine:
    """Thread-safe proactive monitor for system health, process exits, and briefings."""

    def __init__(
        self,
        on_alert: Callable[[str], None] | None = None,
        on_state: Callable[[str], None] | None = None,
        is_busy_fn: Callable[[], bool] | None = None,
        metrics_fn: Callable[[], dict[str, Any]] | None = None,
        timers_fn: Callable[[], list[dict[str, Any]]] | None = None,
        low_battery_threshold: int = 20,
        high_ram_threshold: int = 90,
        briefing_times: Sequence[str] = (),
        poll_interval: float = 15.0,
        cooldown_seconds: float = 900.0,
        now_fn: Callable[[], datetime.datetime] | None = None,
        quiet_hours: tuple[str, str] | None = None,
        fullscreen_fn: Callable[[], bool] | None = None,
    ) -> None:
        self._on_alert = on_alert
        self._on_state = on_state
        self._is_busy_fn = is_busy_fn
        self._metrics_fn = metrics_fn or _default_metrics
        self._timers_fn = timers_fn
        self._low_battery_threshold = int(low_battery_threshold)
        self._high_ram_threshold = int(high_ram_threshold)
        self._briefing_times = tuple(_normalize_hhmm(t) for t in briefing_times)
        self._poll_interval = max(0.05, float(poll_interval))
        self._cooldown_seconds = max(0.0, float(cooldown_seconds))
        self._now_fn = now_fn or datetime.datetime.now
        if quiet_hours is not None:
            if len(quiet_hours) != 2:
                raise ValueError("quiet_hours must be a (start, end) tuple of HH:MM strings.")
            self._quiet_hours: tuple[datetime.time, datetime.time] | None = (
                _parse_hhmm(quiet_hours[0]),
                _parse_hhmm(quiet_hours[1]),
            )
        else:
            self._quiet_hours = None
        self._fullscreen_fn = fullscreen_fn

        self._lock = threading.RLock()
        self._dnd = False
        self._last_battery_alert: datetime.datetime | None = None
        self._last_ram_alert: datetime.datetime | None = None
        self._sent_briefings: dict[str, datetime.date] = {}
        self._watched_processes: dict[str, set[int]] = {}
        self._pending_alerts: list[str] = []

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def dnd(self) -> bool:
        """Whether Do Not Disturb mode is currently enabled."""
        with self._lock:
            return self._dnd

    def is_quiet_hours(self, now: datetime.datetime | None = None) -> bool:
        """Return True if ``now`` falls within configured quiet hours."""
        if self._quiet_hours is None:
            return False
        current = (now if now is not None else self._now_fn()).time()
        start, end = self._quiet_hours
        if start <= end:
            return start <= current < end
        return current >= start or current < end

    def should_suppress_alert(self, now: datetime.datetime | None = None) -> bool:
        """Return True if alerts should be suppressed due to DND, quiet hours, or fullscreen."""
        with self._lock:
            if self._dnd:
                return True
        if self.is_quiet_hours(now):
            return True
        if self._fullscreen_fn is not None:
            try:
                if bool(self._fullscreen_fn()):
                    return True
            except Exception:
                logger.exception("fullscreen_fn raised an error")
        return False

    def set_dnd(self, enabled: bool) -> str:
        """Enable or disable Do Not Disturb mode and emit ``dnd``/``idle`` state."""
        flag = bool(enabled)
        with self._lock:
            self._dnd = flag
            if flag:
                self._pending_alerts.clear()
        self._emit_state("dnd" if flag else "idle")
        return "Do Not Disturb enabled." if flag else "Do Not Disturb disabled."

    def watch_process(self, target: str) -> str:
        """Track a currently running process by PID or name substring.

        Alerts ``"<target> has finished."`` when all matching PIDs exit.
        """
        clean = (target or "").strip()
        if not clean:
            return "Please specify a process name or PID to watch."

        matched_pids: set[int] = set()
        if clean.isdigit():
            pid = int(clean)
            if _is_pid_running(pid):
                matched_pids.add(pid)
        else:
            needle = clean.lower()
            for proc in psutil.process_iter(["pid", "name"]):
                try:
                    name = (proc.info.get("name") or "").lower()
                    pid = int(proc.info["pid"])
                except (KeyError, TypeError, ValueError, psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
                if needle in name:
                    matched_pids.add(pid)

        if not matched_pids:
            return f"No running process matching '{clean}' found."

        with self._lock:
            existing = self._watched_processes.get(clean)
            if existing is None:
                self._watched_processes[clean] = matched_pids
            else:
                existing.update(matched_pids)

        count = len(matched_pids)
        noun = "process" if count == 1 else "processes"
        return f"Watching '{clean}' ({count} {noun}). I will let you know when it finishes."

    def build_briefing(self) -> str:
        """Build a concise spoken briefing with time, system metrics, and active timers."""
        now = self._now_fn()
        time_str = now.strftime("%H:%M")

        metrics = self._safe_metrics()
        cpu = metrics.get("cpu_percent")
        ram = metrics.get("ram_percent")
        battery = metrics.get("battery_percent")
        plugged = metrics.get("battery_plugged")

        metric_parts: list[str] = []
        if cpu is not None:
            metric_parts.append(f"CPU is at {float(cpu):.0f}%")
        if ram is not None:
            metric_parts.append(f"RAM is at {float(ram):.0f}%")
        if battery is not None:
            if plugged is True:
                plug_note = " (plugged in)"
            elif plugged is False:
                plug_note = " (on battery)"
            else:
                plug_note = ""
            metric_parts.append(f"battery is at {float(battery):.0f}%{plug_note}")

        timers = self._safe_timers()
        timer_count = len(timers)
        if timer_count == 0:
            timer_part = "You have no active timers."
        elif timer_count == 1:
            timer_part = "You have 1 active timer."
        else:
            timer_part = f"You have {timer_count} active timers."

        if metric_parts:
            return f"It is {time_str}. {', '.join(metric_parts)}. {timer_part}"
        return f"It is {time_str}. {timer_part}"

    def build_grounded_briefing(
        self,
        *,
        extra_sections: dict[str, str] | None = None,
    ) -> str:
        """Build a sectioned briefing grounded strictly to observed local state."""
        now = self._now_fn()
        metrics = self._safe_metrics()
        timers = self._safe_timers()
        with self._lock:
            watched = sorted(self._watched_processes.keys())

        lines = [
            "GROUNDING: Summarize only the provided items below; do not invent facts.",
            f"TIME: {now.strftime('%A, %d %B %Y, %H:%M')}",
        ]
        sys_parts = [
            f"{k}={v}" for k, v in metrics.items() if v is not None
        ]
        lines.append(f"SYSTEM: {', '.join(sys_parts) if sys_parts else 'unavailable'}")
        lines.append(
            f"TIMERS: {len(timers)} active"
            + (f" ({', '.join(str(t) for t in timers[:5])})" if timers else "")
        )
        lines.append(f"WATCHES: {', '.join(watched) if watched else 'none'}")
        if extra_sections:
            for key, val in extra_sections.items():
                clean_k = str(key).strip().upper()
                clean_v = str(val).strip()
                if clean_k and clean_v:
                    lines.append(f"{clean_k}: {clean_v}")
        return "\n".join(lines)

    def check_once(self) -> list[str]:
        """Run one proactive evaluation cycle and dispatch any due alerts.

        Returns:
            List of alert strings actually dispatched during this cycle.
        """
        now = self._now_fn()
        metrics = self._safe_metrics()
        suppressed = self.should_suppress_alert(now)

        with self._lock:
            watched_snapshot = {k: set(v) for k, v in self._watched_processes.items()}

        new_alerts: list[str] = []

        # 1. Watched process exits
        finished_targets: list[str] = []
        for target, pids in watched_snapshot.items():
            if not any(_is_pid_running(pid) for pid in pids):
                finished_targets.append(target)
                new_alerts.append(f"{target} has finished.")

        if finished_targets:
            with self._lock:
                for target in finished_targets:
                    self._watched_processes.pop(target, None)

        # 2. Scheduled HH:MM briefings (at most once per day per configured time)
        hhmm = now.strftime("%H:%M")
        today = now.date()
        if hhmm in self._briefing_times:
            should_brief = False
            with self._lock:
                if self._sent_briefings.get(hhmm) != today:
                    self._sent_briefings[hhmm] = today
                    should_brief = True
            if should_brief and not suppressed:
                new_alerts.append(self.build_briefing())

        # 3. Low battery (only when unplugged) & High RAM with cooldowns
        if not suppressed:
            battery = metrics.get("battery_percent")
            plugged = metrics.get("battery_plugged")
            if (
                battery is not None
                and plugged is False
                and float(battery) <= self._low_battery_threshold
            ):
                with self._lock:
                    if self._cooldown_elapsed(self._last_battery_alert, now):
                        self._last_battery_alert = now
                        new_alerts.append(f"Warning: battery is low at {float(battery):.0f}%.")

            ram = metrics.get("ram_percent")
            if ram is not None and float(ram) >= self._high_ram_threshold:
                with self._lock:
                    if self._cooldown_elapsed(self._last_ram_alert, now):
                        self._last_ram_alert = now
                        new_alerts.append(f"Warning: memory usage is high at {float(ram):.0f}%.")

        if suppressed:
            with self._lock:
                self._pending_alerts.clear()
            return []

        is_busy = False
        if self._is_busy_fn is not None:
            try:
                is_busy = bool(self._is_busy_fn())
            except Exception:
                logger.exception("is_busy_fn raised an error")
                is_busy = False

        if is_busy:
            if new_alerts:
                with self._lock:
                    self._pending_alerts.extend(new_alerts)
            return []

        with self._lock:
            to_dispatch = list(self._pending_alerts) + new_alerts
            self._pending_alerts.clear()

        for msg in to_dispatch:
            self._emit_alert(msg)

        return to_dispatch

    def start(self) -> None:
        """Start the background daemon polling thread."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            thread = threading.Thread(
                target=self._run_loop,
                name="beyond-proactive",
                daemon=True,
            )
            self._thread = thread
            thread.start()

    def stop(self) -> None:
        """Stop the background polling thread and wait briefly for exit."""
        self._stop_event.set()
        with self._lock:
            thread = self._thread
            self._thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.check_once()
            except Exception:
                logger.exception("Error in ProactiveEngine poll loop")
            self._stop_event.wait(self._poll_interval)

    def _cooldown_elapsed(
        self, last_dt: datetime.datetime | None, now: datetime.datetime
    ) -> bool:
        if last_dt is None:
            return True
        return (now - last_dt).total_seconds() >= self._cooldown_seconds

    def _safe_metrics(self) -> dict[str, Any]:
        try:
            data = self._metrics_fn()
            return data if isinstance(data, dict) else {}
        except Exception:
            logger.exception("metrics_fn raised an error")
            return {}

    def _safe_timers(self) -> list[dict[str, Any]]:
        if self._timers_fn is None:
            return []
        try:
            data = self._timers_fn()
            return data if isinstance(data, list) else []
        except Exception:
            logger.exception("timers_fn raised an error")
            return []

    def _emit_alert(self, message: str) -> None:
        if self._on_alert is not None:
            try:
                self._on_alert(message)
            except Exception:
                logger.exception("on_alert callback raised an error")

    def _emit_state(self, state: str) -> None:
        if self._on_state is not None:
            try:
                self._on_state(state)
            except Exception:
                logger.exception("on_state callback raised an error")
