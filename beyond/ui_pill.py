"""Compact always-on-top status pill UI for Beyond."""

from __future__ import annotations

import logging
import queue
import threading
from typing import Any, Callable

logger = logging.getLogger(__name__)

POLL_INTERVAL_MS = 50
PILL_BG = "#18181b"
PILL_FG = "#f4f4f5"
PILL_SUBTLE = "#a1a1aa"
PILL_BORDER = "#27272a"
DRAG_THRESHOLD_PX = 4
SCREEN_MARGIN_PX = 16

STATE_STYLES: dict[str, tuple[str, str]] = {
    "idle": ("#64748b", "Idle"),
    "listening": ("#10b981", "Listening"),
    "thinking": ("#f59e0b", "Thinking"),
    "speaking": ("#06b6d4", "Speaking"),
    "dnd": ("#8b5cf6", "DND"),
}

INTERRUPTIBLE_STATES = frozenset({"speaking", "thinking"})


def _import_tkinter() -> Any:
    """Import and return the stdlib tkinter module."""
    import tkinter as tk

    return tk


class StatusPill:
    """Thread-safe, borderless always-on-top status pill backed by tkinter.

    When ``enabled`` is ``False`` or tkinter/display initialization fails
    (for example in headless CI), all public methods degrade gracefully to
    safe no-ops while still tracking ``current_state()``.
    """

    def __init__(
        self,
        on_interrupt: Callable[[], None] | None = None,
        enabled: bool = True,
        title: str = "Beyond",
        on_stop: Callable[[], None] | None = None,
        on_mute: Callable[[bool], None] | None = None,
    ) -> None:
        self._on_interrupt = on_interrupt
        self._on_stop = on_stop
        self._on_mute = on_mute
        self._enabled = bool(enabled)
        self._title = title

        self._state = "idle"
        self._visible = True
        self._muted = False
        self._lock = threading.Lock()
        self._queue: queue.Queue[tuple[str, Any]] = queue.Queue()

        self._thread: threading.Thread | None = None
        self._started = False
        self._closed = False
        self._tk_available = True
        self._ready_event = threading.Event()

        self._root: Any = None
        self._canvas: Any = None
        self._dot_id: Any = None
        self._label: Any = None
        self._mute_btn: Any = None

        self._drag_start_x_root = 0
        self._drag_start_y_root = 0
        self._win_start_x = 0
        self._win_start_y = 0
        self._dragged = False

    def start(self) -> None:
        """Start the dedicated tkinter UI daemon thread if enabled."""
        with self._lock:
            if not self._enabled or self._started or self._closed:
                return
            self._started = True
            self._ready_event.clear()
            thread = threading.Thread(
                target=self._run_ui,
                name="beyond-status-pill",
                daemon=True,
            )
            self._thread = thread

        thread.start()
        self._ready_event.wait(timeout=2.0)

    def set_state(self, state: str) -> None:
        """Update the pill state safely from any thread."""
        if state not in STATE_STYLES:
            raise ValueError(f"Unsupported pill state: {state!r}")

        with self._lock:
            self._state = state
            can_enqueue = self._enabled and not self._closed and self._tk_available

        if can_enqueue:
            self._queue.put(("state", state))

    def set_visible(self, visible: bool) -> None:
        """Show or hide the pill window safely from any thread."""
        visible_bool = bool(visible)
        with self._lock:
            self._visible = visible_bool
            can_enqueue = self._enabled and not self._closed and self._tk_available

        if can_enqueue:
            self._queue.put(("visible", visible_bool))

    def close(self) -> None:
        """Close the pill window and stop its UI thread."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            thread = self._thread
            can_enqueue = self._enabled and self._tk_available

        if can_enqueue:
            self._queue.put(("close", None))

        if (
            thread is not None
            and thread.is_alive()
            and threading.current_thread() is not thread
        ):
            thread.join(timeout=1.0)

    def current_state(self) -> str:
        """Return the current pill state."""
        with self._lock:
            return self._state

    @property
    def is_muted(self) -> bool:
        """Return whether microphone/audio is currently muted."""
        with self._lock:
            return self._muted

    def trigger_stop(self) -> None:
        """Invoke the stop callback safely."""
        if self._on_stop is None:
            return
        try:
            self._on_stop()
        except Exception:
            logger.exception("Error in StatusPill on_stop callback")

    def toggle_mute(self) -> bool:
        """Toggle mute state, notify on_mute, and return the new muted state."""
        with self._lock:
            self._muted = not self._muted
            muted = self._muted
            can_enqueue = self._enabled and not self._closed and self._tk_available

        if can_enqueue:
            self._queue.put(("mute", muted))

        if self._on_mute is not None:
            try:
                self._on_mute(muted)
            except Exception:
                logger.exception("Error in StatusPill on_mute callback")
        return muted

    def _run_ui(self) -> None:
        """Initialize tkinter widgets and run the UI event loop."""
        try:
            tk = _import_tkinter()
            root = tk.Tk()
        except Exception as exc:
            logger.debug("StatusPill disabled; tkinter unavailable: %s", exc)
            with self._lock:
                self._tk_available = False
            self._ready_event.set()
            return

        try:
            self._root = root
            self._build_ui(tk, root)
            self._apply_state(self.current_state())
            with self._lock:
                initial_visible = self._visible
                already_closed = self._closed
            if not initial_visible:
                root.withdraw()
            if already_closed:
                root.destroy()
                return
            root.after(POLL_INTERVAL_MS, self._poll_queue)
            self._ready_event.set()
            root.mainloop()
        except Exception as exc:
            logger.debug("StatusPill UI loop exited with error: %s", exc)
            with self._lock:
                self._tk_available = False
            self._ready_event.set()
        finally:
            self._root = None
            self._canvas = None
            self._dot_id = None
            self._label = None
            self._mute_btn = None

    def _build_ui(self, tk: Any, root: Any) -> None:
        """Configure the borderless, topmost, compact dark pill widgets."""
        root.title(self._title)
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.configure(bg=PILL_BG)

        frame = tk.Frame(
            root,
            bg=PILL_BG,
            highlightbackground=PILL_BORDER,
            highlightthickness=1,
            padx=10,
            pady=6,
        )
        frame.pack(fill="both", expand=True)

        canvas = tk.Canvas(
            frame,
            width=12,
            height=12,
            bg=PILL_BG,
            highlightthickness=0,
            bd=0,
        )
        dot_id = canvas.create_oval(2, 2, 10, 10, fill=STATE_STYLES["idle"][0], outline="")
        canvas.pack(side="left", padx=(0, 8))

        label = tk.Label(
            frame,
            text=f"{self._title} · {STATE_STYLES['idle'][1]}",
            bg=PILL_BG,
            fg=PILL_FG,
            font=("Segoe UI", 9, "bold"),
        )
        label.pack(side="left")

        self._canvas = canvas
        self._dot_id = dot_id
        self._label = label

        button_cls = getattr(tk, "Button", None)
        if button_cls is not None:
            btn_kw = {
                "bg": PILL_BG,
                "fg": PILL_SUBTLE,
                "bd": 0,
                "highlightthickness": 1,
                "highlightcolor": PILL_FG,
                "highlightbackground": PILL_BG,
                "font": ("Segoe UI", 8),
                "padx": 6,
                "pady": 4,
            }
            if self._on_mute is not None:
                mute_text = "Unmute" if self.is_muted else "Mute"
                self._mute_btn = button_cls(
                    frame, text=mute_text, command=self.toggle_mute, **btn_kw
                )
                self._mute_btn.pack(side="left", padx=(6, 0))
                self._mute_btn.bind("<Return>", lambda _e: self.toggle_mute())
            if self._on_stop is not None:
                stop_btn = button_cls(
                    frame, text="Stop", command=self.trigger_stop, **btn_kw
                )
                stop_btn.pack(side="left", padx=(4, 0))
                stop_btn.bind("<Return>", lambda _e: self.trigger_stop())
                root.bind("<Escape>", lambda _e: self.trigger_stop())

        for widget in (root, frame, canvas, label):
            widget.bind("<ButtonPress-1>", self._on_press)
            widget.bind("<B1-Motion>", self._on_motion)
            widget.bind("<ButtonRelease-1>", self._on_release)

        root.update_idletasks()
        screen_w = int(root.winfo_screenwidth())
        pill_w = int(root.winfo_reqwidth()) or 140
        x = max(0, screen_w - pill_w - SCREEN_MARGIN_PX)
        y = SCREEN_MARGIN_PX
        root.geometry(f"+{x}+{y}")

    def _poll_queue(self) -> None:
        """Drain pending UI commands and reschedule polling."""
        root = self._root
        if root is None:
            return

        should_stop = False
        while True:
            try:
                cmd, value = self._queue.get_nowait()
            except queue.Empty:
                break

            if cmd == "state":
                self._apply_state(value)
            elif cmd == "visible":
                self._apply_visible(bool(value))
            elif cmd == "mute":
                if self._mute_btn is not None:
                    self._mute_btn.config(text="Unmute" if bool(value) else "Mute")
            elif cmd == "close":
                should_stop = True

        if should_stop:
            try:
                root.quit()
            except Exception:
                pass
            try:
                root.destroy()
            except Exception:
                pass
            return

        root.after(POLL_INTERVAL_MS, self._poll_queue)

    def _apply_state(self, state: str) -> None:
        """Update dot color and label text on the UI thread."""
        color, state_label = STATE_STYLES[state]
        if self._canvas is not None and self._dot_id is not None:
            self._canvas.itemconfig(self._dot_id, fill=color)
        if self._label is not None:
            self._label.config(text=f"{self._title} · {state_label}")

    def _apply_visible(self, visible: bool) -> None:
        """Show or hide the root window on the UI thread."""
        root = self._root
        if root is None:
            return
        if visible:
            root.deiconify()
            root.attributes("-topmost", True)
        else:
            root.withdraw()

    def _on_press(self, event: Any) -> None:
        """Record initial pointer and window coordinates for drag/click detection."""
        self._drag_start_x_root = int(event.x_root)
        self._drag_start_y_root = int(event.y_root)
        self._dragged = False
        if self._root is not None:
            self._win_start_x = int(self._root.winfo_x())
            self._win_start_y = int(self._root.winfo_y())

    def _on_motion(self, event: Any) -> None:
        """Move the pill window as the user drags it."""
        dx = int(event.x_root) - self._drag_start_x_root
        dy = int(event.y_root) - self._drag_start_y_root
        if abs(dx) >= DRAG_THRESHOLD_PX or abs(dy) >= DRAG_THRESHOLD_PX:
            self._dragged = True
        if self._dragged and self._root is not None:
            new_x = self._win_start_x + dx
            new_y = self._win_start_y + dy
            self._root.geometry(f"+{new_x}+{new_y}")

    def _on_release(self, _event: Any) -> None:
        """Invoke on_interrupt on a clean click when speaking or thinking."""
        was_dragged = self._dragged
        self._dragged = False
        if was_dragged:
            return
        if self.current_state() in INTERRUPTIBLE_STATES and self._on_interrupt is not None:
            try:
                self._on_interrupt()
            except Exception:
                logger.exception("Error in StatusPill on_interrupt callback")
