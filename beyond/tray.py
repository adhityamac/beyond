"""System tray controller for Beyond with graceful headless fallback."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

__all__ = ["TrayController"]


def _import_pystray() -> Any:
    """Import and return the pystray module."""
    import pystray

    return pystray


def _default_icon_image() -> Any:
    """Create a simple 64x64 RGBA tray icon using Pillow."""
    from PIL import Image, ImageDraw

    image = Image.new("RGBA", (64, 64), (24, 24, 27, 255))
    draw = ImageDraw.Draw(image)
    draw.ellipse((12, 12, 52, 52), fill=(16, 185, 129, 255))
    return image


class TrayController:
    """Thread-safe system tray icon controller backed by ``pystray``.

    Degrades gracefully to a no-op when ``enabled=False``, when ``pystray`` is
    not installed, or when no system tray/display is available.
    """

    def __init__(
        self,
        enabled: bool = True,
        on_toggle_pill: Callable[[], None] | None = None,
        on_toggle_dnd: Callable[[], None] | None = None,
        on_toggle_wake: Callable[[], None] | None = None,
        on_quit: Callable[[], None] | None = None,
        icon_factory: Callable[[], Any] | None = None,
        on_stop: Callable[[], None] | None = None,
        on_mute: Callable[[bool], None] | None = None,
    ) -> None:
        self._enabled = bool(enabled)
        self._on_toggle_pill = on_toggle_pill
        self._on_toggle_dnd = on_toggle_dnd
        self._on_toggle_wake = on_toggle_wake
        self._on_quit = on_quit
        self._icon_factory = icon_factory
        self._on_stop = on_stop
        self._on_mute = on_mute

        self._lock = threading.Lock()
        self._muted = False
        self._running = False
        self._icon: Any = None
        self._thread: threading.Thread | None = None

    def _invoke(self, callback: Callable[[], None] | None, label: str) -> None:
        """Invoke a tray menu callback safely."""
        if callback is None:
            return
        try:
            callback()
        except Exception as exc:
            logger.warning("Tray callback '%s' raised an error: %s", label, exc)

    def trigger_stop(self) -> None:
        """Invoke the stop callback safely."""
        self._invoke(self._on_stop, "stop")

    def toggle_mute(self) -> bool:
        """Toggle mute state, notify on_mute, and return the new muted state."""
        with self._lock:
            self._muted = not self._muted
            muted = self._muted
        if self._on_mute is not None:
            try:
                self._on_mute(muted)
            except Exception as exc:
                logger.warning("Tray callback 'mute' raised an error: %s", exc)
        return muted

    def _handle_quit(self, icon: Any = None, item: Any = None) -> None:
        """Invoke the quit callback and stop the tray icon."""
        self._invoke(self._on_quit, "quit")
        self.stop()

    def _build_menu(self, pystray_mod: Any) -> Any:
        """Construct the pystray Menu for Beyond."""
        items: list[Any] = [
            pystray_mod.MenuItem(
                "Toggle Pill",
                lambda icon=None, item=None: self._invoke(self._on_toggle_pill, "toggle_pill"),
            ),
            pystray_mod.MenuItem(
                "Toggle DND",
                lambda icon=None, item=None: self._invoke(self._on_toggle_dnd, "toggle_dnd"),
            ),
            pystray_mod.MenuItem(
                "Toggle Wake Word",
                lambda icon=None, item=None: self._invoke(self._on_toggle_wake, "toggle_wake"),
            ),
        ]
        if self._on_mute is not None:
            items.append(
                pystray_mod.MenuItem(
                    "Toggle Mute",
                    lambda icon=None, item=None: self.toggle_mute(),
                )
            )
        if self._on_stop is not None:
            items.append(
                pystray_mod.MenuItem(
                    "Stop",
                    lambda icon=None, item=None: self.trigger_stop(),
                )
            )
        separator = getattr(pystray_mod.Menu, "SEPARATOR", None)
        if separator is not None:
            items.append(separator)
        items.append(pystray_mod.MenuItem("Quit", self._handle_quit))
        return pystray_mod.Menu(*items)

    def _create_image(self) -> Any:
        """Build the tray icon image using icon_factory or the default Pillow icon."""
        if self._icon_factory is not None:
            return self._icon_factory()
        return _default_icon_image()

    def _run_tray(self, icon: Any) -> None:
        """Run the pystray event loop on the dedicated tray thread."""
        try:
            icon.run()
        except Exception as exc:
            logger.warning("Tray icon unavailable or stopped with error: %s", exc)
        finally:
            with self._lock:
                self._running = False
                if self._icon is icon:
                    self._icon = None

    def start(self) -> None:
        """Start the system tray icon on a background daemon thread."""
        with self._lock:
            if not self._enabled or self._running:
                return

            try:
                pystray_mod = _import_pystray()
            except Exception as exc:
                logger.info("pystray unavailable; tray disabled: %s", exc)
                return

            try:
                image = self._create_image()
                menu = self._build_menu(pystray_mod)
                icon = pystray_mod.Icon("beyond", image, "Beyond", menu)
            except Exception as exc:
                logger.warning("Failed to initialize tray icon: %s", exc)
                return

            self._icon = icon
            self._running = True
            thread = threading.Thread(
                target=self._run_tray,
                args=(icon,),
                name="beyond-tray",
                daemon=True,
            )
            self._thread = thread

        thread.start()
        # Allow immediate synchronous startup failures (e.g. no display) to settle.
        thread.join(timeout=0.02)

    def stop(self) -> None:
        """Stop the system tray icon if running."""
        with self._lock:
            icon = self._icon
            thread = self._thread
            self._running = False
            self._icon = None
            self._thread = None

        if icon is not None:
            try:
                icon.stop()
            except Exception as exc:
                logger.debug("Ignoring error while stopping tray icon: %s", exc)

        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    def is_running(self) -> bool:
        """Return True if the tray icon loop is currently active."""
        with self._lock:
            if not self._running:
                return False
            if self._thread is not None and not self._thread.is_alive():
                self._running = False
                return False
            return True
