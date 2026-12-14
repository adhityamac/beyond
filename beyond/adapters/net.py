"""Cached network connectivity adapter implementing ``beyond.ports.Net``."""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Callable

_MAX_TIMEOUT_S = 1.5


class OnlineNetAdapter:
    """``beyond.ports.Net`` adapter using a short TCP probe with a TTL cache."""

    def __init__(
        self,
        host: str = "1.1.1.1",
        port: int = 53,
        timeout_s: float = 1.0,
        ttl_s: float = 15.0,
        probe_fn: Callable[[], bool] | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._host = host
        self._port = port
        self._timeout_s = min(max(float(timeout_s), 0.01), _MAX_TIMEOUT_S)
        self._ttl_s = max(float(ttl_s), 0.0)
        self._probe_fn = probe_fn
        self._clock_fn = clock_fn
        self._lock = threading.Lock()
        self._cached_value: bool | None = None
        self._cached_at: float | None = None

    def _tcp_probe(self) -> bool:
        with socket.create_connection((self._host, self._port), timeout=self._timeout_s):
            return True

    def _run_probe(self) -> bool:
        probe = self._probe_fn if self._probe_fn is not None else self._tcp_probe
        try:
            return bool(probe())
        except Exception:
            return False

    def online(self, force: bool = False) -> bool:
        """Return cached connectivity status, probing if expired or ``force=True``."""
        with self._lock:
            now = self._clock_fn()
            if (
                not force
                and self._cached_value is not None
                and self._cached_at is not None
                and (now - self._cached_at) < self._ttl_s
            ):
                return self._cached_value

            result = self._run_probe()
            self._cached_value = result
            self._cached_at = self._clock_fn()
            return result

    def is_online(self, force: bool = False) -> bool:
        """Alias for ``online(force=force)``."""
        return self.online(force=force)
