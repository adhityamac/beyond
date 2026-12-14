"""Unit tests for ``beyond.adapters.net.OnlineNetAdapter``."""

from __future__ import annotations

import socket

from beyond.adapters.net import OnlineNetAdapter
from beyond.ports import Net


def test_conforms_to_net_protocol() -> None:
    adapter = OnlineNetAdapter(probe_fn=lambda: True)
    assert isinstance(adapter, Net)


def test_ttl_cache_avoids_reprobing_until_expired() -> None:
    now = 100.0
    calls = 0
    responses = [True, False]

    def probe() -> bool:
        nonlocal calls
        calls += 1
        return responses[calls - 1]

    adapter = OnlineNetAdapter(
        ttl_s=15.0,
        probe_fn=probe,
        clock_fn=lambda: now,
    )

    assert adapter.online() is True
    assert calls == 1

    now = 110.0
    assert adapter.online() is True
    assert calls == 1

    now = 115.0
    assert adapter.online() is False
    assert calls == 2


def test_force_bypasses_cache_and_updates_cached_value() -> None:
    now = 0.0
    calls = 0
    responses = [True, False]

    def probe() -> bool:
        nonlocal calls
        calls += 1
        return responses[calls - 1]

    adapter = OnlineNetAdapter(
        ttl_s=15.0,
        probe_fn=probe,
        clock_fn=lambda: now,
    )

    assert adapter.online() is True
    assert calls == 1

    now = 1.0
    assert adapter.is_online(force=True) is False
    assert calls == 2

    now = 2.0
    assert adapter.online() is False
    assert calls == 2


def test_probe_exception_falls_back_to_offline() -> None:
    def failing_probe() -> bool:
        raise OSError("network unreachable")

    adapter = OnlineNetAdapter(probe_fn=failing_probe)
    assert adapter.online() is False


def test_default_tcp_probe_uses_bounded_timeout(monkeypatch) -> None:
    seen: list[tuple[tuple[str, int], float]] = []

    class DummySocket:
        def __enter__(self) -> DummySocket:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def fake_create_connection(
        address: tuple[str, int], timeout: float = 0.0
    ) -> DummySocket:
        seen.append((address, timeout))
        return DummySocket()

    monkeypatch.setattr(socket, "create_connection", fake_create_connection)

    adapter = OnlineNetAdapter(host="1.1.1.1", port=53, timeout_s=5.0)
    assert adapter.online() is True
    assert seen == [(("1.1.1.1", 53), 1.5)]


def test_default_tcp_probe_returns_false_on_socket_error(monkeypatch) -> None:
    def failing_create_connection(
        address: tuple[str, int], timeout: float = 0.0
    ) -> object:
        raise TimeoutError("timed out")

    monkeypatch.setattr(socket, "create_connection", failing_create_connection)

    adapter = OnlineNetAdapter()
    assert adapter.online() is False
