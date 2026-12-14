"""Runtime wiring helpers for optional cloud LLM, traces, local HUD server, and Telegram."""

from __future__ import annotations

import os
import threading
from typing import Any

from beyond.core.events import EventBus, ToolExecuted, TurnCompleted
from beyond.plugins.telegram_bridge import TelegramBridge
from beyond.server import BeyondLocalServer
from beyond.traces import TraceStore

__all__ = [
    "build_llm_adapter",
    "build_optional_server",
    "build_optional_telegram",
    "env_flag",
    "wire_optional_subsystems",
    "wire_turn_tracing",
]


def env_flag(name: str, *, default: bool = False) -> bool:
    """Parse an opt-in boolean flag from ``os.environ``."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    norm = raw.strip().lower()
    if norm in {"1", "true", "yes", "on"}:
        return True
    if norm in {"0", "false", "no", "off"}:
        return False
    return default


def build_llm_adapter(local_llm: Any, *, hybrid_cls: Any, config: Any) -> Any:
    """Wrap ``local_llm`` in ``hybrid_cls`` when cloud credentials are configured."""
    cloud_url = (
        os.environ.get("BEYOND_CLOUD_URL", "").strip()
        or str(getattr(config, "cloud_url", "") or "").strip()
    )
    cloud_model = (
        os.environ.get("BEYOND_CLOUD_MODEL", "").strip()
        or str(getattr(config, "cloud_model", "") or "").strip()
    )
    if not (cloud_url and cloud_model):
        return local_llm
    api_key = (
        os.environ.get("BEYOND_CLOUD_API_KEY", "").strip()
        or str(getattr(config, "cloud_api_key", "") or "").strip()
    )
    return hybrid_cls(
        local_llm=local_llm,
        cloud_url=cloud_url,
        cloud_model=cloud_model,
        api_key=api_key,
    )


def wire_turn_tracing(
    event_bus: EventBus,
    trace_store: TraceStore,
    *,
    model: str = "",
) -> None:
    """Subscribe to ``ToolExecuted`` and ``TurnCompleted`` to record turn traces."""
    lock = threading.Lock()
    pending_tools: list[str] = []

    def _on_tool(event: ToolExecuted) -> None:
        with lock:
            pending_tools.append(str(event.tool_name))

    def _on_turn(event: TurnCompleted) -> None:
        with lock:
            tools_used = tuple(pending_tools)
            pending_tools.clear()
        trace_store.record(
            user_text=event.user_text,
            reply=event.reply_text,
            model=model,
            tools_used=tools_used,
            latency_ms=float(event.total_ms),
            ok=True,
        )

    event_bus.subscribe(ToolExecuted, _on_tool)
    event_bus.subscribe(TurnCompleted, _on_turn)


def build_optional_server(
    *,
    brain: Any,
    memory: Any,
    trace_store: TraceStore,
    config: Any,
    logger: Any = None,
) -> BeyondLocalServer | None:
    """Start loopback :class:`BeyondLocalServer` if enabled via config or env."""
    enabled = env_flag(
        "BEYOND_SERVER_ENABLED",
        default=bool(getattr(config, "server_enabled", False)),
    )
    if not enabled:
        return None
    raw_port = os.environ.get("BEYOND_SERVER_PORT", "").strip()
    port = int(raw_port) if raw_port else int(getattr(config, "server_port", 8765))
    chat_lock = threading.Lock()
    history: list[dict[str, Any]] = []

    def _on_chat(text: str) -> str:
        with chat_lock:
            return str(brain.think(history, text) or "")

    server = BeyondLocalServer(
        on_chat=_on_chat,
        trace_store=trace_store,
        memory=memory,
        port=port,
    )
    server.start()
    if logger is not None:
        logger.info("BeyondLocalServer listening on http://127.0.0.1:%d", port)
    return server


def build_optional_telegram(
    *,
    brain: Any,
    config: Any,
    logger: Any = None,
) -> TelegramBridge | None:
    """Start :class:`TelegramBridge` when token and chat ID are configured."""
    chat_lock = threading.Lock()
    history: list[dict[str, Any]] = []

    def _on_message(text: str) -> str:
        with chat_lock:
            return str(brain.think(history, text) or "")

    bridge = TelegramBridge(
        _on_message,
        token=getattr(config, "telegram_token", None),
        allowed_chat_id=getattr(config, "telegram_chat_id", None),
    )
    enabled = env_flag(
        "BEYOND_TELEGRAM_ENABLED",
        default=bool(getattr(config, "telegram_enabled", bridge.configured)),
    )
    if not (enabled and bridge.configured):
        return None
    bridge.start()
    if logger is not None:
        logger.info("TelegramBridge started for configured chat ID")
    return bridge


def wire_optional_subsystems(
    *,
    event_bus: EventBus,
    brain: Any,
    memory: Any,
    config: Any,
    model: str = "",
    logger: Any = None,
) -> tuple[TraceStore, BeyondLocalServer | None, TelegramBridge | None]:
    """Attach trace recording and start optional local HTTP HUD and Telegram bridge."""
    trace_store = TraceStore()
    wire_turn_tracing(event_bus, trace_store, model=model)
    server = build_optional_server(
        brain=brain, memory=memory, trace_store=trace_store, config=config, logger=logger
    )
    telegram = build_optional_telegram(brain=brain, config=config, logger=logger)
    return trace_store, server, telegram
