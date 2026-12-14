"""Outbound webhook channel adapters (Slack, Discord) with SSRF and secret redaction."""

from __future__ import annotations

from collections.abc import Callable
import json
import urllib.request
from typing import Any

from beyond.safety.redact import redact_text
from beyond.tools.web_reader import validate_public_url

__all__ = ["WebhookChannel"]


class WebhookChannel:
    """Send redacted notifications to a validated Slack or Discord webhook URL."""

    def __init__(
        self,
        webhook_url: str,
        *,
        kind: str = "slack",
        post_fn: Callable[[str, dict[str, Any]], bool] | None = None,
    ) -> None:
        self._url = validate_public_url(webhook_url)
        self._kind = kind.strip().lower()
        if self._kind not in ("slack", "discord"):
            raise ValueError(f"Unsupported webhook kind: {kind!r}")
        self._post_fn = post_fn or self._default_post

    @staticmethod
    def _default_post(url: str, payload: dict[str, Any]) -> bool:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return 200 <= int(getattr(resp, "status", 200)) < 300

    def send(self, text: str) -> bool:
        """Send a secret-redacted message to the configured webhook."""
        safe = redact_text(text or "").strip()
        if not safe:
            return False
        key = "content" if self._kind == "discord" else "text"
        return bool(self._post_fn(self._url, {key: safe[:2000]}))
