"""Optional single-user Telegram bridge for remote Beyond access."""

from __future__ import annotations

from collections.abc import Callable
import json
import logging
import os
import threading
import urllib.error
import urllib.request
from typing import Any

from beyond.safety.redact import redact_text

__all__ = ["TelegramBridge"]

logger = logging.getLogger(__name__)

_API_BASE = "https://api.telegram.org"


class TelegramBridge:
    """Long-polling Telegram bot locked to a single ``allowed_chat_id``."""

    def __init__(
        self,
        on_message: Callable[[str], str],
        *,
        token: str | None = None,
        allowed_chat_id: int | str | None = None,
        poll_timeout_s: int = 20,
        request_fn: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
        stt_fn: Callable[[bytes], str] | None = None,
        tts_fn: Callable[[str], bytes] | None = None,
        download_fn: Callable[[str], bytes] | None = None,
        upload_voice_fn: Callable[[str, bytes], bool] | None = None,
    ) -> None:
        self._token = (token if token is not None else os.environ.get("BEYOND_TELEGRAM_TOKEN", "")).strip()
        raw_chat = (
            allowed_chat_id
            if allowed_chat_id is not None
            else os.environ.get("BEYOND_TELEGRAM_CHAT_ID", "")
        )
        self._allowed_chat_id = str(raw_chat).strip()
        self._on_message = on_message
        self._poll_timeout_s = max(1, int(poll_timeout_s))
        self._request_fn = request_fn or self._default_post
        self._stt_fn = stt_fn
        self._tts_fn = tts_fn
        self._download_fn = download_fn or self._default_download
        self._upload_voice_fn = upload_voice_fn
        self._offset = 0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def configured(self) -> bool:
        """Return True when both bot token and allowed chat ID are set."""
        return bool(self._token and self._allowed_chat_id)

    def _default_post(self, method: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{_API_BASE}/bot{self._token}/{method}"
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self._poll_timeout_s + 5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def send_text(self, text: str) -> bool:
        """Send a secret-redacted text message to the allowed chat."""
        if not self.configured:
            return False
        safe_text = redact_text(text or "")
        if not safe_text:
            return False
        res = self._request_fn(
            "sendMessage",
            {"chat_id": self._allowed_chat_id, "text": safe_text[:4000]},
        )
        return bool(res.get("ok"))

    def poll_once(self) -> int:
        """Fetch pending updates once and process messages from ``allowed_chat_id``."""
        if not self.configured:
            return 0
        res = self._request_fn(
            "getUpdates",
            {
                "offset": self._offset,
                "timeout": self._poll_timeout_s,
                "allowed_updates": ["message"],
            },
        )
        if not res.get("ok"):
            return 0

        handled = 0
        for update in res.get("result") or ():
            update_id = int(update.get("update_id", 0))
            if update_id >= self._offset:
                self._offset = update_id + 1

            msg = update.get("message") or {}
            chat = msg.get("chat") or {}
            chat_id = str(chat.get("id", "")).strip()
            if chat_id != self._allowed_chat_id:
                logger.warning("Ignored Telegram message from unauthorized chat_id=%s", chat_id)
                continue

            text = str(msg.get("text", "") or "").strip()
            voice_obj = msg.get("voice")
            is_voice = False
            if not text and isinstance(voice_obj, dict) and self._stt_fn is not None:
                file_id = str(voice_obj.get("file_id", "") or "").strip()
                if file_id:
                    text = self._transcribe_voice(file_id)
                    is_voice = bool(text)
            if not text:
                continue

            try:
                reply = self._on_message(text)
            except Exception as exc:
                logger.exception("Telegram handler error")
                reply = f"Error: {exc}"
            if reply:
                if is_voice and self._tts_fn is not None:
                    self.send_voice(reply)
                else:
                    self.send_text(reply)
            handled += 1
        return handled

    def _default_download(self, file_path: str) -> bytes:
        url = f"{_API_BASE}/file/bot{self._token}/{file_path.lstrip('/')}"
        with urllib.request.urlopen(url, timeout=self._poll_timeout_s + 5) as resp:
            return resp.read()

    def _transcribe_voice(self, file_id: str) -> str:
        if self._stt_fn is None:
            return ""
        info = self._request_fn("getFile", {"file_id": file_id})
        if not info.get("ok"):
            return ""
        file_path = str((info.get("result") or {}).get("file_path", "") or "")
        if not file_path:
            return ""
        audio_bytes = self._download_fn(file_path)
        return str(self._stt_fn(audio_bytes) or "").strip()

    def send_voice(self, text: str) -> bool:
        """Synthesize ``text`` (redacted) via ``tts_fn`` and send as a Telegram voice note."""
        if not self.configured or self._tts_fn is None:
            return False
        safe_text = redact_text(text or "")
        if not safe_text:
            return False
        audio_bytes = self._tts_fn(safe_text)
        if not audio_bytes:
            return self.send_text(safe_text)
        if self._upload_voice_fn is not None:
            return bool(self._upload_voice_fn(self._allowed_chat_id, audio_bytes))
        return self.send_text(safe_text)

    def start(self) -> bool:
        """Start background polling thread if configured."""
        if not self.configured:
            return False
        if self._thread is not None and self._thread.is_alive():
            return True
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="beyond-telegram-bridge",
            daemon=True,
        )
        self._thread.start()
        return True

    def stop(self) -> None:
        """Signal the background polling thread to stop."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.poll_once()
            except (urllib.error.URLError, OSError, ValueError) as exc:
                logger.warning("Telegram poll error: %s", exc)
                self._stop_event.wait(2.0)
            except Exception:
                logger.exception("Unexpected Telegram bridge error")
                self._stop_event.wait(2.0)
