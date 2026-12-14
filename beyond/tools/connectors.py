"""Built-in personal data connectors (weather, RSS, Obsidian, ICS calendar, IMAP email)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import email
from email.header import decode_header, make_header
import imaplib
import json
import os
from pathlib import Path
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

from beyond.safety.redact import redact_text
from beyond.safety.sandbox import SandboxViolation, validate_path
from beyond.tools.meta import tool
from beyond.tools.web_reader import validate_public_url

__all__ = ["make_connector_tools", "parse_ics_events"]

_UNTRUSTED = "[UNTRUSTED_EXTERNAL_DATA]"


def _http_get_text(url: str, timeout: float = 10.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Beyond/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def parse_ics_events(ics_text: str, *, limit: int = 10) -> list[dict[str, str]]:
    """Extract upcoming VEVENT summary/start/location fields from an ICS string."""
    events: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for raw_line in (ics_text or "").splitlines():
        line = raw_line.strip()
        if line == "BEGIN:VEVENT":
            current = {}
        elif line == "END:VEVENT":
            if current is not None and current.get("summary"):
                events.append(current)
                if len(events) >= limit:
                    break
            current = None
        elif current is not None and ":" in line:
            key, val = line.split(":", 1)
            base_key = key.split(";", 1)[0].upper()
            if base_key == "SUMMARY":
                current["summary"] = val.strip()
            elif base_key == "DTSTART":
                current["start"] = val.strip()
            elif base_key == "LOCATION":
                current["location"] = val.strip()
    return events


def make_connector_tools(
    allowed_dirs: Sequence[Path],
    *,
    http_get_fn: Callable[[str], str] | None = None,
) -> tuple[Callable[..., str], ...]:
    """Create built-in personal data connector tools."""
    get_text = http_get_fn or _http_get_text
    resolved_dirs = tuple(Path(d).resolve() for d in allowed_dirs)

    @tool(tier=1, group="web", timeout=10.0)
    def fetch_weather(location: str) -> str:
        """Fetch current weather conditions for a city or location name."""
        clean = (location or "").strip()
        if not clean:
            return "Please specify a location."
        url = f"https://wttr.in/{urllib.parse.quote(clean)}?format=j1"
        try:
            data = json.loads(get_text(url))
            curr = (data.get("current_condition") or [{}])[0]
            temp_c = curr.get("temp_C", "?")
            feels_c = curr.get("FeelsLikeC", "?")
            desc = ((curr.get("weatherDesc") or [{}])[0]).get("value", "Unknown")
            humidity = curr.get("humidity", "?")
            return f"{clean}: {desc}, {temp_c}°C (feels like {feels_c}°C), humidity {humidity}%."
        except Exception as exc:
            return f"Weather lookup failed: {exc}"

    @tool(tier=1, group="web", timeout=10.0)
    def fetch_rss(url: str, limit: int = 5) -> str:
        """Fetch and summarize items from a public RSS or Atom feed URL."""
        try:
            safe_url = validate_public_url(url)
            xml_text = get_text(safe_url)
            root = ET.fromstring(xml_text)
        except ValueError as exc:
            return f"Access denied: {exc}"
        except Exception as exc:
            return f"RSS fetch failed: {exc}"

        cap = max(1, min(15, int(limit)))
        items: list[str] = []
        for elem in root.findall(".//item")[:cap]:
            title = (elem.findtext("title") or "").strip()
            link = (elem.findtext("link") or "").strip()
            if title:
                items.append(f"- {title}" + (f" ({link})" if link else ""))
        if not items:
            for entry in root.findall(".//{http://www.w3.org/2005/Atom}entry")[:cap]:
                title = (entry.findtext("{http://www.w3.org/2005/Atom}title") or "").strip()
                if title:
                    items.append(f"- {title}")
        return f"{_UNTRUSTED}\n" + ("\n".join(items) if items else "No feed items found.")

    @tool(tier=1, group="knowledge", timeout=10.0)
    def search_obsidian(vault_dir: str, query: str) -> str:
        """Search markdown notes inside a sandboxed Obsidian vault directory."""
        try:
            vault = validate_path(Path(vault_dir), resolved_dirs, must_exist=True)
        except (SandboxViolation, FileNotFoundError, OSError) as exc:
            return f"Access denied: {exc}"
        needle = (query or "").strip().lower()
        if not needle:
            return "Please provide a search query."
        hits: list[str] = []
        for md in sorted(vault.rglob("*.md"))[:200]:
            try:
                content = md.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if needle in md.name.lower() or needle in content.lower():
                snippet = content.strip().splitlines()[0][:120] if content.strip() else ""
                hits.append(f"{md.relative_to(vault)}: {snippet}")
                if len(hits) >= 8:
                    break
        return "\n".join(hits) if hits else "No matching Obsidian notes found."

    @tool(tier=1, group="web", timeout=10.0)
    def fetch_calendar_ics(ics_url: str, limit: int = 10) -> str:
        """Fetch and list events from a public ICS calendar feed URL."""
        try:
            safe_url = validate_public_url(ics_url)
            events = parse_ics_events(get_text(safe_url), limit=max(1, min(20, int(limit))))
        except ValueError as exc:
            return f"Access denied: {exc}"
        except Exception as exc:
            return f"Calendar fetch failed: {exc}"
        if not events:
            return f"{_UNTRUSTED}\nNo calendar events found."
        lines = [
            f"- {e.get('start', '?')}: {e['summary']}"
            + (f" @ {e['location']}" if e.get("location") else "")
            for e in events
        ]
        return f"{_UNTRUSTED}\n" + "\n".join(lines)

    @tool(tier=1, group="comms", timeout=15.0)
    def check_email_imap(limit: int = 5) -> str:
        """List recent unread email headers via IMAP (uses BEYOND_IMAP_* env vars)."""
        host = os.environ.get("BEYOND_IMAP_HOST", "imap.gmail.com").strip()
        user = os.environ.get("BEYOND_IMAP_USER", "").strip()
        pwd = os.environ.get("BEYOND_IMAP_PASSWORD", "").strip()
        if not (user and pwd):
            return "IMAP not configured. Set BEYOND_IMAP_USER and BEYOND_IMAP_PASSWORD."
        cap = max(1, min(15, int(limit)))
        try:
            with imaplib.IMAP4_SSL(host) as mail:
                mail.login(user, pwd)
                mail.select("INBOX", readonly=True)
                _, data = mail.search(None, "UNSEEN")
                ids = (data[0] or b"").split()[-cap:]
                out: list[str] = []
                for msg_id in reversed(ids):
                    _, msg_data = mail.fetch(msg_id, "(BODY.PEEK[HEADER.FIELDS (FROM SUBJECT DATE)])")
                    raw_hdr = msg_data[0][1] if msg_data and isinstance(msg_data[0], tuple) else b""
                    parsed = email.message_from_bytes(raw_hdr)
                    subj = str(make_header(decode_header(parsed.get("Subject", "(no subject)"))))
                    sender = str(make_header(decode_header(parsed.get("From", "?"))))
                    out.append(redact_text(f"- From {sender}: {subj}"))
                return f"{_UNTRUSTED}\n" + ("\n".join(out) if out else "No unread emails.")
        except Exception as exc:
            return f"IMAP error: {redact_text(str(exc))}"

    return fetch_weather, fetch_rss, search_obsidian, fetch_calendar_ics, check_email_imap
