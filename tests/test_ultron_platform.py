"""Tests for Beyond platform upgrades (channels, connectors, browser, cloud fallback, server, research)."""

from __future__ import annotations

import json
import socket
from pathlib import Path
import urllib.error
import urllib.request

import pytest

from beyond.adapters.llm_cloud import HybridLLMAdapter
from beyond.agent.research import DeepResearchAgent
from beyond.core.types import LLMChunk, Message
from beyond.plugins.channels import WebhookChannel
from beyond.plugins.telegram_bridge import TelegramBridge
from beyond.server import BeyondLocalServer
from beyond.tools.browser_control import make_browser_control_tools
from beyond.tools.connectors import make_connector_tools
from beyond.traces import TraceStore


def test_telegram_voice_note_roundtrip() -> None:
    uploaded: list[tuple[str, bytes]] = []

    def fake_req(method: str, payload: dict) -> dict:
        if method == "getUpdates":
            return {
                "ok": True,
                "result": [
                    {
                        "update_id": 1,
                        "message": {"chat": {"id": 42}, "voice": {"file_id": "v123"}},
                    }
                ],
            }
        if method == "getFile":
            return {"ok": True, "result": {"file_path": "voice/v123.ogg"}}
        return {"ok": True}

    bridge = TelegramBridge(
        on_message=lambda text: f"Heard: {text}",
        token="tok",
        allowed_chat_id=42,
        request_fn=fake_req,
        download_fn=lambda _p: b"ogg-bytes",
        stt_fn=lambda b: "hello world" if b == b"ogg-bytes" else "",
        tts_fn=lambda t: f"wav:{t}".encode("utf-8"),
        upload_voice_fn=lambda cid, data: (uploaded.append((cid, data)), True)[1],
    )
    assert bridge.poll_once() == 1
    assert uploaded == [("42", b"wav:Heard: hello world")]


def test_webhook_channel_ssrf_and_redaction(monkeypatch) -> None:
    with pytest.raises(ValueError):
        WebhookChannel("http://127.0.0.1:9000/hook")

    posted: list[tuple[str, dict]] = []
    monkeypatch.setenv("SLACK_TEST_KEY", "secret_val_998877")
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
    )
    ch = WebhookChannel(
        "https://hooks.slack.com/services/T0/B0/XX",
        kind="slack",
        post_fn=lambda u, p: (posted.append((u, p)), True)[1],
    )
    assert ch.send("Alert secret_val_998877") is True
    assert "secret_val_998877" not in posted[0][1]["text"]


def test_connectors_weather_rss_obsidian_ics(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "ideas.md").write_text("# Beyond Ideas\nAdd voice notes", encoding="utf-8")

    def fake_get(url: str) -> str:
        if "wttr.in" in url:
            return json.dumps(
                {
                    "current_condition": [
                        {"temp_C": "22", "FeelsLikeC": "21", "humidity": "50", "weatherDesc": [{"value": "Sunny"}]}
                    ]
                }
            )
        if url.endswith(".ics"):
            return "BEGIN:VEVENT\nDTSTART:20261215T090000Z\nSUMMARY:Standup\nEND:VEVENT"
        return "<rss><channel><item><title>AI News</title><link>https://example.com</link></item></channel></rss>"

    weather, rss, obsidian, ics, _imap = make_connector_tools([tmp_path], http_get_fn=fake_get)
    assert "Sunny, 22°C" in weather("Tokyo")
    assert "AI News" in rss("https://example.com/feed.xml")
    assert "ideas.md" in obsidian(str(vault), "voice")
    assert "Standup" in ics("https://example.com/cal.ics")


def test_browser_control_tools_tier_and_ssrf() -> None:
    class _StubSession:
        def navigate(self, url: str) -> str:
            from beyond.tools.web_reader import validate_public_url

            return f"Navigated to {validate_public_url(url)}"

        def click(self, selector: str) -> str:
            return f"Clicked {selector}"

        def type_text(self, selector: str, text: str) -> str:
            return f"Typed {text} into {selector}"

    nav, click, btype = make_browser_control_tools(_StubSession())  # type: ignore[arg-type]
    assert nav("http://127.0.0.1/").startswith("Access denied:")
    assert "Navigated to https://example.com" in nav("https://example.com")
    assert click("#btn").startswith("CONFIRM_REQUIRED:")
    assert click("#btn", confirm=True) == "Clicked #btn"
    assert btype("#in", "hi").startswith("CONFIRM_REQUIRED:")
    assert btype("#in", "hi", confirm=True) == "Typed hi into #in"


def test_hybrid_llm_redacts_and_falls_back_to_local(monkeypatch) -> None:
    class _LocalStub:
        def stream(self, messages, tools=None, *, think=False):
            yield LLMChunk(content="local-fallback", done=True)

    monkeypatch.setenv("HYBRID_TEST_SECRET", "super_secret_cloud_99")
    seen_payloads: list[dict] = []

    def ok_post(_url, payload, _headers):
        seen_payloads.append(payload)
        return {"choices": [{"message": {"content": "cloud-ok"}}]}

    hybrid = HybridLLMAdapter(
        _LocalStub(),
        cloud_url="https://api.example.com/v1",
        cloud_model="free-model",
        api_key="k",
        post_fn=ok_post,
    )
    chunks = list(hybrid.stream([Message(role="user", content="key is super_secret_cloud_99")]))
    assert chunks[0].content == "cloud-ok"
    assert "super_secret_cloud_99" not in seen_payloads[0]["messages"][0]["content"]

    def fail_post(_url, _payload, _headers):
        raise urllib.error.URLError("offline")

    hybrid_offline = HybridLLMAdapter(
        _LocalStub(),
        cloud_url="https://api.example.com/v1",
        cloud_model="free-model",
        post_fn=fail_post,
    )
    fallback_chunks = list(hybrid_offline.stream([Message(role="user", content="hi")]))
    assert fallback_chunks[0].content == "local-fallback"


def test_local_server_auth_traces_and_chat() -> None:
    with pytest.raises(ValueError):
        BeyondLocalServer(host="0.0.0.0")

    traces = TraceStore()
    server = BeyondLocalServer(
        on_chat=lambda text: f"echo:{text}",
        trace_store=traces,
        port=0,
        api_token="secret-tok",
    )
    port = server.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            assert json.loads(r.read().decode("utf-8")) == {"status": "ok"}

        req_unauth = urllib.request.Request(f"http://127.0.0.1:{port}/api/traces")
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(req_unauth, timeout=5)
        assert exc.value.code == 401

        req_chat = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/chat",
            data=json.dumps({"text": "ping"}).encode("utf-8"),
            headers={"Authorization": "Bearer secret-tok", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_chat, timeout=5) as r:
            assert json.loads(r.read().decode("utf-8")) == {"reply": "echo:ping"}
        assert len(traces.recent()) == 1
    finally:
        server.stop()


def test_deep_research_agent_bounded_steps() -> None:
    agent = DeepResearchAgent(
        search_fn=lambda q: f"Result for {q}",
        synthesize_fn=lambda topic, findings: f"{topic}: {len(findings)} sources",
        max_steps=2,
    )
    report = agent.run("local voice AI")
    assert len(report.sub_queries) == 2
    assert len(report.findings) == 2
    assert report.summary == "local voice AI: 2 sources"


def test_app_wiring_extras_llm_traces_and_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from beyond.adapters.llm_cloud import HybridLLMAdapter
    from beyond.app_helpers import cleanup_resources
    from beyond.app_wiring_extras import (
        build_llm_adapter,
        build_optional_server,
        build_optional_telegram,
        wire_turn_tracing,
    )
    from beyond.core.events import EventBus, ToolExecuted, TurnCompleted
    from beyond.traces import TraceStore

    local_llm = object()
    cfg = SimpleNamespace()
    monkeypatch.delenv("BEYOND_CLOUD_URL", raising=False)
    monkeypatch.delenv("BEYOND_CLOUD_MODEL", raising=False)
    assert build_llm_adapter(local_llm, hybrid_cls=HybridLLMAdapter, config=cfg) is local_llm

    monkeypatch.setenv("BEYOND_CLOUD_URL", "https://api.example.com/v1")
    monkeypatch.setenv("BEYOND_CLOUD_MODEL", "gpt-test")
    hybrid = build_llm_adapter(local_llm, hybrid_cls=HybridLLMAdapter, config=cfg)
    assert isinstance(hybrid, HybridLLMAdapter)

    bus = EventBus()
    traces = TraceStore()
    wire_turn_tracing(bus, traces, model="test-model")
    bus.publish(ToolExecuted(tool_name="fetch_weather", tier="tier1", decision="allow", ok=True))
    bus.publish(TurnCompleted(user_text="weather?", reply_text="Sunny", tools_n=1, total_ms=42))
    recent = traces.recent()
    assert len(recent) == 1
    assert recent[0].tools_used == ("fetch_weather",)
    assert recent[0].model == "test-model"

    monkeypatch.delenv("BEYOND_SERVER_ENABLED", raising=False)
    monkeypatch.delenv("BEYOND_TELEGRAM_ENABLED", raising=False)
    monkeypatch.delenv("BEYOND_TELEGRAM_TOKEN", raising=False)
    monkeypatch.delenv("BEYOND_TELEGRAM_CHAT_ID", raising=False)
    brain = SimpleNamespace(think=lambda history, text: f"ok:{text}")
    assert build_optional_server(brain=brain, memory=None, trace_store=traces, config=cfg) is None
    assert build_optional_telegram(brain=brain, config=cfg) is None

    stopped: list[str] = []
    cleanup_resources(
        mcp_clients=[],
        local_server=SimpleNamespace(stop=lambda: stopped.append("server")),
        telegram_bridge=SimpleNamespace(stop=lambda: stopped.append("telegram")),
    )
    assert stopped == ["telegram", "server"]


def test_config_extras_toml_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from beyond.config import load_config

    toml_file = tmp_path / "custom.toml"
    toml_file.write_text(
        'cloud_url = "https://cloud.example/v1"\n'
        'cloud_model = "nemotron-test"\n'
        'browser_enabled = false\n'
        'connectors_enabled = true\n'
        'server_enabled = true\n'
        'server_port = 9123\n'
        'voice_fx = 0.25\n',
        encoding="utf-8",
    )
    cfg = load_config(config_path=toml_file, base_dir=tmp_path, env={})
    assert cfg.cloud_url == "https://cloud.example/v1"
    assert cfg.cloud_model == "nemotron-test"
    assert cfg.browser_enabled is False
    assert cfg.connectors_enabled is True
    assert cfg.server_enabled is True
    assert cfg.server_port == 9123
    assert cfg.voice_fx == 0.25

    cfg_env = load_config(
        config_path=toml_file,
        base_dir=tmp_path,
        env={"BEYOND_BROWSER_ENABLED": "1", "BEYOND_VOICE_FX": "0.5"},
    )
    assert cfg_env.browser_enabled is True
    assert cfg_env.voice_fx == 0.5


def test_learning_a2a_and_research_tools() -> None:
    from beyond.agent.a2a import A2ARegistry
    from beyond.learning import FeedbackStore
    from beyond.tools.research_tools import make_research_tools

    store = FeedbackStore()
    a2a = A2ARegistry(http_post_fn=lambda url, payload: {"result": f"remote:{payload['task']}"})
    a2a.register_remote("coder", description="Remote coder", endpoint="https://example.com/a2a")
    with pytest.raises(ValueError):
        a2a.register_remote("bad", description="Local", endpoint="http://127.0.0.1:9999/a2a")

    tools = {fn.__name__: fn for fn in make_research_tools(
        search_fn=lambda q: f"hits:{q}",
        feedback_store=store,
        a2a_registry=a2a,
    )}
    assert "deep_research" in tools
    assert "record_feedback" in tools
    assert "delegate_agent" in tools

    res = tools["deep_research"]("beyond AI")
    assert "beyond AI" in res
    fb = tools["record_feedback"](5, "Prefer concise replies", 1)
    assert "Recorded feedback #1" in fb
    assert store.learned_hints() == ["Prefer concise replies"]
    assert tools["delegate_agent"]("coder", "fix bug") == "remote:fix bug"


def test_browser_axtree_http_fallback_and_server_feedback(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx
    from beyond.learning import FeedbackStore
    from beyond.server import BeyondLocalServer
    from beyond.tools.browser_axtree import make_browser_axtree_tool

    def _raise_import(_url: str) -> None:
        raise ImportError("playwright missing")

    class _FakeResp:
        text = "<html><head><title>Demo</title></head><body><h1>Welcome</h1><a href='/docs'>Docs</a></body></html>"

        def raise_for_status(self) -> None:
            return None

    monkeypatch.setattr(httpx, "get", lambda *a, **kw: _FakeResp())
    axtree_tool = make_browser_axtree_tool(snapshot_fn=_raise_import)
    out = axtree_tool("https://example.com")
    assert "[UNTRUSTED_WEB_RESULTS]" in out
    assert '[WebArea] "Demo"' in out
    assert '[heading] "Welcome"' in out
    assert '[link] "Docs"' in out

    fb = FeedbackStore()
    server = BeyondLocalServer(feedback_store=fb, port=0, api_token="")
    port = server.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/feedback",
            data=json.dumps({"rating": 5, "note": "Great speed"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            assert json.loads(r.read().decode("utf-8"))["feedback"]["rating"] == 5
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/feedback", timeout=5) as r:
            summary = json.loads(r.read().decode("utf-8"))
            assert summary["count"] == 1
            assert summary["hints"] == ["Great speed"]
    finally:
        server.stop()
