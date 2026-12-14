# Beyond v0.3.0 Upgrade Plan

Grounded in [GLOSSARY.md](../GLOSSARY.md), [ADR 0001](adr/0001-dual-extension-model-plugins-and-mcp.md), and [ADR 0002](adr/0002-local-tiered-model-routing.md). Each task (`P<n>-T<m>`) is scoped to one atomic commit, keeps files under 300 lines, preserves `core/` purity, and leaves `tests/safety/` untouched.

---

## Phase 10 — Baseline Repair & Foundation

- **P10-T1: Resolve `beyond/brain.py` merge conflicts & wire `Fast-path`**
  - Clean up unresolved Git conflict markers in `beyond/brain.py`.
  - Wire `try_fastpath` into `AgentSession.think` (`beyond/agent/session.py`) so deterministic safe commands bypass the LLM.
  - Gate: `python -m beyond check` / `pytest -q` passes 100%.

- **P10-T2: Add `VRAM Profile` & `Model Tier` config schema**
  - Extend `BeyondConfig` (`beyond/config.py`) and `config.example.toml` with `vram_profile` (`"standard"` | `"high-vram"`), `heavy_model`, and `barge_in` / `aec_enabled` settings.
  - Gate: `tests/test_config.py` passes with defaults preserving 6–8 GB `standard` behavior.

---

## Phase 11 — Full-Duplex Voice & Local Tiered Routing (Track B)

- **P11-T1: Implement `AEC`-gated voice `Barge-in`**
  - Add optional Windows/WebRTC **AEC** hook in `beyond/voice_in.py` and keep mic VAD active during `speaking` with an elevated confidence threshold and post-TTS-start guard window.
  - Trigger `Speaker.interrupt()` on verified speech, falling back cleanly to hotkey/HUD interrupt when **AEC** is unavailable.
  - Gate: Unit tests with fake audio/VAD streams verify barge-in triggers without self-interrupting on simulated TTS echo.

- **P11-T2: Add chunked live partial STT previews**
  - Emit periodic partial transcription events from `SpeechInput` (`EventBus`) during active speech while retaining VAD-segmented `faster-whisper` for the final **Turn** transcript.
  - Render live partials in `TranscriptDrawer` (`beyond/ui/drawer.py`).
  - Gate: `tests/test_voice_in.py` and `tests/test_ui_hud.py` pass.

- **P11-T3: Implement local-only `Model Tier` routing**
  - Extend `beyond/agent/router.py` (or add `beyond/agent/tier.py`) to select `fast` vs. `heavy` **Model Tier** based on routed tool groups (`coding`, `knowledge` synthesis), explicit user triggers, and active **VRAM Profile**.
  - Support dual `OllamaLLMAdapter` slots in `beyond/app.py` without retry-on-failure or cloud fallback.
  - Gate: `tests/test_agent_router.py` verifies deterministic tier selection under both `standard` and `high-vram` profiles.

---

## Phase 12 — Background Jobs, Plugins & HTTP/SSE MCP (Track A)

- **P12-T1: Implement bounded `JobManager` (`<= 2` concurrent `Background Job`s)**
  - Add `beyond/jobs.py` (session-scoped in-memory queue, `cancel_token`, **Tier-2 Confirmation** pre-launch check for side effects, `safety/audit.py` logging).
  - Announce completion via `Speaker` only when assistant state is idle.
  - Gate: Unit tests for concurrency cap, cooperative cancellation, audit entries, and idle-only announcement.

- **P12-T2: Runtime `Plugin` loader & `core/policy.py` permission gating**
  - Add `beyond/plugins/loader.py` to load enabled `Plugin`s (`manifest.toml`, disabled by default on discovery).
  - Enforce `manifest.permissions` inside `core/policy.py` on every plugin tool invocation.
  - Gate: Policy and loader tests verify undeclared permissions are denied and disabled plugins never load.

- **P12-T3: Add `HTTP/SSE` transport to `MCP Server` bridge**
  - Extend `beyond/plugins/mcp_bridge.py` with Streamable `HTTP/SSE` client support alongside `stdio`.
  - Enforce localhost-by-default; require `https://` + explicit domain allowlist + `validate_public_url` SSRF checks for remote servers, tagging all outputs `TaintSource.MCP`.
  - Gate: `tests/test_mcp_bridge.py` + SSRF/taint tests pass.

---

## Phase 13 — PySide6 HUD & `Transcript Drawer` Upgrade (Track C)

- **P13-T1: Wire `Mute/Unmute` & add Jobs & Undo tab**
  - Wire `mute_toggled` in `beyond/app_helpers.py` to `SpeechInput`.
  - Add a **Jobs & Undo** tab inside `TranscriptDrawer` (`beyond/ui/drawer.py`) showing active/recent **Background Job**s (with Cancel), recent `safety/audit.py` entries, and 1-click `safety/undo.py` rollback.
  - Gate: `tests/test_ui_hud.py` passes headlessly.

- **P13-T2: Add Settings & Extensions tab**
  - Add a **Settings & Extensions** tab to `TranscriptDrawer` to switch **VRAM Profile**, speech/STT/TTS options, and toggle discovered **Plugin**s / **MCP Server**s (persisting safely to `config.toml`).
  - Gate: Headless UI + config round-trip tests pass.

---

## Phase 14 — Hardening, Benchmarks & Release Gate (Track D)

- **P14-T1: Expand `beyond doctor` VRAM gate & `beyond setup` bootstrapper**
  - Enforce `size_vram == size` (100% GPU) and VRAM headroom verification in `beyond/doctor.py`.
  - Add `beyond setup` subcommand in `beyond/cli.py` to validate/bootstrap local Whisper/Silero/Kokoro assets and Ollama models.
  - Gate: `tests/test_cli.py` and `tests/test_ops.py` pass.

- **P14-T2: Reproducible `bench/` suite & full `beyond check` release gate**
  - Add `bench/` scripts for STT latency, LLM TTFT, TTS first-audio latency, and tool-routing accuracy.
  - Update `beyond check` to run `pytest -q` (including `tests/safety/`), `ruff` lint/format, `doctor` checks, and benchmark smoke checks.
  - Gate: `python -m beyond check` exits `0`; tag `v0.3.0`.
