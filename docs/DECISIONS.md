# Architecture Decision Records (ADRs)

This file records significant architectural, dependency, and interface decisions for **Beyond**.

Per `AGENTS.md`:
- Add an entry before changing any frozen public interface in `ports.py` within a phase.
- Add an entry whenever a new dependency is added to `pyproject.toml`.

---

## ADR Template

```markdown
## ADR-NNN: Short Title

- **Status:** Proposed | Accepted | Superseded by ADR-XXX | Deprecated
- **Date:** YYYY-MM-DD
- **Context:** What problem, constraint, or requirement prompted this decision?
- **Decision:** What was decided and why?
- **Consequences:** Trade-offs, follow-up work, and constraints introduced.
```

---

## ADR-001: Replace `beyond.py` shim with `beyond/__main__.py` and `beyond.cli:main` (P0-T4)

- **Status:** Accepted
- **Date:** 2026-12-14
- **Context:** The root-level `beyond.py` shim conflicted with `beyond/` as a proper Python package, complicating `python -m beyond` execution, editable installs, and console script entry points.
- **Decision:** Remove the `beyond.py` shim and route execution through `beyond/__main__.py` and the `beyond = "beyond.cli:main"` console script entry point in `pyproject.toml`.
- **Consequences:**
  - `python -m beyond` and the `beyond` CLI command share one unambiguous entry point (`beyond.cli:main`).
  - Packaging and subcommand dispatch (`doctor`, `check`, `run`, etc.) live cleanly inside the `beyond` package.

---

## ADR-002: Pin `num_ctx = 8192` and Ollama `q8_0` KV cache / flash attention for 6 GB RTX 4050

- **Status:** Accepted
- **Date:** 2026-12-14
- **Context:** Target hardware is a Windows laptop with an NVIDIA RTX 4050 (6 GB VRAM). Running `qwen35-abl-32k` at full 32K context with default FP16 KV cache risks spilling layers to system RAM, severely degrading token latency.
- **Decision:** Pin `num_ctx = 8192` in runtime LLM calls and configure Ollama with `q8_0` KV cache quantization and flash attention enabled so the model and KV cache fit 100% in 6 GB VRAM.
- **Consequences:**
  - Keeps LLM inference 100% on GPU with predictable latency and headroom for system VRAM consumers.
  - Limits per-turn context window to 8192 tokens, requiring compact prompts (<= 1,500 tokens) and focused tool routing.

---

## ADR-003: Local ONNX stack (`kokoro-onnx` + `silero_vad.onnx`) with CPU execution and fallbacks

- **Status:** Accepted
- **Date:** 2026-12-14
- **Context:** Per Design Principle 5 ("The GPU is sacred"), speech and VAD components must not compete with the LLM for the 6 GB VRAM budget, and per Design Principle 6 ("Offline-first, online-better"), voice I/O must continue working when offline or when a primary backend is unavailable.
- **Decision:** Use a local ONNX runtime stack (`kokoro-onnx` for local TTS and `silero_vad.onnx` for voice activity detection) pinned to CPU execution, paired with `edge-tts` (online primary TTS), Windows SAPI (local TTS fallback), and RMS energy thresholding (VAD fallback).
- **Consequences:**
  - Zero VRAM contention with the LLM.
  - Graceful degradation across online/offline states and missing optional model assets.

---

## ADR-004: Add `send2trash` for reversible file deletions (P2-T5)

- **Status:** Accepted
- **Date:** 2026-12-14
- **Context:** Phase 2 (`P2-T5`) requires reversible file deletion via the OS Recycle Bin rather than irreversible `unlink()` calls.
- **Decision:** Add `send2trash` to `pyproject.toml` dependencies and route `beyond/safety/undo.py` `trash_file()` through `send2trash`.
- **Consequences:**
  - Deleted files remain recoverable from the Windows Recycle Bin.
  - Adds one lightweight pure-Python/Win32 dependency with zero VRAM or runtime daemon impact.

---

## ADR-005: Optional `playwright` dependency for `browser_axtree` tool

- **Status:** Accepted
- **Date:** 2026-12-14
- **Context:** Reading dynamic web applications requires live DOM accessibility-tree inspection (`browser_axtree`), which static HTTP fetching (`fetch_webpage`) cannot provide.
- **Decision:** Add `playwright` as an optional `[project.optional-dependencies].browser` dependency in `pyproject.toml`, lazily imported in `beyond/tools/browser_axtree.py`, with SSRF validation via `validate_public_url()` and bounded output length.
- **Consequences:**
  - Core Beyond installs remain lightweight and functional without headless browser binaries.
  - Users who install `beyond[browser]` and Playwright browsers gain structured AXTree web inspection.
