# Beyond Architecture & Roadmap Audit Report

**Branch:** `phase/0-baseline`  
**Audited against:** [docs/ROADMAP.md](file:///d:/beyond/docs/ROADMAP.md), [AGENTS.md](file:///d:/beyond/AGENTS.md), [docs/ARCHITECTURE.md](file:///d:/beyond/docs/ARCHITECTURE.md)

---

## 1. Directory Layout vs. Target Architecture

| Target Path / Module | Current State | Gap |
|---|---|---|
| `beyond/__main__.py` | Missing | Replaced by root shim [beyond.py](file:///d:/beyond/beyond.py) (6 lines); blocks `python -m beyond`. |
| `beyond/core/` (`types.py`, `events.py`, `state.py`, `policy.py`, `text.py`) | Missing | Only [beyond/text.py](file:///d:/beyond/beyond/text.py) (77 lines) exists at package root; no pure `core/` layer. |
| `beyond/ports.py` (`LLM`, `STT`, `TTS`, `Embedder`, `Net`) | Missing | No protocol interfaces; [beyond/brain.py](file:///d:/beyond/beyond/brain.py) and [beyond/app.py](file:///d:/beyond/beyond/app.py) import concrete libraries directly. |
| `beyond/adapters/` (`llm_ollama.py`, `stt_whisper.py`, `tts_edge.py`, `tts_kokoro.py`, `audio_io.py`, `embed_ollama.py`, `net.py`) | Missing | Concrete I/O lives flat in `beyond/` (`brain.py`, `voice_in.py`, `voice_out.py`, `vad.py`, `ui_pill.py`, `tray.py`, `tools/web_reader.py`). |
| `beyond/agent/` (`router.py`, `loop.py`, `guard.py`, `prompts.py`) | Missing | [beyond/brain.py](file:///d:/beyond/beyond/brain.py) handles orchestration; [beyond/app.py](file:///d:/beyond/beyond/app.py) passes all ~36 tools per turn (`<= 6` cap not implemented). |
| `beyond/safety/` (`sandbox.py`, `confirm.py`, `audit.py`, `undo.py`) | Missing | Only [beyond/safety.py](file:///d:/beyond/beyond/safety.py) (53 lines) exists; path checks are duplicated in `tools/apps.py` and `tools/files_extra.py` without Windows UNC/`\\?\`/ADS/8.3/symlink guards, `send2trash`, `backups/`, or `audit` table. |
| `beyond/observability/` (`doctor.py`, JSONL logs, metrics) | Missing | [beyond/doctor.py](file:///d:/beyond/beyond/doctor.py) (182 lines) and [beyond/logging_setup.py](file:///d:/beyond/beyond/logging_setup.py) (59 lines) sit at package root; `doctor.py` lacks `size_vram == size` (100% GPU) and 800 MiB VRAM headroom checks. |
| `beyond/memory/` | Missing | [beyond/memory.py](file:///d:/beyond/beyond/memory.py) (468 lines) and [beyond/knowledge.py](file:///d:/beyond/beyond/knowledge.py) (442 lines) sit at package root. |
| `tests/safety/` | Missing | Only [tests/test_safety.py](file:///d:/beyond/tests/test_safety.py) exists; no 40+ adversarial path/injection corpus yet. |
| `docs/DECISIONS.md` | Missing | Referenced by [AGENTS.md](file:///d:/beyond/AGENTS.md) Rules 8–9 and Phase 0 overview. |

---

## 2. Architecture Rules Check

### 2.1 `shell=True` Usage
- **Result: PASS (0 occurrences).**
- Verified across all 33 `.py` files in `beyond/`:
  - [beyond/tools/apps.py](file:///d:/beyond/beyond/tools/apps.py#L68) and [L161](file:///d:/beyond/beyond/tools/apps.py#L161) explicitly pass `shell=False` with list arguments.
  - [beyond/tools/system.py](file:///d:/beyond/beyond/tools/system.py#L193) and [L254](file:///d:/beyond/beyond/tools/system.py#L254), [beyond/voice_out.py](file:///d:/beyond/beyond/voice_out.py#L81), and [beyond/plugins/mcp_bridge.py](file:///d:/beyond/beyond/plugins/mcp_bridge.py#L89) use list-form `subprocess.run` / `subprocess.Popen`.

### 2.2 Files Over 300 Lines (`AGENTS.md` Rule 11)
**11 of 33** `.py` files in `beyond/` exceed the 300-line limit:

| File | Lines | Overage |
|---|---:|---:|
| [beyond/voice_out.py](file:///d:/beyond/beyond/voice_out.py) | 507 | +207 |
| [beyond/memory.py](file:///d:/beyond/beyond/memory.py) | 468 | +168 |
| [beyond/knowledge.py](file:///d:/beyond/beyond/knowledge.py) | 442 | +142 |
| [beyond/config.py](file:///d:/beyond/beyond/config.py) | 424 | +124 |
| [beyond/plugins/mcp_bridge.py](file:///d:/beyond/beyond/plugins/mcp_bridge.py) | 406 | +106 |
| [beyond/app.py](file:///d:/beyond/beyond/app.py) | 400 | +100 |
| [beyond/voice_in.py](file:///d:/beyond/beyond/voice_in.py) | 355 | +55 |
| [beyond/proactive.py](file:///d:/beyond/beyond/proactive.py) | 348 | +48 |
| [beyond/tools/web_reader.py](file:///d:/beyond/beyond/tools/web_reader.py) | 334 | +34 |
| [beyond/brain.py](file:///d:/beyond/beyond/brain.py) | 326 | +26 |
| [beyond/ui_pill.py](file:///d:/beyond/beyond/ui_pill.py) | 314 | +14 |

### 2.3 `@tool` Metadata (`tier`, `group`, `timeout`)
- **Result: FAIL (not implemented).**
- No `@tool` decorator exists in `beyond/`.
- Tools are plain functions or closures assembled in [beyond/tools/registry.py](file:///d:/beyond/beyond/tools/registry.py#L31-L105) (`build_tool_registry`) with no `tier`, `group`, or `timeout` metadata.
- Safety tiers are partially hardcoded by tool name in [beyond/safety.py](file:///d:/beyond/beyond/safety.py#L31-L53) (`classify_tool_tier`).

### 2.4 `beyond.py` Shim vs. Package Naming Conflict
- **Result: FAIL (active conflict).**
- Root [beyond.py](file:///d:/beyond/beyond.py) (6 lines) shadows the `beyond/` package when running `python -m beyond` from `d:\beyond` (`python -m beyond` resolves `beyond.py` as a top-level module instead of `beyond/__main__.py`).
- [pyproject.toml](file:///d:/beyond/pyproject.toml#L27-L28) defines console script `beyond = "beyond.app:main"`, which works when installed, but `python -m beyond check` / `python -m beyond doctor` fails until `beyond/__main__.py` is created and `beyond.py` is removed.

### 2.5 `config.toml` / `config.example.toml` vs. Roadmap Section 4.1
- **Roadmap gap:** [docs/ROADMAP.md](file:///d:/beyond/docs/ROADMAP.md) jumps from `## 3. Target architecture` (line 36) to `## 5. Phases Overview` (line 47); **Section 4.1 is absent** from `docs/ROADMAP.md`.
- **`config.toml`:** Untouched per `AGENTS.md` Rule 5 (gitignored).
- **`config.example.toml` vs. `BeyondConfig` ([beyond/config.py](file:///d:/beyond/beyond/config.py#L106-L155)):**
  - Present in `BeyondConfig` but **missing from [config.example.toml](file:///d:/beyond/config.example.toml)**: `max_tool_rounds` (`10`), `tray_enabled` (`True`), and `knowledge_dirs` (`("Desktop", "Documents", "Downloads")`).

---

## 3. Prioritized Remediation Plan (Phases 0–3)

### Phase 0: Baseline & Guardrails
1. **Entrypoint conflict (`P0-T4`):** Add `beyond/__main__.py` (supporting `check`, `doctor`, and default run) and delete root [beyond.py](file:///d:/beyond/beyond.py).
2. **Governance docs (`P0-T8`, `P0-T9`):** Create `docs/DECISIONS.md` and restore/document config key reference (fixing the missing Section 4.1 in `docs/ROADMAP.md` or documenting keys in `docs/DECISIONS.md` and [config.example.toml](file:///d:/beyond/config.example.toml)).
3. **VRAM / GPU doctor check (`P0-T5`):** Extend [beyond/doctor.py](file:///d:/beyond/beyond/doctor.py) to verify `size_vram == size` (100% GPU offload) and >= 800 MiB VRAM headroom.
4. **Config sync:** Document `max_tool_rounds`, `tray_enabled`, and `knowledge_dirs` in [config.example.toml](file:///d:/beyond/config.example.toml).

### Phase 1: Core Skeleton & Module Splitting
1. **Extract `beyond/core/`:** Create `types.py`, `events.py`, `state.py`, and move/split [beyond/text.py](file:///d:/beyond/beyond/text.py) into `beyond/core/text.py` (strictly pure Python, zero I/O).
2. **Freeze `beyond/ports.py`:** Define `LLM`, `STT`, `TTS`, `Embedder`, and `Net` protocols.
3. **Split oversized modules into `adapters/`, `memory/`, `observability/` (<300 lines each):**
   - Split [beyond/voice_out.py](file:///d:/beyond/beyond/voice_out.py) (507) -> `adapters/tts_kokoro.py`, `adapters/tts_edge.py`, plus SAPI/audio output.
   - Split [beyond/voice_in.py](file:///d:/beyond/beyond/voice_in.py) (355) -> `adapters/stt_whisper.py`, `adapters/audio_io.py`.
   - Split [beyond/memory.py](file:///d:/beyond/beyond/memory.py) (468) and [beyond/knowledge.py](file:///d:/beyond/beyond/knowledge.py) (442) into `beyond/memory/` submodules.
   - Split [beyond/config.py](file:///d:/beyond/beyond/config.py) (424), [beyond/plugins/mcp_bridge.py](file:///d:/beyond/beyond/plugins/mcp_bridge.py) (406), [beyond/app.py](file:///d:/beyond/beyond/app.py) (400), [beyond/proactive.py](file:///d:/beyond/beyond/proactive.py) (348), [beyond/tools/web_reader.py](file:///d:/beyond/beyond/tools/web_reader.py) (334), [beyond/brain.py](file:///d:/beyond/beyond/brain.py) (326), and [beyond/ui_pill.py](file:///d:/beyond/beyond/ui_pill.py) (314) below 300 lines.
4. **Architecture tests:** Add import-boundary tests enforcing `core/` purity and `app.py`-only adapter imports.

### Phase 2: Safety Spine & `@tool` Metadata
1. **`@tool` decorator (`P2-T1`):** Introduce `@tool(tier=..., group=..., timeout=...)` and migrate all tools in `beyond/tools/` and [beyond/tools/registry.py](file:///d:/beyond/beyond/tools/registry.py).
2. **Windows sandbox (`P2-T2`):** Consolidate duplicated path checks from `apps.py` and `files_extra.py` into `beyond/safety/sandbox.py` with UNC, `\\?\`, ADS, 8.3 short-name, and symlink checks, backed by `tests/safety/` (40+ adversarial cases).
3. **Policy, audit & undo (`P2-T3`..`P2-T6`):** Move tier/taint logic to `beyond/core/policy.py`, add `beyond/safety/confirm.py`, `beyond/safety/audit.py`, and `beyond/safety/undo.py` (`send2trash` + `backups/`).

### Phase 3: Router & Agent Loop
1. **Tool router (`P3-T1`):** Add `beyond/agent/router.py` using `@tool` `group` metadata to cap tools per turn at `<= 6` (down from ~36).
2. **Agent loop & guard (`P3-T2`..`P3-T4`):** Extract `beyond/agent/loop.py`, `beyond/agent/guard.py`, and `beyond/agent/prompts.py` (`<= 1,500` tokens) out of [beyond/brain.py](file:///d:/beyond/beyond/brain.py).
