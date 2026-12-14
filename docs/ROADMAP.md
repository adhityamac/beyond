# Beyond: Upgrade Roadmap

*A phased plan to grow Beyond from a voice chatbot into a safe, local, semi-autonomous assistant, without breaking what already works.*

| | |
|---|---|
| **Machine** | Windows, i7-13650HX (14 cores), 16 GB RAM, RTX 4050 with 6 GB VRAM |
| **Brain** | `qwen35-abl-32k` (Qwen 3.5 4B abliterated, 32K context, must stay at 100% GPU) |
| **Language** | English only |
| **Rule zero** | Every phase ends green, tagged, and revertible. `main` / `master` never breaks. |

---

## 0. How to use this document

1. **Every task has an ID** like `P2-T3`. One task is one commit.
2. **The loop for every phase:** create branch `phase/N-name`, do tasks in order, run the gate, merge with `--no-ff`, tag `phase-N-done`.
3. **Gates are pass/fail.** Phase N+1 does not start until Phase N's gate is green.
4. **Save this file as `docs/ROADMAP.md`** and keep section 9 in `AGENTS.md` at the repo root.

---

## 2. Design principles

1. **Strangler, not rewrite.** Wrap old code in the new structure, switch over, then delete the old path.
2. **Ports and adapters.** Core never imports hardware, network, or OS code.
3. **The conscience is code.** The model proposes, and code decides. Safety is never a prompt.
4. **Small model, small prompt.** Route each turn to a tool group and show the model at most 6 tools.
5. **The GPU is sacred.** Only the LLM runs on the GPU. Speech, embeddings, and OCR run on the CPU.
6. **Offline-first, online-better.** Every capability has a local floor.
7. **Reversible or confirmed.** Every action is undoable or needs an explicit yes.
8. **Measure before and after.** Record a baseline, then gate every phase on regressions.

---

## 3. Target architecture

- `core/`: pure Python, no I/O (`types.py`, `events.py`, `state.py`, `policy.py`, `text.py`).
- `ports.py`: frozen interfaces (`LLM`, `STT`, `TTS`, `Embedder`, `Net`).
- `agent/`, `tools/`, `memory/`, `safety/`: application layer importing `core/` and downward only.
- `adapters/`: hardware, network, OS adapters (`llm_ollama.py`, `stt_whisper.py`, `tts_edge.py`, `tts_kokoro.py`, `audio_io.py`, `embed_ollama.py`, `net.py`).
- `app.py`: composition root (only file that imports adapters).
- `observability/`: structured JSONL logs, metrics, `doctor.py`.

---

## 5. Phases Overview

- **Phase 0: Baseline and guardrails** (`P0-T1`..`P0-T9`) — Audit, baseline bench, `.gitignore` hygiene, entry points (`__main__.py` + `beyond` script), `beyond doctor` (with VRAM/GPU checks), config validation, DB migrations/backups, `AGENTS.md`, `DECISIONS.md`.
- **Phase 1: Core skeleton** (`P1-T1`..`P1-T8`) — `core/types.py`, `core/events.py`, `ports.py`, `core/text.py`, adapters, `core/state.py` FSM, `app.py` composition root, fakes, architecture tests.
- **Phase 2: Safety spine and first real tools** (`P2-T1`..`P2-T10`) — `@tool` metadata & dispatcher, `safety/sandbox.py` (Windows UNC/`\\?\`/ADS/8.3/symlink checks + 40+ adversarial cases), `core/policy.py` (`decide()` + taint tracking), `safety/confirm.py`, `safety/audit.py`, `safety/undo.py` (`send2trash` + backups), zero `shell=True`.
- **Phase 3: Router and agent loop** (`P3-T1`..`P3-T8`) — `agent/router.py` (<=6 tools per turn), `agent/loop.py` (plan/act/observe/verify), `agent/guard.py`, `agent/prompts.py` (<=1,500 tokens), 10-scenario suite.
- **Phase 4: Second brain** (`P4-T1`..`P4-T10`) — Migration 002 (FTS5 + triggers + embeddings), scanner, extractors, chunker, CPU embedder (`num_gpu: 0`), RRF hybrid search, opt-in browser history, background pause-while-busy indexer.
- **Phase 5: Voice upgrade and online/offline switch** (`P5-T1`..`P5-T7`) — `adapters/net.py`, Edge -> Kokoro -> text chain, `bench_stt.py`, endpointing, barge-in, latency metrics.
- **Phase 6: Screen understanding** (`P6-T1`..`P6-T7`) — `senses/screen.py`, `screen_describe`, UIA (`pywinauto`/`uiautomation`), untrusted tainting, password-field & banking denylist privacy guards.
- **Phase 7: Coding agent** (`P7-T1`..`P7-T7`) — `[projects]` sandbox, `code_tree`/`code_search`/`code_read`, patch validation (<=200 lines), `beyond/<slug>` branch isolation, allowlisted `run_tests`/`run_command`.
- **Phase 8: Online plugins** (`P8-T1`..`P8-T8`) — `plugins/<name>/manifest.toml`, `ddgs` web search, Gmail & Calendar via `keyring`, WhatsApp prefill, music, 10+ injection test corpus.
- **Phase 9: Always-on and polish** (`P9-T1`..`P9-T7`) — `beyond run --background`, `pystray` tray, power awareness, model lifecycle, `beyond export`/`restore`, `beyond privacy`, docs.
