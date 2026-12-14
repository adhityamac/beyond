# Beyond Architecture

## As-Is Audit (P0-T1)

Audited on branch `phase/0-baseline` (after Phase 2–10 initial implementation, 339 passing tests).

### Package Layout (`beyond/`)

| Module | Purpose | Public Symbols |
|---|---|---|
| `beyond/__init__.py` | Package version metadata | `__version__` |
| `beyond/app.py` | CLI parsing, composition wiring, main loop | `parse_args`, `main` |
| `beyond/autostart.py` | Windows Startup folder launcher management | `get_startup_dir`, `install_startup`, `remove_startup` |
| `beyond/brain.py` | Ollama model selection, capability detection, streaming tool loop | `pick_model`, `detect_capabilities`, `BeyondBrain` |
| `beyond/config.py` | TOML and `BEYOND_*` env configuration loader | `BeyondConfig`, `load_config` |
| `beyond/doctor.py` | Runtime dependency, Ollama, audio, and DB self-diagnostics | `run_doctor` |
| `beyond/knowledge.py` | Local folder RAG index and session summary store (SQLite) | `chunk_text`, `KnowledgeBase` |
| `beyond/logging_setup.py` | Rotating JSONL logger configuration | `setup_logging` |
| `beyond/memory.py` | Persistent semantic fact memory (SQLite + embeddings) | `MemoryStore`, `make_memory_tools` |
| `beyond/plugins/mcp_bridge.py` | Stdio JSON-RPC 2.0 MCP client and tool loader | `MCPError`, `MCPStdioClient`, `load_mcp_tools` |
| `beyond/proactive.py` | Background resource, process, and briefing watchers + DND | `ProactiveEngine` |
| `beyond/safety.py` | Action tier enum and confirmation helpers | `ActionTier`, `require_confirmation`, `classify_tool_tier` |
| `beyond/text.py` | Sentence splitting, `<think>` stripping, wake-word helpers | `pop_sentences`, `visible_text`, `clean_for_speech`, `is_wake`, `strip_wake_prefix` |
| `beyond/timers.py` | Duration parsing and background timer manager | `parse_duration`, `TimerManager` |
| `beyond/tray.py` | Optional `pystray` Windows system tray controller | `TrayController` |
| `beyond/ui_pill.py` | Thread-safe `tkinter` always-on-top status pill | `StatusPill` |
| `beyond/vad.py` | Silero VAD (ONNX v4/v5) with RMS energy fallback | `VoiceActivityDetector` |
| `beyond/voice_in.py` | Microphone stream, calibration, wake word, Whisper transcription | `rms`, `drain`, `beep`, `calibrate`, `transcribe`, `record_held`, `collect_until_silence`, `SpeechInput` |
| `beyond/voice_out.py` | Kokoro local neural, Edge-TTS, and SAPI fallback `Speaker` | `synthesize_sapi`, `synthesize_local_neural`, `Speaker` |

### Tools (`beyond/tools/`)

| Module | Purpose | Public Symbols |
|---|---|---|
| `beyond/tools/apps.py` | Whitelisted app launch, web search, sandboxed file search/open | `make_app_tools` |
| `beyond/tools/clipboard.py` | Win32 `ctypes` clipboard read/write | `clipboard_read`, `clipboard_write` |
| `beyond/tools/files_extra.py` | Sandboxed folder creation, move, note write, confirmed delete | `make_file_extra_tools` |
| `beyond/tools/knowledge_tools.py` | Knowledge search, index, and session recall wrappers | `make_knowledge_tools` |
| `beyond/tools/proactive_tools.py` | DND, process watch, and instant briefing wrappers | `make_proactive_tools` |
| `beyond/tools/registry.py` | Aggregates all tools into a dict for Ollama | `build_tool_registry` |
| `beyond/tools/routines.py` | Declarative `config.toml` routine runner | `make_routine_tools` |
| `beyond/tools/system.py` | CPU/RAM/battery/net status, volume (`pycaw`), media, brightness, power | `system_status`, `volume_control`, `media_control`, `brightness_control`, `system_power` |
| `beyond/tools/timer_tools.py` | Timer creation, listing, and cancellation wrappers | `make_timer_tools` |
| `beyond/tools/vision.py` | Active window metadata and on-demand multimodal screen inspect | `get_active_window`, `capture_screen_png`, `make_vision_tools` |
| `beyond/tools/web_reader.py` | SSRF-validated HTTP fetch and HTML text extraction | `validate_public_url`, `html_to_text`, `fetch_webpage`, `make_web_reader_tool` |
| `beyond/tools/windows.py` | Win32 `ctypes` window list, focus, snap, and confirmed close | `MONITORINFO`, `list_windows`, `focus_window`, `snap_window`, `close_window` |

### Test Suite (`tests/`)
- `tests/test_app.py`, `tests/test_brain.py`, `tests/test_config.py`, `tests/test_files_extra.py`, `tests/test_knowledge.py`, `tests/test_mcp_bridge.py`, `tests/test_memory.py`, `tests/test_ops.py`, `tests/test_proactive.py`, `tests/test_routines.py`, `tests/test_safety.py`, `tests/test_text.py`, `tests/test_timers.py`, `tests/test_tools.py`, `tests/test_tray.py`, `tests/test_ui_pill.py`, `tests/test_vad.py`, `tests/test_vision.py`, `tests/test_voice_in.py`, `tests/test_voice_out.py`, `tests/test_web_reader.py`, `tests/test_windows_tools.py`, `tests/eval_harness.py`.

### Known Gaps vs. Target Architecture
1. `beyond.py` shim sits alongside `beyond/` package (target: replace with `beyond/__main__.py` and console script).
2. `app.py` and `brain.py` couple directly to concrete adapters rather than `ports.py` protocols and pure `core/` modules.
3. All ~36 tools are passed to the 4B model on every turn (target: `agent/router.py` capping at `<= 6` tools per call).
4. `core/policy.py` taint tracking, `audit` table, `backups/` undo manifests, and `send2trash` are not yet wired.
5. `beyond --doctor` does not yet verify `size_vram == size` (100% GPU) and 800 MiB VRAM headroom.
