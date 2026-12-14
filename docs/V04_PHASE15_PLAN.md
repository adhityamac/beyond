# Beyond Phase 15 Plan (Live Wiring & Windows UI Automation)

Grounded in [GLOSSARY.md](../GLOSSARY.md) and `AGENTS.md`. Each task (`P15-T<m>`) is scoped to one atomic commit, keeps files under 300 lines, preserves `core/` purity, and leaves `tests/safety/` untouched.

- **P15-T1: Add `JobManager` `@tool`s (`start_job`, `list_jobs`, `cancel_job`)**
  - Create `beyond/tools/job_tools.py` exposing `@tool`-decorated wrappers (`tier=2` for side-effecting `start_job`, `tier=0` for `list_jobs`/`cancel_job`, `group="jobs"`, `timeout=10.0`) over `JobManager`, plus a safe background test/command runner preset.
  - Gate: `tests/test_job_tools.py` passes.

- **P15-T2: Wire v0.3.0 subsystems into live `beyond run` runtime**
  - Wire `JobManager`, `load_plugins` (`beyond/plugins/loader.py`), `voice_barge`, and `voice_partial` into `beyond/app.py`, `beyond/ui/session.py`, and `beyond/agent/session.py`.
  - Gate: `tests/test_app.py`, `tests/test_e2e_headless.py`, and `python -m beyond check` pass.

- **P15-T3: Add Windows `UI Automation` `@tool`s**
  - Create `beyond/tools/uia.py` with `@tool`-decorated `ui_inspect_window` (`tier=0`), `ui_click_control` (`tier=2`), and `ui_type_control` (`tier=2`), all `group="windows"`, `timeout=10.0`, using an injectable/mockable Windows UIA backend (`comtypes`/Win32).
  - Gate: `tests/test_uia_tools.py` passes headlessly.

- **P15-T4: Register Phase 15 tools in `registry.py` & `router.py`**
  - Wire `make_job_tools` and `make_uia_tools` into `beyond/tools/registry.py` and `beyond/agent/router.py` (`MAX_ROUTED_TOOLS = 6` preserved).
  - Gate: `python -m beyond check` and `python -m bench.run_all --smoke` pass 100%.
