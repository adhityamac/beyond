# Rules for coding agents working on Beyond

1. Read only the current phase section of `docs/ROADMAP.md` and the files you will touch.
   Do not read the whole roadmap.
2. Do exactly one task ID at a time. One task is one commit, message `"P<n>-T<m>: <summary>"`.
3. Before every commit, run: `python -m beyond check` (or `pytest -q` until `beyond check` exists in Phase 0).
   Commit only if it passes. If it fails, fix the code, not the test.
4. Never edit, weaken, skip, or delete anything under `tests/safety/`.
   Never change the adversarial corpus to make a test pass.
5. Never touch: `memory.db*`, `memory.json`, `config.toml`, `.venv/`, `.git/`, `logs/`, `backups/`.
6. `core/` may import nothing from other layers. Only `app.py` imports adapters.
   No `shell=True`. No bare subprocess with a shell string.
7. Every tool is registered with `@tool` and has `tier`, `group`, and `timeout`.
   Safety logic lives in `core/policy.py` and `safety/`. Never in a prompt.
8. Public interfaces in `ports.py` are frozen within a phase. If one must change,
   write an entry in `docs/DECISIONS.md` and stop to ask.
9. Do not add a dependency without adding it to `pyproject.toml` and `DECISIONS.md`.
10. If the repo state is unclear, run `git status` and read the file. Do not guess.
11. Keep files under 300 lines. If a change needs more, split the module first.
12. When a task is done, say which gate items it satisfies. Then stop.
