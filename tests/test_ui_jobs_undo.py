"""Headless tests for Jobs & Undo tab, audit inspection, and 1-click rollback."""

from __future__ import annotations

import os
from pathlib import Path
import queue
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QLabel, QPushButton

from beyond.jobs import JobManager
from beyond.safety.audit import AuditLogger
from beyond.safety.undo import atomic_write_text
from beyond.ui.hud import BeyondHud
from beyond.ui.session import run_hud_loop


def _pump() -> None:
    app = QApplication.instance()
    if app is not None:
        app.processEvents()


def test_jobs_undo_tab_cancels_job_shows_audit_and_rolls_back(tmp_path: Path) -> None:
    backup_dir = tmp_path / "backups"
    target = tmp_path / "notes.txt"
    target.write_text("original text", encoding="utf-8")
    atomic_write_text(target, "edited text", backup_dir=backup_dir)
    assert target.read_text(encoding="utf-8") == "edited text"

    audit = AuditLogger(tmp_path / "audit.db")
    audit.record(
        tool_name="code_patch",
        tier=1,
        group_name="coding",
        args={"path": str(target)},
        decision="allow",
        tainted=False,
        outcome="completed",
    )

    jm = JobManager(audit_logger=audit)
    started = threading.Event()
    release = threading.Event()

    def slow_job(token) -> str:
        started.set()
        while not token.is_cancelled and not release.is_set():
            token.wait(0.02)
        token.raise_if_cancelled()
        return "done"

    job_id = jm.submit("index_files", slow_job)
    assert started.wait(timeout=2.0)

    hud = BeyondHud(
        enabled=True,
        title="Beyond",
        job_manager=jm,
        audit_logger=audit,
        backup_dir=backup_dir,
        search_root=tmp_path,
    )
    hud.start()
    try:
        drawer = hud._widget.drawer
        jobs_tab = drawer.jobs_tab
        drawer._tabs.setCurrentWidget(jobs_tab)
        _pump()

        labels = [lbl.text() for lbl in jobs_tab.findChildren(QLabel)]
        assert any("index_files" in txt for txt in labels)
        assert any("code_patch" in txt for txt in labels)
        assert any("notes.txt" in txt for txt in labels)

        buttons = {b.text(): b for b in jobs_tab.findChildren(QPushButton)}
        assert "Cancel" in buttons
        assert "Rollback" in buttons

        cancelled_ids: list[str] = []
        jobs_tab.job_cancelled.connect(cancelled_ids.append)
        buttons["Cancel"].click()
        _pump()

        snap = jm.wait(job_id, timeout=2.0)
        assert snap.status.value == "cancelled"
        assert cancelled_ids == [job_id]

        rolled: list[str] = []
        jobs_tab.rollback_completed.connect(rolled.append)
        buttons = {b.text(): b for b in jobs_tab.findChildren(QPushButton)}
        buttons["Rollback"].click()
        _pump()

        assert target.read_text(encoding="utf-8") == "original text"
        assert len(rolled) == 1
        assert "Rolled back notes.txt" in jobs_tab._status_label.text()
    finally:
        release.set()
        jm.shutdown(wait=True)
        audit.close()
        hud.close()
        _pump()


def test_run_hud_loop_skips_voice_when_muted_but_processes_typed() -> None:
    turn_q: queue.Queue[tuple[str, str]] = queue.Queue()
    stop_ev = threading.Event()
    heard: list[str] = []
    voice_calls = 0

    class FakeSpeech:
        def __init__(self) -> None:
            self.muted = True

        def listen_text(self) -> str:
            nonlocal voice_calls
            voice_calls += 1
            return "should not run"

    class FakeBrain:
        def think(self, history: list[dict[str, str]], text: str) -> str:
            heard.append(text)
            return "ok"

    class FakeSpeaker:
        def wait_idle(self) -> None:
            pass

        def interrupt(self) -> None:
            pass

    class FakeHud:
        def is_muted(self) -> bool:
            return True

        def exec_loop(self) -> int:
            turn_q.put(("text", "typed while muted"))
            deadline = time.monotonic() + 2.0
            while not heard and time.monotonic() < deadline:
                time.sleep(0.02)
            return 0

    run_hud_loop(
        hud=FakeHud(),
        turn_queue=turn_q,
        stop_requested=stop_ev,
        speech_input=FakeSpeech(),
        brain=FakeBrain(),
        speaker=FakeSpeaker(),
        history=[],
    )
    assert heard == ["typed while muted"]
    assert voice_calls == 0


def test_mute_toggled_wired_through_app_helpers() -> None:
    from types import SimpleNamespace
    from beyond.app_helpers import bind_hud_mute, start_pill_or_hud

    class FakeSpeech:
        def __init__(self) -> None:
            self.wake_enabled = True
            self.muted = False

    class FakeSpeaker:
        def interrupt(self) -> None:
            pass

    speech = FakeSpeech()
    turn_q: queue.Queue[tuple[str, str]] = queue.Queue()
    cfg = SimpleNamespace(name="Beyond", pill_enabled=True)
    args = SimpleNamespace(text=False, no_pill=False, config=None)
    hud, using_qt = start_pill_or_hud(
        config=cfg, args=args, speaker=FakeSpeaker(), turn_queue=turn_q,
        beyond_hud_cls=BeyondHud, status_pill_cls=None, default_status_pill=None,
    )
    assert using_qt and hud is not None
    try:
        bind_hud_mute(hud, speech)
        hud._widget.drawer._mute_btn.click()
        _pump()
        assert speech.muted is True
        assert speech.wake_enabled is False
        assert hud._widget.drawer._mute_btn.text() == "Unmute"

        hud._widget.drawer._mute_btn.click()
        _pump()
        assert speech.muted is False
        assert speech.wake_enabled is True
        assert hud._widget.drawer._mute_btn.text() == "Mute"
    finally:
        hud.close()
        _pump()
