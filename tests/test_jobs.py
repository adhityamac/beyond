"""Unit tests for beyond.jobs.JobManager (P12-T1)."""

from __future__ import annotations

import threading
import time

import pytest

from beyond.core.state import VoiceState, VoiceStateMachine
from beyond.jobs import (
    MAX_CONCURRENT_JOBS,
    CancelToken,
    JobCancelledError,
    JobConfirmationRequiredError,
    JobManager,
    JobStatus,
)
from beyond.safety.audit import AuditLogger


def test_max_concurrent_validation() -> None:
    with pytest.raises(ValueError):
        JobManager(max_concurrent=0)
    with pytest.raises(ValueError):
        JobManager(max_concurrent=MAX_CONCURRENT_JOBS + 1)

    mgr = JobManager(max_concurrent=2)
    try:
        assert mgr.max_concurrent == 2
    finally:
        mgr.shutdown()


def test_concurrency_cap_bounds_running_jobs_to_two() -> None:
    active = 0
    peak = 0
    active_lock = threading.Lock()
    two_running = threading.Event()
    release_all = threading.Event()

    def worker(token: CancelToken) -> str:
        nonlocal active, peak
        with active_lock:
            active += 1
            peak = max(peak, active)
            if active == 2:
                two_running.set()
        release_all.wait(timeout=3.0)
        with active_lock:
            active -= 1
        return "ok"

    mgr = JobManager()
    try:
        j1 = mgr.submit("job1", worker)
        j2 = mgr.submit("job2", worker)
        assert two_running.wait(timeout=2.0)

        j3 = mgr.submit("job3", worker)
        j4 = mgr.submit("job4", worker)
        time.sleep(0.05)

        assert peak == 2
        snap3 = mgr.get(j3)
        snap4 = mgr.get(j4)
        assert snap3 is not None and snap3.status == JobStatus.QUEUED
        assert snap4 is not None and snap4.status == JobStatus.QUEUED

        release_all.set()
        for jid in (j1, j2, j3, j4):
            snap = mgr.wait(jid, timeout=3.0)
            assert snap.status == JobStatus.COMPLETED
            assert snap.result == "ok"
        assert peak == 2
    finally:
        release_all.set()
        mgr.shutdown()


def test_cooperative_cancellation_running_and_queued() -> None:
    started = threading.Event()
    release_blocker = threading.Event()
    audit = AuditLogger(":memory:")
    mgr = JobManager(max_concurrent=1, audit_logger=audit)

    try:
        def cancellable_job(token: CancelToken) -> str:
            started.set()
            while not token.is_cancelled:
                token.wait(timeout=0.01)
            token.raise_if_cancelled()
            return "unreachable"

        j1 = mgr.submit("cancellable", cancellable_job)
        assert started.wait(timeout=2.0)
        j2 = mgr.submit("queued-job", lambda tok: (release_blocker.wait(1.0), "done")[1])

        assert mgr.cancel(j2) is True
        snap2 = mgr.wait(j2, timeout=2.0)
        assert snap2.status == JobStatus.CANCELLED

        assert mgr.cancel(j1) is True
        snap1 = mgr.wait(j1, timeout=2.0)
        assert snap1.status == JobStatus.CANCELLED
        assert mgr.cancel(j1) is False

        outcomes = [row["outcome"] for row in audit.recent(limit=20)]
        assert outcomes.count("cancelled") == 2
        assert "started" in outcomes
    finally:
        release_blocker.set()
        mgr.shutdown()
        audit.close()


def test_tier2_confirmation_required_for_side_effect_jobs() -> None:
    audit = AuditLogger(":memory:")
    executed: list[str] = []

    mgr = JobManager(audit_logger=audit)
    try:
        with pytest.raises(JobConfirmationRequiredError):
            mgr.submit(
                "delete-temp",
                lambda tok: executed.append("ran"),
                side_effect=True,
                args={"confirm": True},
            )
        assert executed == []

        rows = audit.recent(limit=5)
        assert len(rows) == 1
        assert rows[0]["decision"] == "deny"
        assert rows[0]["outcome"] == "confirmation_required"
        assert rows[0]["tier"] == 2
    finally:
        mgr.shutdown()
        audit.close()


def test_tier2_confirmation_callback_allows_or_denies() -> None:
    audit = AuditLogger(":memory:")
    prompts: list[tuple[str, int]] = []
    decision_flag = {"allow": False}

    def confirm_fn(name: str, tier: int, args: dict) -> bool:
        prompts.append((name, tier))
        return decision_flag["allow"]

    mgr = JobManager(audit_logger=audit, confirm_fn=confirm_fn)
    try:
        with pytest.raises(JobConfirmationRequiredError):
            mgr.submit("cleanup", lambda tok: "nope", side_effect=True)
        assert prompts == [("cleanup", 2)]

        decision_flag["allow"] = True
        jid = mgr.submit("cleanup", lambda tok: "ok", side_effect=True)
        snap = mgr.wait(jid, timeout=2.0)
        assert snap.status == JobStatus.COMPLETED
        assert snap.result == "ok"
    finally:
        mgr.shutdown()
        audit.close()


def test_audit_logging_on_start_complete_and_failure() -> None:
    audit = AuditLogger(":memory:")
    mgr = JobManager(audit_logger=audit)
    try:
        ok_id = mgr.submit("index-notes", lambda tok: 42)
        assert mgr.wait(ok_id, timeout=2.0).status == JobStatus.COMPLETED

        def boom(tok: CancelToken) -> None:
            raise RuntimeError("disk full")

        bad_id = mgr.submit("bad-job", boom)
        bad_snap = mgr.wait(bad_id, timeout=2.0)
        assert bad_snap.status == JobStatus.FAILED
        assert "RuntimeError: disk full" in (bad_snap.error or "")

        rows = audit.recent(limit=10)
        by_outcome = [(r["tool_name"], r["outcome"], r["decision"]) for r in rows]
        assert ("job:index-notes", "started", "allow") in by_outcome
        assert ("job:index-notes", "completed", "allow") in by_outcome
        assert ("job:bad-job", "started", "allow") in by_outcome
        assert ("job:bad-job", "failed", "allow") in by_outcome
    finally:
        mgr.shutdown()
        audit.close()


def test_idle_only_voice_announcement() -> None:
    fsm = VoiceStateMachine()
    announcements: list[str] = []

    mgr = JobManager(
        announce_fn=announcements.append,
        is_idle_fn=lambda: fsm.state == VoiceState.IDLE,
    )
    try:
        # Busy state -> suppress announcement
        fsm.transition(VoiceState.LISTENING)
        j1 = mgr.submit("quiet-job", lambda tok: "done", announce_message="Quiet done")
        assert mgr.wait(j1, timeout=2.0).status == JobStatus.COMPLETED
        assert announcements == []

        # Idle state -> announce completion
        fsm.transition(VoiceState.IDLE)
        j2 = mgr.submit("loud-job", lambda tok: "done", announce_message="Loud done")
        assert mgr.wait(j2, timeout=2.0).status == JobStatus.COMPLETED
        assert announcements == ["Loud done"]

        # Failed job -> no completion announcement
        j3 = mgr.submit("fail-job", lambda tok: (_ for _ in ()).throw(ValueError("x")))
        assert mgr.wait(j3, timeout=2.0).status == JobStatus.FAILED
        assert announcements == ["Loud done"]
    finally:
        mgr.shutdown()


def test_list_jobs_and_cancel_all() -> None:
    blocker = threading.Event()
    mgr = JobManager(max_concurrent=1)
    try:
        j1 = mgr.submit("first", lambda tok: (tok.wait(timeout=2.0), "1")[1])
        j2 = mgr.submit("second", lambda tok: "2")

        all_jobs = mgr.list_jobs()
        assert len(all_jobs) == 2
        assert {j.job_id for j in all_jobs} == {j1, j2}

        cancelled_count = mgr.cancel_all()
        assert cancelled_count >= 1
        assert mgr.wait(j1, timeout=2.0).status == JobStatus.CANCELLED
        assert mgr.wait(j2, timeout=2.0).status == JobStatus.CANCELLED
        assert mgr.list_jobs(include_finished=False) == []
    finally:
        blocker.set()
        mgr.shutdown()


def test_cancel_token_raise_if_cancelled() -> None:
    token = CancelToken()
    token.raise_if_cancelled()
    token.cancel()
    with pytest.raises(JobCancelledError):
        token.raise_if_cancelled()
