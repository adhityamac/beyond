"""Unit tests for beyond.tools.job_tools (P15-T1)."""

from __future__ import annotations

from pathlib import Path
import threading
import time

from beyond.core.policy import TaintSource
from beyond.jobs import CancelToken, JobManager, JobStatus
from beyond.tools.job_tools import make_job_tools
from beyond.tools.meta import ToolDispatcher, get_tool_meta


def _extract_job_id(output: str) -> str:
    marker = "(id "
    start = output.index(marker) + len(marker)
    end = output.index(",", start)
    return output[start:end].strip()


def test_job_tools_metadata() -> None:
    mgr = JobManager()
    try:
        start_job, list_jobs, cancel_job = make_job_tools(mgr)

        start_meta = get_tool_meta(start_job)
        list_meta = get_tool_meta(list_jobs)
        cancel_meta = get_tool_meta(cancel_job)

        assert start_meta is not None
        assert (start_meta.name, start_meta.tier, start_meta.group, start_meta.timeout) == (
            "start_job",
            2,
            "jobs",
            10.0,
        )
        assert list_meta is not None
        assert (list_meta.name, list_meta.tier, list_meta.group, list_meta.timeout) == (
            "list_jobs",
            0,
            "jobs",
            5.0,
        )
        assert cancel_meta is not None
        assert (cancel_meta.name, cancel_meta.tier, cancel_meta.group, cancel_meta.timeout) == (
            "cancel_job",
            0,
            "jobs",
            5.0,
        )
    finally:
        mgr.shutdown()


def test_dispatcher_requires_tier2_confirmation_for_start_job(tmp_path: Path) -> None:
    ran: list[str] = []

    def ok_preset(token: CancelToken) -> str:
        token.raise_if_cancelled()
        ran.append("ok")
        return "done"

    mgr = JobManager(confirm_fn=lambda name, tier, args: True)
    try:
        start_job, list_jobs, cancel_job = make_job_tools(
            mgr,
            allowed_dirs=[tmp_path],
            presets={"ok": ok_preset},
        )
        dispatcher = ToolDispatcher(
            {"start_job": start_job, "list_jobs": list_jobs, "cancel_job": cancel_job}
        )

        blocked = dispatcher.dispatch(
            "start_job",
            {"name": "demo", "preset": "ok"},
            confirmed=False,
        )
        assert blocked.ok is False
        assert blocked.output.startswith("CONFIRM_REQUIRED:")
        assert mgr.list_jobs() == []

        tainted_blocked = dispatcher.dispatch(
            "start_job",
            {"name": "demo", "preset": "ok"},
            taint=TaintSource.WEB,
            confirmed=False,
        )
        assert tainted_blocked.ok is False
        assert tainted_blocked.output.startswith("CONFIRM_REQUIRED:")

        allowed = dispatcher.dispatch(
            "start_job",
            {"name": "demo", "preset": "ok"},
            confirmed=True,
        )
        assert allowed.ok is True
        job_id = _extract_job_id(allowed.output)
        snap = mgr.wait(job_id, timeout=3.0)
        assert snap.status == JobStatus.COMPLETED
        assert snap.result == "done"
        assert ran == ["ok"]
    finally:
        mgr.shutdown()


def test_start_job_without_confirm_fn_returns_confirmation_message() -> None:
    mgr = JobManager()
    try:
        start_job, _, _ = make_job_tools(mgr, presets={"noop": lambda tok: "ok"})
        out = start_job(name="unconfirmed", preset="noop")
        assert "Confirmation required" in out
        assert mgr.list_jobs() == []
    finally:
        mgr.shutdown()


def test_start_job_validation_and_sandbox(tmp_path: Path) -> None:
    outside_dir = tmp_path.parent
    sandbox_dir = tmp_path / "proj"
    sandbox_dir.mkdir()

    mgr = JobManager(confirm_fn=lambda *_: True)
    try:
        start_job, _, _ = make_job_tools(mgr, allowed_dirs=[sandbox_dir])

        assert "name must be a non-empty string" in start_job(name="  ", preset="pytest")
        assert "not allowed" in start_job(name="bad", preset="bash")
        assert "must not start with '-'" in start_job(name="flag", preset="pytest", target="-k foo")
        assert "Access denied" in start_job(
            name="escape",
            preset="pytest",
            target=str(outside_dir),
        )
        assert mgr.list_jobs() == []
    finally:
        mgr.shutdown()


def test_list_and_cancel_jobs_cooperative(tmp_path: Path) -> None:
    started = threading.Event()
    release = threading.Event()

    def slow_job(token: CancelToken) -> str:
        started.set()
        while not token.is_cancelled:
            if release.is_set():
                return "finished"
            token.wait(timeout=0.01)
        token.raise_if_cancelled()
        return "unreachable"

    mgr = JobManager(confirm_fn=lambda *_: True)
    try:
        start_job, list_jobs, cancel_job = make_job_tools(
            mgr,
            allowed_dirs=[tmp_path],
            presets={"slow": slow_job, "fast": lambda tok: "quick"},
        )

        assert list_jobs() == "No background jobs."
        assert list_jobs(include_finished=False) == "No active background jobs."

        fast_out = start_job(name="quick-job", preset="fast")
        fast_id = _extract_job_id(fast_out)
        assert mgr.wait(fast_id, timeout=3.0).status == JobStatus.COMPLETED

        assert list_jobs(include_finished=False) == "No active background jobs."
        assert "quick-job [completed]" in list_jobs(include_finished=True)

        slow_out = start_job(name="long-job", preset="slow")
        slow_id = _extract_job_id(slow_out)
        assert started.wait(timeout=2.0)

        active_listing = list_jobs(include_finished=False)
        assert slow_id in active_listing
        assert fast_id not in active_listing

        assert "Cancellation requested" in cancel_job(slow_id)
        snap = mgr.wait(slow_id, timeout=3.0)
        assert snap.status == JobStatus.CANCELLED

        assert "already cancelled" in cancel_job(slow_id)
        assert "Unknown job" in cancel_job("missing-id")
        assert "Invalid job_id" in cancel_job("   ")
    finally:
        release.set()
        mgr.shutdown()


def test_unittest_preset_runs_and_completes_in_sandbox(tmp_path: Path) -> None:
    test_file = tmp_path / "test_sample.py"
    test_file.write_text(
        "import unittest\n\n"
        "class SampleTest(unittest.TestCase):\n"
        "    def test_truth(self):\n"
        "        self.assertEqual(1 + 1, 2)\n",
        encoding="utf-8",
    )

    mgr = JobManager(confirm_fn=lambda *_: True)
    try:
        start_job, _, _ = make_job_tools(mgr, allowed_dirs=[tmp_path])
        out = start_job(name="sample-unittest", preset="unittest", target="test_sample.py")
        job_id = _extract_job_id(out)
        snap = mgr.wait(job_id, timeout=10.0)
        assert snap.status == JobStatus.COMPLETED
        assert isinstance(snap.result, str)
        assert "Exit code 0" in snap.result
    finally:
        mgr.shutdown()


def test_unittest_preset_honours_cancellation(tmp_path: Path) -> None:
    marker = tmp_path / "started.txt"
    test_file = tmp_path / "test_slow.py"
    test_file.write_text(
        "import time\n"
        "import unittest\n"
        "from pathlib import Path\n\n"
        "class SlowTest(unittest.TestCase):\n"
        "    def test_sleep(self):\n"
        f"        Path({str(marker)!r}).write_text('1', encoding='utf-8')\n"
        "        time.sleep(10)\n",
        encoding="utf-8",
    )

    mgr = JobManager(confirm_fn=lambda *_: True)
    try:
        start_job, _, cancel_job = make_job_tools(mgr, allowed_dirs=[tmp_path])
        out = start_job(name="slow-unittest", preset="unittest", target="test_slow.py")
        job_id = _extract_job_id(out)

        deadline = time.monotonic() + 5.0
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert marker.exists()

        assert "Cancellation requested" in cancel_job(job_id)
        snap = mgr.wait(job_id, timeout=5.0)
        assert snap.status == JobStatus.CANCELLED
    finally:
        mgr.shutdown()
