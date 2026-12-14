"""Session-scoped bounded background job manager for Beyond."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
import threading
import time
from typing import Any
import uuid

from beyond.core.events import EventBus
from beyond.core.policy import TaintSource, decide
from beyond.safety.audit import AuditLogger

__all__ = [
    "MAX_CONCURRENT_JOBS", "BackgroundJob", "CancelToken",
    "JobCancelledError", "JobConfirmationRequiredError", "JobManager", "JobStatus",
]

MAX_CONCURRENT_JOBS = 2
_TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})


class JobStatus(str, Enum):
    """Lifecycle states of a session-scoped Background Job."""
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobCancelledError(Exception):
    """Raised by ``CancelToken.raise_if_cancelled`` when a job is cancelled."""


class JobConfirmationRequiredError(PermissionError):
    """Raised when a side-effecting job lacks Tier-2 Confirmation."""


class CancelToken:
    """Thread-safe cooperative cancellation token passed to background jobs."""

    def __init__(self) -> None:
        self._event = threading.Event()

    @property
    def is_cancelled(self) -> bool:
        """Return ``True`` if cancellation has been requested."""
        return self._event.is_set()

    def cancel(self) -> None:
        """Signal cooperative cancellation."""
        self._event.set()

    def wait(self, timeout: float | None = None) -> bool:
        """Wait up to ``timeout`` seconds for cancellation; return current flag."""
        return self._event.wait(timeout=timeout)

    def raise_if_cancelled(self) -> None:
        """Raise ``JobCancelledError`` if cancellation has been requested."""
        if self._event.is_set():
            raise JobCancelledError("Background job was cancelled.")


@dataclass(frozen=True, slots=True)
class BackgroundJob:
    """Immutable snapshot of a Background Job's metadata and outcome."""
    job_id: str
    name: str
    status: JobStatus
    tier: int
    side_effect: bool
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    result: Any = None
    error: str | None = None


@dataclass(slots=True)
class _JobEntry:
    job_id: str
    name: str
    tier: int
    side_effect: bool
    tainted: bool
    created_at: float
    token: CancelToken
    done_event: threading.Event
    status: JobStatus = JobStatus.QUEUED
    started_at: float | None = None
    finished_at: float | None = None
    result: Any = None
    error: str | None = None
    cancel_audited: bool = False

    def snapshot(self) -> BackgroundJob:
        return BackgroundJob(
            self.job_id, self.name, self.status, self.tier, self.side_effect,
            self.created_at, self.started_at, self.finished_at, self.result, self.error,
        )


class JobManager:
    """Session-scoped in-memory manager for bounded Background Jobs (<= 2 concurrent)."""

    def __init__(
        self, *, max_concurrent: int = MAX_CONCURRENT_JOBS,
        audit_logger: AuditLogger | None = None,
        confirm_fn: Callable[[str, int, Mapping[str, Any]], bool] | None = None,
        announce_fn: Callable[[str], Any] | None = None,
        is_idle_fn: Callable[[], bool] | None = None, bus: EventBus | None = None,
    ) -> None:
        if max_concurrent < 1 or max_concurrent > MAX_CONCURRENT_JOBS:
            raise ValueError(f"max_concurrent must be 1..{MAX_CONCURRENT_JOBS}, got {max_concurrent}")
        self._max_concurrent = max_concurrent
        self._audit = audit_logger
        self._confirm_fn = confirm_fn
        self._announce_fn = announce_fn
        self._is_idle_fn = is_idle_fn
        self._bus = bus
        self._lock = threading.RLock()
        self._jobs: dict[str, _JobEntry] = {}
        self._closed = False
        self._executor = ThreadPoolExecutor(
            max_workers=self._max_concurrent, thread_name_prefix="beyond-job"
        )

    @property
    def max_concurrent(self) -> int:
        """Maximum number of concurrently executing Background Jobs."""
        return self._max_concurrent

    def submit(
        self, name: str, fn: Callable[[CancelToken], Any], *,
        side_effect: bool = False, tier: int = 0, args: Mapping[str, Any] | None = None,
        taint: TaintSource | bool = TaintSource.NONE, confirmed: bool = False,
        announce_message: str | None = None,
    ) -> str:
        """Validate Tier-2 Confirmation, enqueue ``fn``, and return its ``job_id``."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Job name must be a non-empty string.")
        if not callable(fn):
            raise TypeError("Job target fn must be callable.")

        clean_name = name.strip()
        effective_tier = max(int(tier), 2) if side_effect else int(tier)
        clean_args = dict(args) if args is not None else {}

        is_confirmed = confirmed is True
        if not is_confirmed and effective_tier >= 2 and self._confirm_fn is not None:
            is_confirmed = bool(self._confirm_fn(clean_name, effective_tier, clean_args))

        decision = decide(
            tool_name=f"job:{clean_name}", tier=effective_tier, group="jobs",
            args=clean_args, taint=taint, confirmed=is_confirmed,
        )
        if not decision.allowed:
            outcome = "confirmation_required" if decision.require_confirm else "denied"
            self._audit_job(clean_name, effective_tier, clean_args, "deny", decision.tainted, outcome, decision.reason)
            if decision.require_confirm:
                raise JobConfirmationRequiredError(decision.reason)
            raise ValueError(decision.reason)

        job_id = uuid.uuid4().hex[:12]
        entry = _JobEntry(
            job_id=job_id, name=clean_name, tier=effective_tier,
            side_effect=bool(side_effect), tainted=decision.tainted,
            created_at=time.time(), token=CancelToken(), done_event=threading.Event(),
        )
        with self._lock:
            if self._closed:
                raise RuntimeError("JobManager is shut down.")
            self._jobs[job_id] = entry
            self._executor.submit(self._run_entry, entry, fn, announce_message)
        return job_id

    def cancel(self, job_id: str) -> bool:
        """Request cooperative cancellation for ``job_id``."""
        with self._lock:
            entry = self._jobs.get(job_id)
            if entry is None or entry.status.value in _TERMINAL_STATUSES:
                return False
            entry.token.cancel()
            if entry.status == JobStatus.QUEUED:
                entry.status, entry.finished_at = JobStatus.CANCELLED, time.time()
                entry.error, entry.cancel_audited = "Cancelled before start.", True
                entry.done_event.set()
                self._audit_job(entry.name, entry.tier, {"job_id": entry.job_id}, "allow", entry.tainted, "cancelled", entry.error)
            return True

    def cancel_all(self) -> int:
        """Cancel all queued or running jobs and return the number signalled."""
        with self._lock:
            active_ids = [
                jid for jid, entry in self._jobs.items()
                if entry.status.value not in _TERMINAL_STATUSES
            ]
        return sum(1 for jid in active_ids if self.cancel(jid))

    def get(self, job_id: str) -> BackgroundJob | None:
        """Return an immutable snapshot of ``job_id``, or ``None`` if unknown."""
        with self._lock:
            entry = self._jobs.get(job_id)
            return entry.snapshot() if entry is not None else None

    def list_jobs(self, *, include_finished: bool = True) -> list[BackgroundJob]:
        """Return snapshots of session jobs ordered by creation time (newest first)."""
        with self._lock:
            entries = list(self._jobs.values())
        if not include_finished:
            entries = [e for e in entries if e.status.value not in _TERMINAL_STATUSES]
        entries.sort(key=lambda e: e.created_at, reverse=True)
        return [e.snapshot() for e in entries]

    def wait(self, job_id: str, timeout: float | None = None) -> BackgroundJob:
        """Block until ``job_id`` reaches a terminal state and return its snapshot."""
        with self._lock:
            entry = self._jobs.get(job_id)
        if entry is None:
            raise KeyError(f"Unknown job_id: {job_id!r}")
        if not entry.done_event.wait(timeout=timeout):
            raise TimeoutError(f"Timed out waiting for job {job_id!r}")
        return entry.snapshot()

    def shutdown(self, *, wait: bool = True, cancel_pending: bool = True) -> None:
        """Stop accepting new jobs and shut down the worker pool."""
        with self._lock:
            self._closed = True
        if cancel_pending:
            self.cancel_all()
        self._executor.shutdown(wait=wait)

    def _run_entry(
        self, entry: _JobEntry, fn: Callable[[CancelToken], Any], announce_message: str | None
    ) -> None:
        with self._lock:
            if entry.status == JobStatus.CANCELLED or entry.token.is_cancelled:
                if not entry.cancel_audited:
                    entry.status, entry.finished_at, entry.cancel_audited = JobStatus.CANCELLED, time.time(), True
                    self._audit_job(entry.name, entry.tier, {"job_id": entry.job_id}, "allow", entry.tainted, "cancelled")
                entry.done_event.set()
                return
            entry.status, entry.started_at = JobStatus.RUNNING, time.time()

        self._audit_job(entry.name, entry.tier, {"job_id": entry.job_id}, "allow", entry.tainted, "started")
        outcome, error_msg, result, final_status = "completed", None, None, JobStatus.COMPLETED

        try:
            result = fn(entry.token)
            if entry.token.is_cancelled:
                final_status, outcome = JobStatus.CANCELLED, "cancelled"
        except JobCancelledError as exc:
            final_status, outcome = JobStatus.CANCELLED, "cancelled"
            error_msg = str(exc) or "Cancelled"
        except Exception as exc:  # noqa: BLE001 - job failures must be captured per job
            final_status, outcome = JobStatus.FAILED, "failed"
            error_msg = f"{type(exc).__name__}: {exc}"

        with self._lock:
            entry.status, entry.finished_at, entry.result, entry.error = final_status, time.time(), result, error_msg
            if final_status == JobStatus.CANCELLED:
                entry.cancel_audited = True
            entry.done_event.set()
        self._audit_job(entry.name, entry.tier, {"job_id": entry.job_id}, "allow", entry.tainted, outcome, error_msg)
        if final_status == JobStatus.COMPLETED:
            self._announce_if_idle(announce_message or f"Background job {entry.name} completed.")

    def _announce_if_idle(self, message: str) -> None:
        if self._announce_fn is None:
            return
        if self._is_idle_fn is not None and not self._is_idle_fn():
            return
        try:
            self._announce_fn(message)
        except Exception:  # noqa: BLE001 - announcement failure must not fail job bookkeeping
            pass

    def _audit_job(
        self, name: str, tier: int, args: Mapping[str, Any] | None,
        decision: str, tainted: bool, outcome: str, error: str | None = None,
    ) -> None:
        if self._audit is not None:
            self._audit.record(
                tool_name=f"job:{name}", tier=tier, group_name="jobs",
                args=args, decision=decision, tainted=tainted, outcome=outcome, error=error,
            )
