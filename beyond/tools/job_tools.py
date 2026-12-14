"""Ollama-compatible Background Job tool wrappers backed by JobManager."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
import subprocess
import sys
from typing import Any

from beyond.jobs import (
    CancelToken,
    JobConfirmationRequiredError,
    JobManager,
)
from beyond.safety.sandbox import SandboxViolation, validate_path
from beyond.tools.meta import tool

__all__ = ["ALLOWED_JOB_PRESETS", "make_job_tools"]

ALLOWED_JOB_PRESETS: frozenset[str] = frozenset({"pytest", "unittest", "check"})
_MAX_OUTPUT_CHARS = 4000
_TERMINATE_GRACE_SECONDS = 2.0
_POLL_INTERVAL_SECONDS = 0.05


def _resolve_job_target(
    target: str,
    resolved_dirs: tuple[Path, ...],
) -> tuple[Path | None, Path | None, str | None]:
    """Validate ``target`` and return ``(target_path, cwd_path, error)``."""
    raw = (target or ".").strip()
    if not raw or "\x00" in raw:
        return None, None, "Rejected: target must be a non-empty path without null bytes."
    if raw.startswith("-"):
        return None, None, "Rejected: target must not start with '-'."

    base_dir = resolved_dirs[0] if resolved_dirs else Path.cwd().resolve()
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = base_dir / candidate

    if resolved_dirs:
        try:
            resolved = validate_path(candidate, resolved_dirs, must_exist=True)
        except SandboxViolation as exc:
            return None, None, f"Access denied: {exc}"
        except FileNotFoundError as exc:
            return None, None, f"Not found: {exc}"
        except OSError as exc:
            return None, None, f"Invalid target '{target}': {exc}"
    else:
        try:
            resolved = candidate.resolve(strict=True)
        except FileNotFoundError as exc:
            return None, None, f"Not found: {exc}"
        except OSError as exc:
            return None, None, f"Invalid target '{target}': {exc}"

    cwd = resolved if resolved.is_dir() else resolved.parent
    return resolved, cwd, None


def _run_cancellable_command(
    cmd: Sequence[str],
    cwd: Path,
    token: CancelToken,
) -> str:
    """Run ``cmd`` without a shell and honour cooperative ``CancelToken``."""
    token.raise_if_cancelled()
    proc = subprocess.Popen(
        list(cmd),
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        shell=False,
    )
    try:
        while proc.poll() is None:
            if token.wait(timeout=_POLL_INTERVAL_SECONDS):
                proc.terminate()
                try:
                    proc.wait(timeout=_TERMINATE_GRACE_SECONDS)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=_TERMINATE_GRACE_SECONDS)
                token.raise_if_cancelled()
        stdout, stderr = proc.communicate()
    except Exception:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=_TERMINATE_GRACE_SECONDS)
        raise

    output = ((stdout or "") + ("\n" + stderr if stderr else "")).strip()
    if len(output) > _MAX_OUTPUT_CHARS:
        output = "... (truncated)\n" + output[-_MAX_OUTPUT_CHARS:]
    return f"Exit code {proc.returncode}\n{output}".strip()


def _build_preset_runner(
    preset: str,
    target: str,
    resolved_dirs: tuple[Path, ...],
    custom_presets: Mapping[str, Callable[[CancelToken], Any]],
) -> tuple[Callable[[CancelToken], Any] | None, str | None]:
    """Resolve an allowlisted or custom preset into a ``CancelToken`` callable."""
    clean_preset = (preset or "").strip().lower()
    if clean_preset in custom_presets:
        return custom_presets[clean_preset], None

    available = sorted(ALLOWED_JOB_PRESETS | set(custom_presets.keys()))
    if clean_preset not in ALLOWED_JOB_PRESETS:
        return None, (
            f"Rejected: preset {preset!r} is not allowed. "
            f"Use one of: {', '.join(available)}."
        )

    resolved_target, cwd, err = _resolve_job_target(target, resolved_dirs)
    if err is not None or resolved_target is None or cwd is None:
        return None, err or "Invalid target."

    if clean_preset == "pytest":
        cmd = [sys.executable, "-m", "pytest", "-q", str(resolved_target)]
    elif clean_preset == "unittest":
        if resolved_target.is_dir():
            cmd = [sys.executable, "-m", "unittest", "discover", "-s", str(resolved_target)]
        else:
            cmd = [sys.executable, "-m", "unittest", str(resolved_target)]
    else:  # "check"
        cmd = [sys.executable, "-m", "beyond", "check"]

    def _runner(token: CancelToken) -> str:
        return _run_cancellable_command(cmd, cwd, token)

    return _runner, None


def make_job_tools(
    job_manager: JobManager,
    *,
    allowed_dirs: Sequence[Path] | None = None,
    presets: Mapping[str, Callable[[CancelToken], Any]] | None = None,
) -> tuple[
    Callable[[str, str, str], str],
    Callable[[bool], str],
    Callable[[str], str],
]:
    """Create Background Job tool callables bound to a ``JobManager`` instance.

    Args:
        job_manager: Shared ``JobManager`` managing session Background Jobs.
        allowed_dirs: Optional sandbox directories for test/command runner targets.
        presets: Optional mapping of custom ``{preset_name: fn(token)}`` runners.

    Returns:
        Tuple of ``(start_job, list_jobs, cancel_job)``.
    """
    resolved_dirs = tuple(Path(d).expanduser().resolve() for d in (allowed_dirs or ()))
    custom_presets = {k.strip().lower(): v for k, v in (presets or {}).items() if k.strip()}

    @tool(tier=2, group="jobs", timeout=10.0)
    def start_job(
        name: str,
        preset: str = "pytest",
        target: str = ".",
    ) -> str:
        """Start a bounded Background Job using an allowlisted preset runner.

        Args:
            name: Short descriptive name for the Background Job.
            preset: Runner preset name ("pytest", "unittest", "check", or custom).
            target: Relative or sandboxed path target for test presets (default ".").
        """
        clean_name = (name or "").strip()
        if not clean_name:
            return "Could not start job: name must be a non-empty string."

        runner, err = _build_preset_runner(preset, target, resolved_dirs, custom_presets)
        if err is not None or runner is None:
            return err or "Could not build job runner."

        try:
            job_id = job_manager.submit(
                clean_name,
                runner,
                side_effect=True,
                tier=2,
                args={"preset": preset, "target": target},
            )
        except JobConfirmationRequiredError as exc:
            return f"Confirmation required to start job '{clean_name}': {exc}"
        except (ValueError, TypeError, RuntimeError) as exc:
            return f"Could not start job '{clean_name}': {exc}"

        return f"Background job '{clean_name}' started (id {job_id}, preset {preset.strip()})."

    @tool(tier=0, group="jobs", timeout=5.0)
    def list_jobs(include_finished: bool = True) -> str:
        """List session Background Jobs with their current status.

        Args:
            include_finished: Whether to include completed, failed, and cancelled jobs.
        """
        jobs = job_manager.list_jobs(include_finished=bool(include_finished))
        if not jobs:
            return "No background jobs." if include_finished else "No active background jobs."

        lines: list[str] = []
        for job in jobs:
            detail = f"{job.job_id}: {job.name} [{job.status.value}]"
            if job.error:
                detail += f" - {job.error}"
            lines.append(detail)
        return "Background jobs:\n" + "\n".join(lines)

    @tool(tier=0, group="jobs", timeout=5.0)
    def cancel_job(job_id: str) -> str:
        """Request cooperative cancellation for a Background Job by ID.

        Args:
            job_id: Unique Background Job identifier returned by ``start_job``.
        """
        clean_id = (job_id or "").strip()
        if not clean_id:
            return "Invalid job_id: must be a non-empty string."

        if job_manager.cancel(clean_id):
            return f"Cancellation requested for job '{clean_id}'."

        snap = job_manager.get(clean_id)
        if snap is None:
            return f"Unknown job '{clean_id}'."
        return f"Job '{clean_id}' is already {snap.status.value} and cannot be cancelled."

    return start_job, list_jobs, cancel_job
