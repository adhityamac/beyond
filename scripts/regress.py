"""Combined regression runner for Beyond: checks, doctor, and Ollama smoke test."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_TIMEOUT_SECONDS = 8.0
DEFAULT_CHAT_MODEL = "qwen3:8b"
DEFAULT_EMBED_MODEL = "nomic-embed-text"

RunCommandFn = Callable[[list[str]], int]
ClientFactoryFn = Callable[[float], Any]


def _default_run_command(cmd: list[str]) -> int:
    """Run a command from the repository root without a shell."""
    proc = subprocess.run(cmd, cwd=REPO_ROOT, shell=False, check=False)
    return int(proc.returncode)


def _default_client_factory(timeout: float) -> Any:
    """Create a bounded-timeout Ollama client."""
    import ollama

    return ollama.Client(timeout=timeout)


def _load_models() -> tuple[str, str]:
    """Load configured chat and embed model names, with safe defaults."""
    try:
        from beyond.config import load_config

        cfg = load_config()
        chat_model = str(getattr(cfg, "model", "") or DEFAULT_CHAT_MODEL)
        embed_model = str(getattr(cfg, "embed_model", "") or DEFAULT_EMBED_MODEL)
        return chat_model, embed_model
    except Exception:
        return DEFAULT_CHAT_MODEL, DEFAULT_EMBED_MODEL


def _call_with_timeout(fn: Callable[[], Any], timeout: float, label: str) -> Any:
    """Execute a callable in a worker thread with a strict timeout."""
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn)
    try:
        return future.result(timeout=timeout)
    except FuturesTimeoutError as exc:
        raise TimeoutError(f"{label} timed out after {timeout:.1f}s") from exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def _extract_embeddings(response: Any) -> list[Any]:
    """Extract embedding vectors from an Ollama embed response."""
    if isinstance(response, dict):
        vectors = response.get("embeddings")
    else:
        vectors = getattr(response, "embeddings", None)
    return list(vectors) if vectors is not None else []


def _extract_chat_content(response: Any) -> str:
    """Extract assistant text from an Ollama chat response."""
    if isinstance(response, dict):
        message = response.get("message") or {}
        content = message.get("content", "") if isinstance(message, dict) else ""
    else:
        message = getattr(response, "message", None)
        content = getattr(message, "content", "") if message is not None else ""
    return str(content or "").strip()


def run_ollama_smoke(
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    client_factory: ClientFactoryFn = _default_client_factory,
    chat_model: str | None = None,
    embed_model: str | None = None,
) -> tuple[bool, str]:
    """Run bounded-timeout Ollama embed and chat smoke checks."""
    default_chat, default_embed = _load_models()
    chat_name = chat_model or default_chat
    embed_name = embed_model or default_embed

    try:
        client = client_factory(timeout)
        embed_resp = _call_with_timeout(
            lambda: client.embed(
                model=embed_name,
                input="beyond regression smoke check",
                options={"num_gpu": 0},
            ),
            timeout=timeout,
            label=f"Ollama embed ({embed_name})",
        )
        vectors = _extract_embeddings(embed_resp)
        if not vectors or not vectors[0]:
            return False, f"[FAIL] Ollama embed ({embed_name}) returned empty embeddings"

        chat_resp = _call_with_timeout(
            lambda: client.chat(
                model=chat_name,
                messages=[{"role": "user", "content": "Reply with OK."}],
                options={"num_predict": 8},
            ),
            timeout=timeout,
            label=f"Ollama chat ({chat_name})",
        )
        reply = _extract_chat_content(chat_resp)
        if not reply:
            return False, f"[FAIL] Ollama chat ({chat_name}) returned empty response"

        return (
            True,
            f"[PASS] Ollama smoke (embed={embed_name} dim={len(vectors[0])}, chat={chat_name})",
        )
    except Exception as exc:
        return False, f"[FAIL] Ollama smoke check failed: {exc}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the regression runner."""
    parser = argparse.ArgumentParser(
        prog="regress.py",
        description="Run Beyond tests, doctor diagnostics, and live Ollama smoke checks.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip live Ollama smoke check and run quick doctor diagnostics.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"Timeout in seconds per Ollama smoke call (default: {DEFAULT_TIMEOUT_SECONDS}).",
    )
    return parser.parse_args(argv)


def run_regression(
    *,
    offline: bool = False,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    python_exe: str | None = None,
    run_cmd: RunCommandFn = _default_run_command,
    client_factory: ClientFactoryFn = _default_client_factory,
) -> int:
    """Execute the full regression sequence and return an exit code."""
    if timeout <= 0:
        print(f"[FAIL] --timeout must be positive, got {timeout}", file=sys.stderr)
        return 2

    exe = python_exe or sys.executable

    print("[1/3] Running beyond check...")
    check_rc = run_cmd([exe, "-m", "beyond", "check"])
    if check_rc != 0:
        print(f"[FAIL] beyond check exited with code {check_rc}", file=sys.stderr)
        return check_rc

    print("[2/3] Running beyond doctor...")
    doctor_cmd = (
        [exe, "-m", "beyond", "--doctor", "--quick"]
        if offline
        else [exe, "-m", "beyond", "doctor"]
    )
    doctor_rc = run_cmd(doctor_cmd)
    if doctor_rc != 0:
        print(f"[FAIL] beyond doctor exited with code {doctor_rc}", file=sys.stderr)
        return doctor_rc

    if offline:
        print("[3/3] [SKIP] Live Ollama smoke check skipped (--offline)")
        return 0

    print(f"[3/3] Running live Ollama smoke check (timeout={timeout:.1f}s)...")
    ok, msg = run_ollama_smoke(timeout=timeout, client_factory=client_factory)
    stream = sys.stdout if ok else sys.stderr
    print(msg, file=stream)
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for scripts/regress.py."""
    args = parse_args(argv)
    return run_regression(offline=args.offline, timeout=args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
