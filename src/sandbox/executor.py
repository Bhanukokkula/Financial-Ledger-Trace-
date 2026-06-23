"""Run a generated Program-of-Thought snippet in a restricted subprocess.

Isolation: separate process (so a runaway/crashing program can't take down
the caller or leak state), hard wall-clock timeout, restricted builtins/import
allowlist (see policy.py), and the cells dict tracks which keys the program
actually read so a verifier can check whether the right cells were used.
"""
from __future__ import annotations

import contextlib
import io
import multiprocessing as mp
from dataclasses import dataclass

from src.sandbox.policy import build_safe_globals

DEFAULT_TIMEOUT_SECONDS = 5


class _TrackingDict(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.accessed: set[str] = set()

    def __getitem__(self, key):
        self.accessed.add(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self.accessed.add(key)
        return super().get(key, default)


@dataclass(frozen=True)
class SandboxResult:
    success: bool
    answer: float | None
    accessed_cell_ids: frozenset[str]
    error: str | None
    timed_out: bool = False


def _worker(code: str, cells: dict, conn) -> None:
    tracking = _TrackingDict(cells)
    safe_globals = build_safe_globals(tracking)
    stdout_buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout_buffer):
            exec(code, safe_globals)
        answer = safe_globals.get("answer")
        try:
            answer = float(answer) if answer is not None else None
        except (TypeError, ValueError):
            pass  # leave non-numeric answer as-is; caller/verifier will reject it
        conn.send({"success": True, "answer": answer, "accessed": set(tracking.accessed), "error": None})
    except Exception as exc:  # noqa: BLE001 - any failure in untrusted code must be caught
        conn.send({"success": False, "answer": None, "accessed": set(tracking.accessed), "error": f"{type(exc).__name__}: {exc}"})
    finally:
        conn.close()


def execute_program(code: str, cells: dict[str, float], timeout: int = DEFAULT_TIMEOUT_SECONDS) -> SandboxResult:
    # "fork" (not "spawn"): spawn re-imports the parent's __main__ module in the child
    # before our code ever runs, which re-triggers every heavy import (torch,
    # sentence-transformers, faiss) reachable from the entry script's module-level
    # imports and alone can exceed the timeout. fork copies already-loaded memory
    # instead, so the timeout actually measures the untrusted code, not import time.
    ctx = mp.get_context("fork")
    parent_conn, child_conn = ctx.Pipe()
    process = ctx.Process(target=_worker, args=(code, cells, child_conn))
    process.start()
    process.join(timeout)

    if process.is_alive():
        process.terminate()
        process.join()
        return SandboxResult(success=False, answer=None, accessed_cell_ids=frozenset(), error="timed out", timed_out=True)

    if parent_conn.poll():
        payload = parent_conn.recv()
        return SandboxResult(
            success=payload["success"],
            answer=payload["answer"],
            accessed_cell_ids=frozenset(payload["accessed"]),
            error=payload["error"],
        )

    return SandboxResult(success=False, answer=None, accessed_cell_ids=frozenset(), error="no result from sandbox process")
