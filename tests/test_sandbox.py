"""Sandbox security tests — these must demonstrably hold, not just pass on
the happy path. Each test proves a specific restriction (no filesystem
writes, no network, hard timeout, import allowlist) actually blocks the
attempt rather than silently degrading.
"""
from __future__ import annotations

import time

from src.sandbox.executor import execute_program

CELLS = {"rev_2024": 391035000000.0, "rev_2023": 383285000000.0}


def test_basic_arithmetic_returns_correct_answer():
    code = "answer = cells['rev_2024'] - cells['rev_2023']"
    result = execute_program(code, CELLS)
    assert result.success
    assert result.answer == 391035000000.0 - 383285000000.0


def test_records_which_cells_were_accessed():
    code = "answer = cells['rev_2024'] / cells['rev_2023'] - 1"
    result = execute_program(code, CELLS)
    assert result.success
    assert result.accessed_cell_ids == {"rev_2024", "rev_2023"}


def test_unused_cells_are_not_recorded_as_accessed():
    code = "answer = cells['rev_2024']"
    result = execute_program(code, CELLS)
    assert result.success
    assert result.accessed_cell_ids == {"rev_2024"}


def test_disallowed_import_is_blocked():
    code = "import os\nanswer = 1"
    result = execute_program(code, CELLS)
    assert not result.success
    assert "ImportError" in result.error


def test_socket_network_access_is_blocked():
    code = "import socket\ns = socket.socket()\ns.connect(('example.com', 80))\nanswer = 1"
    result = execute_program(code, CELLS)
    assert not result.success
    assert "ImportError" in result.error  # socket isn't on the allowlist, blocked before any connection attempt


def test_filesystem_write_is_blocked():
    code = "open('/tmp/sandbox_escape_test.txt', 'w').write('pwned')\nanswer = 1"
    result = execute_program(code, CELLS)
    assert not result.success
    assert "NameError" in result.error  # open() is not in the restricted builtins


def test_allowed_imports_work():
    code = "import math\nanswer = math.sqrt(cells['rev_2024'])"
    result = execute_program(code, CELLS)
    assert result.success
    assert result.answer == 391035000000.0 ** 0.5


def test_infinite_loop_hits_hard_timeout():
    code = "while True:\n    pass"
    start = time.monotonic()
    result = execute_program(code, CELLS, timeout=2)
    elapsed = time.monotonic() - start
    assert result.timed_out
    assert not result.success
    assert elapsed < 5  # enforced, not just eventually killed by the OS


def test_runtime_error_in_program_is_caught_not_raised():
    code = "answer = cells['nonexistent_cell']"
    result = execute_program(code, CELLS)
    assert not result.success
    assert "KeyError" in result.error
