"""What a generated Program-of-Thought snippet is allowed to touch.

This is a Python-level policy (restricted builtins + import allowlist), not
OS-level isolation (no container/seccomp/network-namespace). It stops a
program from importing os/socket/subprocess or calling open/eval, and bounds
runtime with a hard wall-clock timeout enforced from a separate process. It
is not a defense against a determined adversary with control over the model
weights — see FAILURE_MODES.md.
"""
from __future__ import annotations

import builtins as _builtins

ALLOWED_MODULES = {"pandas", "math", "decimal", "numpy"}

_SAFE_BUILTIN_NAMES = {
    "abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len",
    "list", "max", "min", "range", "round", "set", "sorted", "str", "sum",
    "tuple", "zip", "isinstance", "True", "False", "None",
    "ValueError", "TypeError", "KeyError", "IndexError", "ZeroDivisionError",
    "Exception", "ArithmeticError",
}


def _restricted_import(name: str, *args, **kwargs):
    root = name.split(".")[0]
    if root not in ALLOWED_MODULES:
        raise ImportError(f"Import of {name!r} is not permitted in the sandbox")
    return _builtins.__import__(name, *args, **kwargs)


def build_safe_globals(cells: dict) -> dict:
    safe_builtins = {name: getattr(_builtins, name) for name in _SAFE_BUILTIN_NAMES if hasattr(_builtins, name)}
    safe_builtins["__import__"] = _restricted_import
    return {"__builtins__": safe_builtins, "cells": cells}
