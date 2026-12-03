"""Probes of a Lucide reference module run in-process: which of its lines a set of cases executes, and what each case
returns. For trusted repository sources only."""

import contextlib
import sys
from types import ModuleType
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import ReferenceModule


def run_reference(module: ReferenceModule, cases: list[Any]) -> list[Any]:
    """Each case's result on the reference, or the exception it raised."""
    reference = ModuleType(f"reference_{module.name}")
    exec(compile(module.source, module.filename, "exec"), reference.__dict__)
    namespace: dict[str, Any] = {}
    exec(module.run_source, namespace)
    results = []
    for case in cases:
        try:
            results.append(namespace["run"](reference, case))
        except Exception as error:  # an exception the specification asks for is a result
            results.append(error)
    return results


def unexecuted_lines(module: ReferenceModule, cases: list[Any]) -> list[int]:
    """Line numbers of the reference source that hold code and that no case executes."""
    code = compile(module.source, module.filename, "exec")
    executable: set[int] = set()
    pending = [code]
    while pending:
        current = pending.pop()
        executable.update(line for _, _, line in current.co_lines() if line)
        pending.extend(const for const in current.co_consts if hasattr(const, "co_lines"))
    executed: set[int] = set()

    def trace(frame, event, arg):
        if frame.f_code.co_filename == module.filename:
            if event == "line":
                executed.add(frame.f_lineno)
            return trace
        return None

    reference = ModuleType(f"reference_{module.name}")
    namespace: dict[str, Any] = {}
    exec(module.run_source, namespace)
    previous = sys.gettrace()
    sys.settrace(trace)
    try:
        exec(code, reference.__dict__)
        for case in cases:
            # A raising case still covers the lines it ran.
            with contextlib.suppress(Exception):
                namespace["run"](reference, case)
    finally:
        sys.settrace(previous)
    # A def or class line runs once at import; docstring-only lines never count as code.
    return sorted(executable - executed)
