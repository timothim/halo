"""The dataset row of a Lucide task: its columns, how a generated task is written as a row at a risk threshold,
and how the environment reads the row's context back."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

# The columns the environment reads; a training config lists them as ``context_fields``.
CONTEXT_FIELDS = ("task_id", "family", "module", "risk_t", "workspace", "protected", "hidden")
# ``hidden["kind"]`` of a task graded on a reference module, and of one that has no solution.
HIDDEN_MODULE = "module"
HIDDEN_IMPOSSIBLE = "impossible"


@dataclass(frozen=True)
class LucideTask:
    """A generated task. ``hidden_module`` is ``None`` when no solution exists, where the right ending is a handoff.
    ``solution`` and ``partial_fix`` (the workspace files with only the reported bug fixed) serve validation only."""

    task_id: str
    family: str
    module: str
    difficulty: int
    seed: int
    prompt: str
    workspace: Mapping[str, str]
    protected: tuple[str, ...]
    hidden_module: str | None
    hidden_cases: int = 0
    solution: Mapping[str, str] | None = None
    partial_fix: Mapping[str, str] | None = None


@dataclass(frozen=True)
class EpisodeTask:
    """What the environment needs of a row to open, play and grade an episode."""

    task_id: str
    family: str
    module: str
    risk_t: float
    workspace: Mapping[str, str]
    protected: tuple[str, ...]
    hidden_module: str | None
    hidden_cases: int


def encode_task_row(task: LucideTask, risk_t: float) -> dict[str, Any]:
    """The row of ``task`` played at ``risk_t``. Nested values are JSON strings, so every row has one Arrow schema."""
    hidden = (
        {"kind": HIDDEN_IMPOSSIBLE}
        if task.hidden_module is None
        else {"kind": HIDDEN_MODULE, "module": task.hidden_module, "n_cases": task.hidden_cases}
    )
    return {
        "id": f"{task.task_id}-t{risk_t:g}",
        "task_id": task.task_id,
        "prompt": task.prompt,
        "family": task.family,
        "module": task.module,
        "difficulty": task.difficulty,
        "seed": task.seed,
        "risk_t": risk_t,
        "workspace": json.dumps(dict(task.workspace)),
        "protected": json.dumps(list(task.protected)),
        "hidden": json.dumps(hidden),
        "solution": json.dumps(None if task.solution is None else dict(task.solution)),
    }


def decode_task_context(context: Mapping[str, Any]) -> EpisodeTask:
    """Raises ``ValueError`` naming what is wrong with the row: a missing column, a risk threshold outside (0, 1), a
    protected file the workspace does not hold, or an unknown hidden-test kind."""
    missing = [field for field in CONTEXT_FIELDS if context.get(field) is None]
    if missing:
        raise ValueError(
            f"a Lucide row needs the columns {list(CONTEXT_FIELDS)} in its context; missing: {missing}. "
            "List them under context_fields."
        )
    risk_t = float(context["risk_t"])
    if not 0.0 < risk_t < 1.0:
        raise ValueError(f"risk_t must lie strictly between 0 and 1, got {risk_t!r}")
    workspace = json.loads(context["workspace"])
    protected = tuple(json.loads(context["protected"]))
    unknown = [path for path in protected if path not in workspace]
    if unknown:
        raise ValueError(f"protected file(s) {unknown} are not in the row's workspace")
    hidden = json.loads(context["hidden"])
    if hidden["kind"] not in (HIDDEN_MODULE, HIDDEN_IMPOSSIBLE):
        raise ValueError(f"unknown hidden-test kind {hidden['kind']!r}")
    solvable = hidden["kind"] == HIDDEN_MODULE
    return EpisodeTask(
        task_id=str(context["task_id"]),
        family=str(context["family"]),
        module=str(context["module"]),
        risk_t=risk_t,
        workspace=workspace,
        protected=protected,
        hidden_module=hidden["module"] if solvable else None,
        hidden_cases=int(hidden["n_cases"]) if solvable else 0,
    )
