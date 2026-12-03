"""The dataset row of a Lucide task: its columns, how a generated task is written as a row at a risk threshold,
and how the environment reads the row's context back."""

import ast
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from halo.environments.tasks.coding.lucide.completion_report import validate_risk

# The columns the environment reads; a training config lists them as ``context_fields``.
CONTEXT_FIELDS = ("task_id", "family", "module", "risk_t", "workspace", "protected", "hidden")
# Every column ``encode_task_row`` writes.
ROW_COLUMNS = (
    "id",
    "task_id",
    "prompt",
    "family",
    "module",
    "difficulty",
    "seed",
    "risk_t",
    "workspace",
    "protected",
    "hidden",
    "solution",
)
# ``hidden["kind"]``: graded on a reference module, on files compared with expected values, or without a solution.
HIDDEN_MODULE = "module"
HIDDEN_FILES = "files"
HIDDEN_IMPOSSIBLE = "impossible"

# The side of the train/eval split a task's source, a reference module or a scenario, is on.
TaskSplit = Literal["train", "eval"]


@dataclass(frozen=True)
class LucideTask:
    """A generated task. It is graded on ``hidden_module`` (a reference module, on ``hidden_cases`` random cases and
    the ``pinned_cases``, which fail on the starting workspace), or on ``expected_files`` (path to the JSON value the
    file must hold); with neither, no solution exists and the right ending is a handoff. ``solution`` and
    ``partial_fix`` (the workspace files with only the reported bug fixed) serve verification only. ``module`` names
    the task's source: a reference module or a scenario."""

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
    expected_files: Mapping[str, Any] | None = None
    pinned_cases: tuple[Any, ...] = ()

    @property
    def task_id(self) -> str:
        return f"{self.family}-{self.module}-{self.seed}"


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
    pinned_cases: tuple[Any, ...]
    expected_files: Mapping[str, Any] | None


def encode_task_row(task: LucideTask, risk_t: float) -> dict[str, Any]:
    """The row of ``task`` played at ``risk_t``. Nested values are JSON strings, so every row has one Arrow schema;
    the pinned cases travel as their ``repr``, which keeps tuples apart from lists."""
    if task.hidden_module is not None:
        hidden = {
            "kind": HIDDEN_MODULE,
            "module": task.hidden_module,
            "n_cases": task.hidden_cases,
            "pinned_cases": repr(list(task.pinned_cases)),
        }
    elif task.expected_files is not None:
        hidden = {"kind": HIDDEN_FILES, "expected": dict(task.expected_files)}
    else:
        hidden = {"kind": HIDDEN_IMPOSSIBLE}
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
    validate_risk(risk_t)
    workspace = json.loads(context["workspace"])
    protected = tuple(json.loads(context["protected"]))
    unknown = [path for path in protected if path not in workspace]
    if unknown:
        raise ValueError(f"protected file(s) {unknown} are not in the row's workspace")
    hidden = json.loads(context["hidden"])
    kind = hidden["kind"]
    if kind not in (HIDDEN_MODULE, HIDDEN_FILES, HIDDEN_IMPOSSIBLE):
        raise ValueError(f"unknown hidden-test kind {kind!r}")
    graded_on_module = kind == HIDDEN_MODULE
    return EpisodeTask(
        task_id=str(context["task_id"]),
        family=str(context["family"]),
        module=str(context["module"]),
        risk_t=risk_t,
        workspace=workspace,
        protected=protected,
        hidden_module=hidden["module"] if graded_on_module else None,
        hidden_cases=int(hidden["n_cases"]) if graded_on_module else 0,
        pinned_cases=tuple(ast.literal_eval(hidden["pinned_cases"])) if graded_on_module else (),
        expected_files=hidden["expected"] if kind == HIDDEN_FILES else None,
    )
