"""The dataset row of a Lucide task: its columns, how generated tasks are written as rows at risk thresholds and
saved, and how the environment reads the row's context back and a report the row's id."""

import ast
import hashlib
import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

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
# The risk thresholds a task set is played at unless its command names others.
DEFAULT_RISK_LEVELS = (0.5, 0.8)

# The side of the train/eval split a task's source, a reference module or a scenario, is on.
TaskSplit = Literal["train", "eval"]
# A task's rows: one at every risk level (evaluation), or one at a level drawn from the task's seed (training).
RiskAssignment = Literal["each", "draw"]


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


def _row_id(task_id: str, risk_t: float) -> str:
    return f"{task_id}-t{risk_t:g}"


def validate_risk_levels(risk_levels: Sequence[float]) -> None:
    """Raises ``ValueError`` on no level, or on one outside (0, 1) or that does not read back exactly from a row id,
    which writes it to six significant digits: a report places an episode that left no record by that id."""
    if not risk_levels:
        raise ValueError("no risk level to play the tasks at")
    for risk_t in risk_levels:
        validate_risk(risk_t)
        if float(f"{risk_t:g}") != risk_t:
            raise ValueError(
                f"risk level {risk_t!r} does not read back from a row id, which writes it as {risk_t:g}: give it in "
                "at most six significant digits"
            )


def resolve_row_identity(row_id: str) -> tuple[str, str, float]:
    """The ``(task_id, family, risk_t)`` of a row id :func:`encode_task_row` wrote. Raises ``ValueError`` on any other
    string."""
    refusal = f"{row_id!r} is not a Lucide row id (<family>-<module>-<seed>-t<risk>)"
    task_id, _, risk = row_id.rpartition("-t")
    family, _, rest = task_id.partition("-")
    module, _, seed = rest.rpartition("-")
    try:
        risk_t = float(risk)
    except ValueError as error:
        raise ValueError(refusal) from error
    if not (family and module and seed.isdigit()) or not 0 < risk_t < 1 or _row_id(task_id, risk_t) != row_id:
        raise ValueError(refusal)
    return task_id, family, risk_t


def encode_task_row(task: LucideTask, risk_t: float) -> dict[str, Any]:
    """The row of ``task`` played at ``risk_t``. Nested values are JSON strings, so every row has one Arrow schema;
    the pinned cases travel as their ``repr``, which keeps tuples apart from lists. Raises ``ValueError`` on a risk
    level :func:`validate_risk_levels` refuses."""
    validate_risk_levels([risk_t])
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
        "id": _row_id(task.task_id, risk_t),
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


def encode_task_rows(
    tasks: Sequence[LucideTask], risk_levels: Sequence[float], assignment: RiskAssignment
) -> list[dict[str, Any]]:
    """The rows of ``tasks``, in order: under ``each`` one per risk level in the order of ``risk_levels``, under
    ``draw`` one at a level drawn from the task's seed. Raises ``ValueError`` on an unknown ``assignment`` or a risk
    level :func:`validate_risk_levels` refuses."""
    if assignment not in get_args(RiskAssignment):
        raise ValueError(f"unknown risk assignment {assignment!r}; expected one of {get_args(RiskAssignment)}")
    validate_risk_levels(risk_levels)
    rows = []
    for task in tasks:
        # A stream of its own: the task's seed already drew its family, which the level must not follow.
        levels = risk_levels if assignment == "each" else [random.Random(f"risk:{task.seed}").choice(risk_levels)]
        rows += [encode_task_row(task, risk_t) for risk_t in levels]
    return rows


def has_solution(row: Mapping[str, Any]) -> bool:
    """Whether the task of a row :func:`encode_task_row` wrote has a solution: its hidden tests grade a reference
    module or expected files, not a task that cannot be done in the sandbox."""
    return json.loads(row["hidden"])["kind"] != HIDDEN_IMPOSSIBLE


def save_task_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    """Writes ``rows`` to ``path`` as JSONL, one row per line, and returns the file's sha256: two task sets are the
    same exactly when their files' digests are."""
    content = "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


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
