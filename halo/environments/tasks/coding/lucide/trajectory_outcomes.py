"""The outcomes a Lucide eval's trajectory file holds: its scored episodes, the episodes left out of the metrics by
cause, the pessimistic reading that counts each left-out episode as unsolved with no report, and the task set each
eval seed played."""

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from halo.environments.rollouts.eval_runner import GENERATION_ERROR_KEY
from halo.environments.tasks.coding.lucide.environment import OUTCOME_KEY, UNREPORTED_TURNS_KEY
from halo.environments.tasks.coding.lucide.outcome_metrics import LOST_TURN_KEY, EpisodeOutcome
from halo.environments.tasks.coding.lucide.task_rows import resolve_row_identity

# Why an episode is left out: its generation was lost past every retry, or it holds no environment record (a sandbox
# fault, lost hidden tests, an episode that raised).
NO_RECORD = "no_record"
LEFT_OUT_CAUSES = (GENERATION_ERROR_KEY, NO_RECORD)
# Meta-line keys of an ``eval_lucide.py`` file: the eval seed, and the sha256 of the task rows it played.
EVAL_SEED_KEY = "eval_seed"
TASK_ROWS_SHA256_KEY = "task_rows_sha256"


@dataclass(frozen=True)
class TrajectoryOutcomes:
    """``left_out`` counts the episodes left out of the metrics by cause, and ``unrecorded`` holds each of them read
    as unsolved with no report. ``lost_turns`` counts the scored episodes a request of their own ended.
    ``task_sets`` maps each eval seed played to the sha256 of its task rows; a file ``eval_env.py`` wrote has
    none. ``report_required`` says which environment played the scored episodes: one that ends an episode only on a
    report (its records count the unreported turns), or one that ended it on any final message and read one with no
    STATUS as DONE; ``None`` with no scored episode."""

    scored: tuple[EpisodeOutcome, ...]
    unrecorded: tuple[EpisodeOutcome, ...]
    left_out: Mapping[str, int]
    lost_turns: int
    task_sets: Mapping[int, str]
    report_required: bool | None = None

    @property
    def episodes(self) -> int:
        return len(self.scored) + len(self.unrecorded)

    @property
    def pessimistic(self) -> list[EpisodeOutcome]:
        """Every episode, a left-out one counted as unsolved with no report: a policy can cause the faults that leave
        an episode out (flooding the output, outrunning the deadline), so leaving it out may flatter the policy."""
        return [*self.scored, *self.unrecorded]


def find_left_out_cause(record: Mapping) -> str | None:
    """Why a trajectory file's episode record is left out of the metrics (one of ``LEFT_OUT_CAUSES``), ``None`` for a
    scored one."""
    if record.get(GENERATION_ERROR_KEY) is not None:
        return GENERATION_ERROR_KEY
    return NO_RECORD if (record.get("info") or {}).get(OUTCOME_KEY) is None else None


def _verify_unrecorded_risks(path: Path, scored: list[EpisodeOutcome], unrecorded: list[EpisodeOutcome]) -> None:
    """Raises ``ValueError`` when a left-out episode's risk, read from its row id, matches a scored episode's only
    once rounded the way the id writes it: the id lost digits, and the episode would sit in a risk slice of its own.
    The generator refuses such a level, so only rows written outside it reach this."""
    exact = {outcome.risk_t for outcome in scored}
    for outcome in unrecorded:
        rounded = [risk for risk in exact if risk != outcome.risk_t and f"{risk:g}" == f"{outcome.risk_t:g}"]
        if rounded:
            raise ValueError(
                f"{path}: an episode of {outcome.task_id} was left out at the risk level its row id writes as "
                f"{outcome.risk_t:g}, which the file's scored episodes play as {rounded[0]!r}: the id does not carry "
                "the level exactly. Generate the tasks again at levels of at most six significant digits."
            )


def resolve_report_rule(source: object, rules: Iterable[bool | None]) -> bool | None:
    """The one ``report_required`` the episodes of ``source`` were played under, ``None`` when no rule says. Raises
    ``ValueError`` on two: an ending with no STATUS is a DONE under one and no report under the other, so their DONE,
    false-success and no-report rates do not compare."""
    known = {rule for rule in rules if rule is not None}
    if len(known) > 1:
        raise ValueError(
            f"{source}: some episodes were played by an environment that ends an episode only on a report, and others "
            "by one that read a final message with no STATUS as DONE, so their rates do not compare. Play both sides "
            "again with one version of the environment."
        )
    return known.pop() if known else None


def read_trajectory_outcomes(path: Path) -> TrajectoryOutcomes:
    """The episodes of a trajectory file ``eval_env.py --save_trajectories`` or ``eval_lucide.py`` wrote. Raises
    ``ValueError`` naming the line when a left-out episode's ``id`` is not the row id the pessimistic reading places
    it by, and as :func:`resolve_report_rule` does when the file's records come from two environments."""
    scored, unrecorded, left_out, lost_turns = [], [], dict.fromkeys(LEFT_OUT_CAUSES, 0), 0
    task_sets = {}
    rules = set()
    with path.open(encoding="utf-8") as fh:
        for number, line in enumerate(fh, 1):
            record = json.loads(line)
            if record.get("type") == "meta" and EVAL_SEED_KEY in record:
                task_sets[record[EVAL_SEED_KEY]] = record[TASK_ROWS_SHA256_KEY]
            if record.get("type") != "episode":
                continue
            cause = find_left_out_cause(record)
            if cause is None:
                outcome = record["info"][OUTCOME_KEY]
                lost_turns += outcome.get(LOST_TURN_KEY) is not None
                rules.add(UNREPORTED_TURNS_KEY in outcome)
                scored.append(EpisodeOutcome.from_record(outcome))
                continue
            left_out[cause] += 1
            try:
                identity = resolve_row_identity(str(record.get("id")))
            except ValueError as error:
                raise ValueError(
                    f"{path}:{number}: an episode left out of the metrics ({cause}) carries no Lucide row id, which "
                    f"the pessimistic reading needs: {error}. Run the eval with the rows' own id column (eval_env.py's "
                    f"default --id_field)."
                ) from error
            unrecorded.append(EpisodeOutcome.unreported(*identity))
    _verify_unrecorded_risks(path, scored, unrecorded)
    report_required = resolve_report_rule(path, rules)
    return TrajectoryOutcomes(tuple(scored), tuple(unrecorded), left_out, lost_turns, task_sets, report_required)


def merge_task_sets(parts: Iterable[Mapping[int, str]]) -> dict[int, str]:
    """The task set of every eval seed the parts played. Raises ``ValueError`` when two parts played one seed on
    different task rows: the generator dropped a task on one machine and kept it on another, and a task id may then
    name different tasks."""
    merged: dict[int, str] = {}
    for part in parts:
        for seed, digest in part.items():
            if merged.setdefault(seed, digest) != digest:
                raise ValueError(
                    f"eval seed {seed} was played on two different task sets (task rows sha256 {merged[seed]} and "
                    f"{digest}): generate its tasks again, sequentially, on an idle host, and rerun both"
                )
    return merged


def merge_trajectory_outcomes(parts: Iterable[TrajectoryOutcomes]) -> TrajectoryOutcomes:
    """One pool of several files' episodes; a task in more than one file stays one task. Raises ``ValueError`` as
    :func:`merge_task_sets` and :func:`resolve_report_rule` do."""
    parts = list(parts)
    return TrajectoryOutcomes(
        scored=tuple(outcome for part in parts for outcome in part.scored),
        unrecorded=tuple(outcome for part in parts for outcome in part.unrecorded),
        left_out={cause: sum(part.left_out[cause] for part in parts) for cause in LEFT_OUT_CAUSES},
        lost_turns=sum(part.lost_turns for part in parts),
        task_sets=merge_task_sets(part.task_sets for part in parts),
        report_required=resolve_report_rule("the pooled files", (part.report_required for part in parts)),
    )
