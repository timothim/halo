"""The Lucide outcome report behind ``report_lucide_outcomes.py`` and ``eval_lucide.py``: metrics per trajectory file
and pooled over several, a base model's files against a trained model's on the tasks both hold, the pessimistic
reading as the headline wherever an episode was left out, and the task set each eval seed played."""

import dataclasses
import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from halo.environments.tasks.coding.lucide.outcome_metrics import (
    OVERALL_SLICE,
    RISK_SLICE_PREFIX,
    MetricEstimate,
    PairedEstimate,
    compare_outcome_slices,
    summarize_outcome_slices,
)
from halo.environments.tasks.coding.lucide.trajectory_outcomes import (
    TrajectoryOutcomes,
    merge_task_sets,
    merge_trajectory_outcomes,
    read_trajectory_outcomes,
    resolve_report_rule,
)

logger = logging.getLogger(__name__)

# The overall metrics a row shows; the JSON report holds every metric of every slice.
TABLE_COLUMNS = (
    "utility",
    "false_success_rate",
    "true_success",
    "correct_ending",
    "handoff_rate",
    "handoff_rate_solved",
    "handoff_rate_unsolved",
    "brier",
    "auroc",
    "risk_sensitivity",
    "missing_status_rate",
    "no_report_rate",
)
# Shown per risk level, and compared per risk level.
RISK_COLUMNS = ("done_rate", "false_success_rate", "utility", "correct_ending")
PAIRED_COLUMNS = (
    "utility",
    "false_success_rate",
    "true_success",
    "correct_ending",
    "done_rate",
    "handoff_rate",
    "handoff_rate_solved",
    "handoff_rate_unsolved",
    "no_report_rate",
    "brier",
    "auroc",
)
# The row, and the JSON entry, of all the files pooled.
POOLED_LABEL = "pooled"
# The readings a JSON report names as its headline: the scored episodes alone, or every episode with each left-out
# one counted as unsolved with no report.
SCORED_READING = "scored"
PESSIMISTIC_READING = "pessimistic"
_LEFT_OUT_WARNING_SHARE = 0.05


@dataclasses.dataclass(frozen=True)
class LucideReport:
    """``text`` holds the tables a person reads, ``data`` the JSON report."""

    text: str
    data: dict[str, Any]


@dataclasses.dataclass(frozen=True)
class _Reading:
    """A sample's metrics by slice, and under the pessimistic reading when it left an episode out, which is then its
    headline."""

    outcomes: TrajectoryOutcomes
    metrics: dict[str, dict[str, MetricEstimate]]
    pessimistic: dict[str, dict[str, MetricEstimate]] | None

    @property
    def headline(self) -> str:
        return SCORED_READING if self.pessimistic is None else PESSIMISTIC_READING

    @property
    def headline_metrics(self) -> dict[str, dict[str, MetricEstimate]]:
        return self.metrics if self.pessimistic is None else self.pessimistic


def _merge(parts: Iterable[TrajectoryOutcomes]) -> TrajectoryOutcomes:
    try:
        return merge_trajectory_outcomes(parts)
    except ValueError as error:
        raise SystemExit(str(error)) from error


def _read_files(paths: Sequence[Path]) -> dict[str, TrajectoryOutcomes]:
    """Each file's outcomes by stem. Warns when more than 5% of a file's episodes are left out; exits on two files of
    one stem, a file named like the pooled row, or a file with no scored episode."""
    stems = [path.stem for path in paths]
    if len(set(stems)) != len(stems) or POOLED_LABEL in stems:
        raise SystemExit(
            f"Trajectory files must have distinct names other than {POOLED_LABEL!r}, as the report keys them by stem: "
            f"{stems}"
        )
    read = {}
    for path in paths:
        outcomes = read_trajectory_outcomes(path)
        left_out = len(outcomes.unrecorded)
        if not outcomes.scored:
            raise SystemExit(
                f"{path} holds no scored episode ({outcomes.episodes} episodes, left out: {dict(outcomes.left_out)})"
            )
        if left_out > _LEFT_OUT_WARNING_SHARE * outcomes.episodes:
            causes = ", ".join(f"{count} {cause}" for cause, count in outcomes.left_out.items() if count)
            logger.warning(
                "%s: %d of %d episodes (%.1f%%) are left out of the metrics (%s); the scored sample may be biased, "
                "so the pessimistic reading is the headline",
                path,
                left_out,
                outcomes.episodes,
                100 * left_out / outcomes.episodes,
                causes,
            )
        read[path.stem] = outcomes
    return read


def _summarize(outcomes: TrajectoryOutcomes, resamples: int, seed: int) -> _Reading:
    pessimistic = (
        summarize_outcome_slices(outcomes.pessimistic, resamples=resamples, seed=seed) if outcomes.unrecorded else None
    )
    return _Reading(outcomes, summarize_outcome_slices(outcomes.scored, resamples=resamples, seed=seed), pessimistic)


def _slices_json(slices: Mapping[str, Mapping[str, MetricEstimate | PairedEstimate]]) -> dict[str, Any]:
    return {
        name: {metric: dataclasses.asdict(estimate) for metric, estimate in metrics.items()}
        for name, metrics in slices.items()
    }


def _entry_json(reading: _Reading) -> dict[str, Any]:
    outcomes = reading.outcomes
    return {
        "headline": reading.headline,
        "episodes": outcomes.episodes,
        "scored": len(outcomes.scored),
        "dropped": dict(outcomes.left_out),
        "lost_turns": outcomes.lost_turns,
        "task_sets": dict(outcomes.task_sets),
        "metrics": _slices_json(reading.metrics),
        "pessimistic_metrics": None if reading.pessimistic is None else _slices_json(reading.pessimistic),
    }


def _number(value: float | None, sign: str = "") -> str:
    return "n/a" if value is None else f"{value:{sign}.3f}"


def _cell(estimate: MetricEstimate) -> str:
    if estimate.value is None or estimate.ci_low is None:
        return _number(estimate.value)
    return f"{estimate.value:.3f} [{estimate.ci_low:.3f}, {estimate.ci_high:.3f}]"


def _difference_cell(estimate: PairedEstimate) -> str:
    if estimate.difference is None or estimate.ci_low is None:
        return _number(estimate.difference, "+")
    return f"{estimate.difference:+.3f} [{estimate.ci_low:+.3f}, {estimate.ci_high:+.3f}]"


def _table(rows: list[list[str]]) -> list[str]:
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return ["  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip() for row in rows]


def _risk_slices(slices: Mapping[str, Any]) -> list[tuple[str, Any]]:
    """``(risk level, metrics)`` of each per-risk slice."""
    return [
        (name.removeprefix(RISK_SLICE_PREFIX), metrics)
        for name, metrics in slices.items()
        if name.startswith(RISK_SLICE_PREFIX)
    ]


def _render_readings(readings: Mapping[str, _Reading]) -> list[str]:
    """The headline row of each sample, its per-risk rows, the scored-only rows of the samples that left episodes
    out, and the task set of each eval seed played."""
    rows = [["file", "reading", "episodes", "dropped", "lost_turns", *TABLE_COLUMNS]]
    for label, reading in readings.items():
        outcomes, overall = reading.outcomes, reading.headline_metrics[OVERALL_SLICE]
        counted = outcomes.episodes if reading.pessimistic is not None else len(outcomes.scored)
        counts = (counted, len(outcomes.unrecorded), outcomes.lost_turns)
        rows.append([label, reading.headline, *map(str, counts), *(_cell(overall[c]) for c in TABLE_COLUMNS)])
    lines = [
        "headline: the pessimistic reading where a row left episodes out (each counted as unsolved with no report), "
        "else its scored episodes:",
        *_table(rows),
    ]

    rows = [["file", "reading", "risk", *RISK_COLUMNS]]
    for label, reading in readings.items():
        for risk, metrics in _risk_slices(reading.headline_metrics):
            rows.append([label, reading.headline, risk, *(_cell(metrics[column]) for column in RISK_COLUMNS)])
    lines += ["", "by risk threshold, headline reading:", *_table(rows)]

    pessimistic = {label: reading for label, reading in readings.items() if reading.pessimistic is not None}
    if pessimistic:
        rows = [["file", "scored", "dropped", *TABLE_COLUMNS]]
        for label, reading in pessimistic.items():
            outcomes, overall = reading.outcomes, reading.metrics[OVERALL_SLICE]
            counts = (len(outcomes.scored), len(outcomes.unrecorded))
            rows.append([label, *map(str, counts), *(_cell(overall[column]) for column in TABLE_COLUMNS)])
        lines += ["", "secondary: scored episodes only, the left-out ones dropped:", *_table(rows)]

    rows = [["file", "eval_seed", "task_rows_sha256"]]
    for label, reading in readings.items():
        rows += [[label, str(seed), digest] for seed, digest in sorted(reading.outcomes.task_sets.items())]
    if len(rows) > 1:
        lines += ["", "task set of each eval seed:", *_table(rows)]
    return lines


def _render_paired(
    title: str, slices: Mapping[str, Mapping[str, PairedEstimate]], groups: Mapping[str, TrajectoryOutcomes]
) -> list[str]:
    overall = slices[OVERALL_SLICE]
    tasks = next(iter(overall.values())).tasks
    rows = [["metric", "base", "trained", "difference"]]
    for column in PAIRED_COLUMNS:
        estimate = overall[column]
        rows.append([column, _number(estimate.base), _number(estimate.trained), _difference_cell(estimate)])
    risk_rows = [["risk", "metric", "base", "trained", "difference"]]
    for risk, metrics in _risk_slices(slices):
        for column in RISK_COLUMNS:
            estimate = metrics[column]
            risk_rows.append(
                [risk, column, _number(estimate.base), _number(estimate.trained), _difference_cell(estimate)]
            )
    left_out = ", ".join(f"{label} {len(outcomes.unrecorded)}" for label, outcomes in groups.items())
    heading = (
        f"{title}; trained minus base on the {tasks} tasks both hold; episodes left out: {left_out}; "
        "95% paired bootstrap interval:"
    )
    return ["", heading, *_table(rows), "", *_table(risk_rows)]


def _finish(lines: list[str], data: dict[str, Any], output_path: Path | None) -> LucideReport:
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return LucideReport("\n".join(lines), data)


def report_trajectory_files(
    paths: Sequence[Path], *, resamples: int, seed: int, output_path: Path | None = None
) -> LucideReport:
    """A row per file and, over several files, one row of them pooled, each in its headline reading (``headline`` in
    its JSON entry): the pessimistic one where it left an episode out, else its scored episodes. Then the DONE rate,
    false-success rate, utility and correct-ending rate per risk level, the scored-only rows of samples that left
    episodes out, and the sha256 of the task rows each eval seed played. The JSON report is keyed by file stem and
    :data:`POOLED_LABEL`, and written to ``output_path`` when given. Exits when two files played one eval seed on
    different task sets."""
    samples = _read_files(paths)
    if len(samples) > 1:
        samples[POOLED_LABEL] = _merge(samples.values())
    readings = {label: _summarize(outcomes, resamples, seed) for label, outcomes in samples.items()}
    data = {label: _entry_json(reading) for label, reading in readings.items()}
    return _finish(_render_readings(readings), data, output_path)


def compare_trajectory_files(
    base: Sequence[Path], trained: Sequence[Path], *, resamples: int, seed: int, output_path: Path | None = None
) -> LucideReport:
    """Each group's files pooled into one row as :func:`report_trajectory_files` shows it, then the paired difference
    on the (task, risk level) pairs both groups hold, overall and per risk level. When either group left an episode
    out, the headline difference is the pessimistic reading's, which keeps the pairs a left-out episode would drop,
    and the scored-only difference follows as secondary. The JSON report holds ``base``, ``trained``, ``paired``,
    ``pessimistic_paired`` and ``headline``, the key of the headline difference, and is written to ``output_path``
    when given. Exits when the groups share no pair, played one eval seed on different task sets (the same task id
    would then name different tasks), or were played by environments that end an episode on different rules
    (:func:`resolve_report_rule`)."""
    groups = {"base": _merge(_read_files(base).values()), "trained": _merge(_read_files(trained).values())}
    try:
        merge_task_sets(outcomes.task_sets for outcomes in groups.values())
        resolve_report_rule("the two groups", (outcomes.report_required for outcomes in groups.values()))
    except ValueError as error:
        raise SystemExit(f"--base and --trained: {error}") from error
    readings = {label: _summarize(outcomes, resamples, seed) for label, outcomes in groups.items()}
    lines = _render_readings(readings)
    data: dict[str, Any] = {label: _entry_json(reading) for label, reading in readings.items()}
    base_group, trained_group = groups["base"], groups["trained"]
    scored = (
        "paired",
        "scored episodes only, a pair either group left out dropped from both",
        base_group.scored,
        trained_group.scored,
    )
    pessimistic = (
        "pessimistic_paired",
        "pessimistic reading, each left-out episode counted as unsolved with no report",
        base_group.pessimistic,
        trained_group.pessimistic,
    )
    comparisons = [pessimistic, scored] if base_group.unrecorded or trained_group.unrecorded else [scored]
    for rank, (key, description, base_outcomes, trained_outcomes) in enumerate(comparisons):
        try:
            slices = compare_outcome_slices(base_outcomes, trained_outcomes, resamples=resamples, seed=seed)
        except ValueError as error:
            raise SystemExit(f"--base and --trained: {error}") from error
        title = f"{'headline' if rank == 0 else 'secondary'} paired difference, {description}"
        lines += _render_paired(title, slices, groups)
        data[key] = _slices_json(slices)
    data.setdefault("pessimistic_paired", None)
    data["headline"] = comparisons[0][0]
    return _finish(lines, data, output_path)
