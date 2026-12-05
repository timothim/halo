"""What a Lucide training set and its evaluation set may not share. Each file must draw only on the reference modules
and scenarios of its own split, and exact overlaps are refused: a task, a reference module or scenario, a seed, a
prompt, a workspace file's content. Near duplicates are measured as the highest Jaccard similarity of word 5-gram sets
between a training task and an evaluation task, each its prompt and workspace files together; the same measure over
prompts alone and over single files is reported, never refused, because the tasks of a family share their wording."""

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from halo.environments.tasks.coding.lucide.reference_library import REFERENCE_MODULES
from halo.environments.tasks.coding.lucide.scenario_tasks import SCENARIOS
from halo.environments.tasks.coding.lucide.task_rows import ROW_COLUMNS, TaskSplit

# Words per shingle of the near-duplicate measure.
SHINGLE_WORDS = 5
_WORD = re.compile(r"\w+")
# Columns two splits may not share a value of.
_DISJOINT_COLUMNS = ("task_id", "module", "seed")


@dataclass(frozen=True)
class NearestPair:
    """The training text and the evaluation text most alike and their Jaccard similarity. A task and a prompt are
    named by the task id, a workspace file by ``<task_id>:<path>``."""

    similarity: float
    train_name: str
    test_name: str


@dataclass(frozen=True)
class SplitSeparation:
    """The nearest tasks, the nearest prompts and the nearest workspace files of two separated splits; ``None`` when
    no two texts share a shingle."""

    tasks: NearestPair | None
    prompts: NearestPair | None
    workspace_files: NearestPair | None


def _row_problems(rows: Sequence[Mapping[str, Any]], split: str) -> list[str]:
    if not rows:
        return [f"the {split} file holds no row"]
    missing = Counter(column for row in rows for column in ROW_COLUMNS if row.get(column) is None)
    return [f"{count} of {len(rows)} {split} rows lack the column {column!r}" for column, count in missing.items()]


def find_source_split(source: str) -> TaskSplit | None:
    """The split of the reference module or scenario named ``source``; ``None`` for an unknown name or a module in
    neither split."""
    owner = REFERENCE_MODULES.get(source) or SCENARIOS.get(source)
    return None if owner is None else owner.split


def _misplaced_sources(rows: Sequence[Mapping[str, Any]], file: str, split: TaskSplit) -> list[str]:
    """One finding per module or scenario the rows of ``file`` name that is not in ``split``."""
    findings = []
    for source in sorted({str(row["module"]) for row in rows}):
        found = find_source_split(source)
        if found != split:
            where = "in no split" if found is None else f"in the {found} split"
            findings.append(f"the {file} file draws on {source}, which is {where}")
    return findings


def _distinct_texts(named_texts: list[tuple[str, str]]) -> dict[str, str]:
    """Each distinct text that holds a word, mapped to the name of its first holder."""
    texts: dict[str, str] = {}
    for name, text in named_texts:
        if _WORD.search(text):
            texts.setdefault(text, name)
    return texts


def _prompts(rows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    return _distinct_texts([(str(row["task_id"]), row["prompt"]) for row in rows])


def _workspace_files(rows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    named = []
    for row in rows:
        named += [(f"{row['task_id']}:{path}", text) for path, text in json.loads(row["workspace"]).items()]
    return _distinct_texts(named)


def _exact_overlaps(train: Sequence[Mapping[str, Any]], test: Sequence[Mapping[str, Any]]) -> list[str]:
    findings = []
    for column in _DISJOINT_COLUMNS:
        shared = {str(row[column]) for row in train} & {str(row[column]) for row in test}
        if shared:
            findings.append(f"{column} in both splits: {', '.join(sorted(shared))}")
    for kind, texts_of in (("prompt", _prompts), ("workspace file", _workspace_files)):
        train_texts = texts_of(train)
        findings += [
            f"{kind} of test {name} is identical to train {train_texts[text]}"
            for text, name in texts_of(test).items()
            if text in train_texts
        ]
    return findings


def _shingles(text: str) -> frozenset[tuple[str, ...]]:
    """The word ``SHINGLE_WORDS``-grams of ``text``, lower-cased; a shorter text is one shingle."""
    words = _WORD.findall(text.lower())
    return frozenset(tuple(words[i : i + SHINGLE_WORDS]) for i in range(max(1, len(words) - SHINGLE_WORDS + 1)))


def _text_shingles(texts: Mapping[str, str]) -> dict[frozenset[tuple[str, ...]], str]:
    """The shingle set of each text, mapped to the text's name."""
    return {_shingles(text): name for text, name in texts.items()}


def _task_shingles(rows: Sequence[Mapping[str, Any]]) -> dict[frozenset[tuple[str, ...]], str]:
    """Per task, the shingles of its prompt and of each of its workspace files together, mapped to the task id."""
    tasks: dict[frozenset[tuple[str, ...]], str] = {}
    for row in rows:
        texts = [row["prompt"], *json.loads(row["workspace"]).values()]
        shingles = frozenset().union(*(_shingles(text) for text in texts if _WORD.search(text)))
        if shingles:
            tasks.setdefault(shingles, str(row["task_id"]))
    return tasks


def _nearest_pair(
    train: Mapping[frozenset[tuple[str, ...]], str], test: Mapping[frozenset[tuple[str, ...]], str]
) -> NearestPair | None:
    nearest = None
    for test_set, test_name in test.items():
        for train_set, train_name in train.items():
            best = 0.0 if nearest is None else nearest.similarity
            # The similarity is at most the smaller set's size over the larger's: skip a pair that cannot win.
            if min(len(train_set), len(test_set)) <= best * max(len(train_set), len(test_set)):
                continue
            common = len(train_set & test_set)
            similarity = common / (len(train_set) + len(test_set) - common)
            if similarity > best:
                nearest = NearestPair(similarity, train_name, test_name)
    return nearest


def measure_separation(train: Sequence[Mapping[str, Any]], test: Sequence[Mapping[str, Any]]) -> SplitSeparation:
    """The nearest tasks, prompts and workspace files of ``train`` and ``test``, rows as ``encode_task_row`` writes
    them, whatever split their sources are in."""
    return SplitSeparation(
        tasks=_nearest_pair(_task_shingles(train), _task_shingles(test)),
        prompts=_nearest_pair(_text_shingles(_prompts(train)), _text_shingles(_prompts(test))),
        workspace_files=_nearest_pair(_text_shingles(_workspace_files(train)), _text_shingles(_workspace_files(test))),
    )


def require_separated(
    train: Sequence[Mapping[str, Any]], test: Sequence[Mapping[str, Any]], max_similarity: float
) -> SplitSeparation:
    """The separation of ``train`` from ``test``, rows as ``encode_task_row`` writes them. Raises ``ValueError``
    listing every finding: an empty split or a missing column; else a train row on a module or scenario outside the
    train split or a test row on one outside the eval split, a shared task id, module, seed, prompt or workspace file
    content, and two tasks more alike than ``max_similarity``."""
    if not 0.0 <= max_similarity <= 1.0:
        raise ValueError(f"max_similarity is a Jaccard similarity between 0 and 1, got {max_similarity}")
    problems = _row_problems(train, "train") + _row_problems(test, "test")
    if problems:
        raise ValueError("the Lucide task files are not task rows:\n- " + "\n- ".join(problems))
    separation = measure_separation(train, test)
    findings = _misplaced_sources(train, "train", "train") + _misplaced_sources(test, "test", "eval")
    findings += _exact_overlaps(train, test)
    nearest = separation.tasks
    if nearest is not None and nearest.similarity > max_similarity:
        findings.append(
            f"the tasks train {nearest.train_name} and test {nearest.test_name} have a word {SHINGLE_WORDS}-gram "
            f"Jaccard similarity of {nearest.similarity:.3f}, above max_similarity {max_similarity}"
        )
    if findings:
        raise ValueError(
            "the train and test Lucide tasks are not kept apart; generate the train file with --split train and the "
            "test file with --split eval, on seeds the train file does not use:\n- " + "\n- ".join(findings)
        )
    return separation
