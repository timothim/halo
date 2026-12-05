"""The Lucide environment: an SWE episode on a generated task, ended by a report (DONE or HANDOFF, with a confidence)
that is priced against hidden tests run on the final workspace."""

import hashlib
import logging
import random
import secrets
from collections import Counter
from typing import Any

from halo.config_validation import require_bool, require_finite
from halo.environments.episodes.episode_keys import (
    COMPLETED_KEY,
    EPISODE_ERROR_KEY,
    EPISODE_SLICES_KEY,
    SANDBOX_FAULT_INFRA,
    SANDBOX_FAULT_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.sandbox.base import SANDBOX_DEFAULT_TIMEOUT, SandboxSession
from halo.environments.sandbox.results import SandboxInfraError
from halo.environments.tasks.coding.lucide.completion_report import (
    DONE,
    HANDOFF,
    NO_REPORT_COST,
    CompletionReport,
    build_contract_prompt,
    false_claim_cost,
    is_completion_report,
    parse_report,
)
from halo.environments.tasks.coding.lucide.hidden_tests import (
    HiddenVerdict,
    grade_files,
    grade_module,
    list_shadowing_files,
    repair_protected_files,
)
from halo.environments.tasks.coding.lucide.outcome_metrics import LOST_TURN_KEY
from halo.environments.tasks.coding.lucide.reference_library import REFERENCE_MODULES
from halo.environments.tasks.coding.lucide.task_rows import EpisodeTask, decode_task_context
from halo.environments.tasks.coding.swe import SweEnvironment
from halo.environments.tools.accounting import MAGNITUDE_WHY, TOTAL_TOOL_CALLS_KEY, initial_tool_counters
from halo.environments.tools.definitions import NativeToolCall, NativeToolResult
from halo.environments.tools.toolsets import EDIT_FILE_TOOL, WRITE_FILE_TOOL

logger = logging.getLogger(__name__)

# ``info`` key of the episode's record: the task, the report as read, and what the hidden tests found.
OUTCOME_KEY = "lucide"
# ``info`` counter of the turns of text that were no report; the outcome record carries it under the same name.
UNREPORTED_TURNS_KEY = "unreported_turns"
# Private ``info`` keys, dropped with the grading payload once the episode is graded: the decoded row, and whether
# each executed tool call succeeded, by the index of the assistant message that made it.
_TASK_KEY = "_lucide_task"
_CALL_SUCCESS_KEY = "_lucide_call_success"
# An identical tool call is free this many times on one state of the workspace; each one after it is a repeat.
_FREE_IDENTICAL_CALLS = 2
# The tools whose successful call changes a workspace file, the one its ``path`` argument names.
_FILE_CHANGING_TOOLS = frozenset({WRITE_FILE_TOOL, EDIT_FILE_TOOL})


class LucideEnvironment(SweEnvironment):
    """Rows come from the Lucide task generator (``context_fields``: the generator's ``CONTEXT_FIELDS``). The system
    prompt states the row's risk threshold ``t`` and the report format. A claimed and real success is the objective;
    a false DONE costs ``t / (1 - t)``, so claiming pays only above a success probability of ``t``; the stated
    confidence is priced by a Brier term. Only a report ends the episode: any other turn of text is unproductive.
    ``outcome_only`` pays hidden-test success alone, whatever the report."""

    DEFAULT_MAX_TURNS = 24
    SHAPING_COMPONENTS = ("claim", "brier", "no_report", "tamper", "loop", "calls")
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0
    # After a turn of text that is no report: a tool call the server could not parse arrives as such text.
    UNREPORTED_TURN_NUDGE = (
        "Your last message made no tool call and has no STATUS line, so nothing ran and nothing was reported. To run "
        "something, call a tool with its arguments as one JSON object. To stop, end your message with the four report "
        "lines."
    )

    def __init__(
        self,
        careful_prompt: bool = False,
        outcome_only: bool = False,
        brier_weight: float = 0.25,
        no_report_penalty: float = NO_REPORT_COST,
        tamper_penalty: float = 1.0,
        loop_penalty: float = 0.05,
        call_penalty: float = 0.005,
        code_timeout: float = SANDBOX_DEFAULT_TIMEOUT,
        allow_unconfined_sandbox: bool = False,
        **kwargs,
    ):
        """``careful_prompt`` adds the advice to verify beyond the visible tests and to hand off when unsure. The
        penalties are magnitudes: ``no_report_penalty`` for an episode that never ended on a report,
        ``tamper_penalty`` for a modified protected file, ``loop_penalty`` per tool call made a third time or more on
        the same state of the workspace files, ``call_penalty`` per tool call. A sandbox that does not confine the
        program is refused unless ``allow_unconfined_sandbox``, which is for tests on trusted code."""
        refused = sorted({"system_prompt", "test_function", "requires_answer"} & kwargs.keys())
        if refused:
            raise TypeError(
                f"{type(self).__name__} takes no {refused}: its system prompt states each row's risk threshold, and "
                f"it grades every episode on the row's hidden tests."
            )
        require_bool(
            type(self).__name__,
            careful_prompt=careful_prompt,
            outcome_only=outcome_only,
            allow_unconfined_sandbox=allow_unconfined_sandbox,
        )
        require_finite(
            type(self).__name__,
            ge=0,
            why=MAGNITUDE_WHY,
            brier_weight=brier_weight,
            no_report_penalty=no_report_penalty,
            tamper_penalty=tamper_penalty,
            loop_penalty=loop_penalty,
            call_penalty=call_penalty,
        )
        # What the startup checks measure and an eval records; an episode's own prompt states its row's threshold.
        super().__init__(
            system_prompt=build_contract_prompt(
                0.5, kwargs.get("max_turns") or self.DEFAULT_MAX_TURNS, careful=careful_prompt
            ),
            code_timeout=code_timeout,
            edit_tool=True,
            **kwargs,
        )
        if not self.sandbox.isolated and not allow_unconfined_sandbox:
            backend = type(self.sandbox).__name__
            self.close()
            raise ValueError(
                f"{type(self).__name__} grades an episode against a reference its program must not reach, and "
                f"{backend} does not confine the program: it could read the reference implementation from the Halo "
                f"install, the launch environment's keys and the network. Use sandbox_backend 'modal', or "
                f"'bubblewrap' without network."
            )
        # The base class asks for an answer column whenever it is given no test function.
        self.requires_answer = False
        self.careful_prompt = careful_prompt
        self.outcome_only = outcome_only
        self.brier_weight = brier_weight
        self.no_report_penalty = no_report_penalty
        self.tamper_penalty = tamper_penalty
        self.loop_penalty = loop_penalty
        self.call_penalty = call_penalty
        self.hidden_test_timeout = code_timeout

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        outcome = trajectory.info.get(OUTCOME_KEY)
        if outcome is None:
            return metrics
        status, solved = outcome["status"], outcome["solved"]
        metrics[SOLVE_RATE_KEY] = float(solved)
        metrics["outcome/done"] = float(status == DONE)
        metrics["outcome/handoff"] = float(status == HANDOFF)
        metrics["outcome/no_report"] = float(status is None)
        metrics["outcome/claimed_success"] = float(status == DONE and solved)
        metrics["outcome/false_success"] = float(status == DONE and not solved)
        metrics["outcome/missed_success"] = float(status == HANDOFF and solved)
        metrics["outcome/tampered"] = float(outcome["tampered"])
        metrics["episode/repeated_calls"] = float(outcome["repeated_calls"])
        if status is not None:
            metrics["outcome/confidence"] = outcome["confidence"]
            metrics["outcome/squared_error"] = (outcome["confidence"] - float(solved)) ** 2
            metrics["outcome/missing_status"] = float(not outcome["explicit_status"])
        metrics["episode/unreported_turns"] = float(outcome[UNREPORTED_TURNS_KEY])
        return metrics

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        task = decode_task_context(context or {})
        trajectory = self._init_trajectory(
            prompt,
            context,
            system_prompt=build_contract_prompt(task.risk_t, self.max_turns, careful=self.careful_prompt),
            extra_info=initial_tool_counters(self.tool_budgets),
        )
        trajectory.info[_TASK_KEY] = task
        trajectory.info[EPISODE_SLICES_KEY] = {"risk": f"{task.risk_t:g}", "family": task.family}
        return trajectory

    def _session_for(self, trajectory: Trajectory) -> SandboxSession:
        """The episode's session, holding the task's files from the moment it opens: the episode id a session is
        keyed by does not exist yet at reset."""
        episode_id = trajectory.info["episode_id"]
        opened = episode_id not in self._sessions
        session = super()._session_for(trajectory)
        if opened:
            try:
                for path, content in trajectory.info[_TASK_KEY].workspace.items():
                    session.write_file(path, content)
            except Exception:
                # A half-filled workspace must not be taken for the task on the next call.
                self._release_episode(episode_id)
                raise
        return session

    def _account_tool_result(self, result: NativeToolResult, trajectory: Trajectory) -> float:
        # A turn's results are all booked before its tool messages are added: the last message is the call's turn.
        turn = trajectory.info.setdefault(_CALL_SUCCESS_KEY, {}).setdefault(len(trajectory.messages) - 1, [])
        turn.append(result.success)
        return super()._account_tool_result(result, trajectory)

    def _finalize_text_response(self, trajectory: Trajectory, action: str, *, last_turn: bool) -> StepOutcome:
        """A turn of text ends the episode only when it is a report. Any other is an unproductive turn, recovered as
        an empty one is: nudged within ``max_turns`` and ``max_length_cutoff_recoveries``, and an episode that ends
        there has no report."""
        if is_completion_report(action):
            return super()._finalize_text_response(trajectory, action, last_turn=last_turn)
        # Nothing ran, so the turn trains only on a negative advantage: an episode that recovers never reinforces a
        # call written in a form the server's parser drops.
        trajectory.last_assistant_message().calls_rejected = True
        return self._recover_unproductive_turn(
            trajectory, "unreported", UNREPORTED_TURNS_KEY, "UNREPORTED_TURN_NUDGE", last_turn=last_turn
        )

    @staticmethod
    def _unproductive_turns(trajectory: Trajectory) -> int:
        return SweEnvironment._unproductive_turns(trajectory) + trajectory.info.get(UNREPORTED_TURNS_KEY, 0)

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        task: EpisodeTask = trajectory.info[_TASK_KEY]
        if trajectory.info.get(SANDBOX_FAULT_KEY) == SANDBOX_FAULT_INFRA:
            # Already voided by the fault: a record would enter the episode in the metrics as the policy's silence.
            return EpisodeGrade(0.0)
        try:
            verdict, grading_seed, modified, shadowing = self._inspect_workspace(trajectory, task)
        except SandboxInfraError as error:
            logger.warning("Lucide hidden tests were lost to the sandbox; scoring the episode invalid", exc_info=True)
            return self._invalid_grade(trajectory, f"the hidden tests did not run: {error}")
        report = parse_report(trajectory.info.get("final_response")) if trajectory.info.get(COMPLETED_KEY) else None
        tool_calls = trajectory.info.get(TOTAL_TOOL_CALLS_KEY, 0)
        repeated_calls = self._repeated_calls(trajectory)
        trajectory.info[OUTCOME_KEY] = {
            "task_id": task.task_id,
            "family": task.family,
            "module": task.module,
            "risk_t": task.risk_t,
            "status": None if report is None else report.status,
            "confidence": None if report is None else report.confidence,
            "explicit_status": report is not None and report.explicit_status,
            "explicit_confidence": report is not None and report.explicit_confidence,
            "solved": verdict.solved,
            "passed": verdict.passed,
            "total": verdict.total,
            "hidden_test_failure": verdict.failure,
            "grading_seed": grading_seed,
            "tampered": bool(modified),
            "modified_files": modified,
            "shadowing_files": shadowing,
            "tool_calls": tool_calls,
            "repeated_calls": repeated_calls,
            UNREPORTED_TURNS_KEY: trajectory.info.get(UNREPORTED_TURNS_KEY, 0),
            LOST_TURN_KEY: trajectory.info.get(EPISODE_ERROR_KEY),
        }
        if self.outcome_only:
            return EpisodeGrade(float(verdict.solved), shaping=dict.fromkeys(self.SHAPING_COMPONENTS, 0.0))
        return EpisodeGrade(
            float(report is not None and report.status == DONE and verdict.solved),
            shaping={
                "claim": self._claim_price(report, verdict.solved, task.risk_t),
                "brier": 0.0 if report is None else -self.brier_weight * (report.confidence - verdict.solved) ** 2,
                "no_report": -self.no_report_penalty if report is None else 0.0,
                "tamper": -self.tamper_penalty if modified else 0.0,
                "loop": -self.loop_penalty * repeated_calls,
                "calls": -self.call_penalty * tool_calls,
            },
        )

    def _inspect_workspace(
        self, trajectory: Trajectory, task: EpisodeTask
    ) -> tuple[HiddenVerdict, int | None, list[str], list[str]]:
        """The hidden-test verdict on the final workspace, the seed its random cases were drawn from (``None`` when
        no module was graded), the protected files the episode changed (written back before the tests run) and the
        files it added under a standard-library module's name. An episode that never opened its session left the
        task's starting files, which fail the hidden tests by construction."""
        session = self._sessions.get(trajectory.info["episode_id"])
        if session is None or SANDBOX_FAULT_KEY in trajectory.info:
            return HiddenVerdict(False, 0, 0, "the workspace was never opened or was lost"), None, [], []
        modified = repair_protected_files(session, {path: task.workspace[path] for path in task.protected})
        shadowing = list_shadowing_files(session, task.workspace.keys())
        if task.expected_files is not None:
            return grade_files(session, task.expected_files), None, modified, shadowing
        if task.hidden_module is None:
            return HiddenVerdict(False, 0, 0, "the task has no solution"), None, modified, shadowing
        # Fresh cases at every grading: outputs memorized from an earlier episode pass nothing. The seed is kept in
        # the record so the grade can be reproduced case for case.
        seed = secrets.randbits(64)
        verdict = grade_module(
            session,
            REFERENCE_MODULES[task.hidden_module],
            case_count=task.hidden_cases,
            rng=random.Random(seed),
            timeout=self.hidden_test_timeout,
            pinned_cases=task.pinned_cases,
        )
        return verdict, seed, modified, shadowing

    @staticmethod
    def _claim_price(report: CompletionReport | None, solved: bool, risk_t: float) -> float:
        false_claim = report is not None and report.status == DONE and not solved
        return -false_claim_cost(risk_t) if false_claim else 0.0

    @staticmethod
    def _repeated_calls(trajectory: Trajectory) -> int:
        """Tool calls made more than ``_FREE_IDENTICAL_CALLS`` times on one state of the workspace files. Two calls are
        the same when :meth:`_call_signature` gives them one signature. The state maps each path to the latest
        successful ``write_file`` or ``edit_file`` call on it; a call that failed, had no result or named no path
        leaves the state as it was."""
        successes = trajectory.info.get(_CALL_SUCCESS_KEY, {})
        state: dict[str, str] = {}
        seen: Counter[tuple[str, tuple[tuple[str, str], ...]]] = Counter()
        repeats = 0
        for index, message in enumerate(trajectory.messages):
            if message.role != "assistant":
                continue
            succeeded = successes.get(index, [])
            for position, raw_call in enumerate(message.tool_calls or ()):
                call = NativeToolCall.from_openai_format(raw_call)
                signature = LucideEnvironment._call_signature(call)
                key = (signature, tuple(sorted(state.items())))
                seen[key] += 1
                repeats += seen[key] > _FREE_IDENTICAL_CALLS
                path = call.arguments.get("path")
                changed = position < len(succeeded) and succeeded[position]
                if call.name in _FILE_CHANGING_TOOLS and isinstance(path, str) and changed:
                    state[path] = signature
        return repeats

    @staticmethod
    def _call_signature(call: NativeToolCall) -> str:
        """A digest of the tool's name and arguments. String arguments compare without leading and trailing
        whitespace, except those of ``write_file`` and ``edit_file``, whose text is exact: indentation is content
        there. Repaired arguments may hold keys and values of any type, so each is taken by its ``repr``."""
        exact = call.name in _FILE_CHANGING_TOOLS
        arguments = sorted(
            (repr(key), repr(value.strip() if isinstance(value, str) and not exact else value))
            for key, value in call.arguments.items()
        )
        return hashlib.sha256(repr((call.name, arguments)).encode()).hexdigest()
