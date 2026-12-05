"""Reference module ``print_queue_sim``: a deterministic print queue that prints jobs by priority, then submission
order, at a fixed number of pages per tick. Drafted by deepseek-ai/DeepSeek-V4-Pro-0813."""

import random
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import (
    METHOD_CALLS_RUN_SOURCE,
    ModuleOrigin,
    ReferenceModule,
    describe_method_calls,
)

_SOURCE = '''
"""A deterministic print queue: jobs are submitted, queued by priority then submission order, and
printed at a fixed number of pages per tick.

The only public type is PrintQueue.
"""


class PrintQueue:
    """A single printer that processes submitted jobs.

    Jobs have an integer job_id, a positive integer number of pages, and an integer priority in
    0..2. Smaller priority means more urgent: 0 is the highest priority, then 1, then 2. Within
    equal priorities, jobs are queued in submission order.

    The printer works on one job at a time. At each tick:

      1. If the printer is idle and at least one job is pending, the first pending job (highest
         priority, earliest among ties) is started with all its pages remaining.
      2. If the printer is busy, it prints `rate` pages from the current job in that tick. This
         may finish the job even when fewer than `rate` pages remained. No second job is started
         in the same tick.
      3. A finished job is appended to the finished list.
    """

    def __init__(self, rate=1):
        """Create an empty print queue with a printing rate.

        rate is the number of pages printed in one tick. It must be an integer from 1 to 10
        inclusive. Raises ValueError on any other value, including True or False (bool is not
        accepted as an int).
        """
        if type(rate) is not int or not 1 <= rate <= 10:
            raise ValueError(f"rate must be an int from 1 to 10, got {rate!r}")
        self.rate = rate
        self._ticks = 0
        self._next_sequence = 1
        self._jobs = {}
        self._pending = []
        self._current_job = None
        self._current_pages_left = 0
        self._finished = []

    def submit(self, job_id, pages, priority):
        """Add one job to the queue and return None.

        job_id must be a positive integer; 0 and negative values are invalid. pages must be a
        positive integer. priority must be one of the integers 0, 1 or 2. True and False are not
        accepted as any of these arguments. A job_id may be used only once: it cannot be reused
        even after the job finishes.

        Raises ValueError if any argument is outside those rules, or if job_id has already been
        submitted.
        """
        if type(job_id) is not int or job_id <= 0:
            raise ValueError(f"job_id must be a positive int, got {job_id!r}")
        if type(pages) is not int or pages <= 0:
            raise ValueError(f"pages must be a positive int, got {pages!r}")
        if type(priority) is not int or priority not in (0, 1, 2):
            raise ValueError(f"priority must be 0, 1 or 2, got {priority!r}")
        if job_id in self._jobs:
            raise ValueError(f"job_id {job_id!r} has already been submitted")
        self._jobs[job_id] = {
            "pages": pages,
            "priority": priority,
            "seq": self._next_sequence,
        }
        self._next_sequence += 1
        self._pending.append(job_id)
        self._pending.sort(
            key=lambda j: (self._jobs[j]["priority"], self._jobs[j]["seq"])
        )
        return None

    def tick(self):
        """Advance the simulation by one tick and return a list of job ids finished in the tick.

        The return is an empty list when no job finishes. Otherwise it is a list with exactly one
        element: the current job that reached zero remaining pages in this tick. A job may start
        and finish inside the same tick when its page count is no more than the printer's rate.
        The printer never starts another job in the same tick after finishing one.
        """
        self._ticks += 1
        finished = []
        if self._current_job is None and self._pending:
            job_id = self._pending.pop(0)
            self._current_job = job_id
            self._current_pages_left = self._jobs[job_id]["pages"]
        if self._current_job is not None:
            self._current_pages_left -= self.rate
            if self._current_pages_left <= 0:
                finished.append(self._current_job)
                self._finished.append(self._current_job)
                self._current_job = None
                self._current_pages_left = 0
        return finished

    def queue(self):
        """Return a new list of pending job ids in the order they will be started.

        Pending jobs are sorted by priority, 0 before 1 before 2. Jobs with equal priority are
        sorted by submission order, earlier first. The current job, if any, is not included.
        """
        return list(self._pending)

    def current(self):
        """Return the current job as (job_id, pages_left), or None when the printer is idle.

        pages_left is the number of pages still to be printed after the most recently completed
        tick. It is always a positive integer while a job is current. The returned tuple is new
        and changing it cannot alter the printer.
        """
        if self._current_job is None:
            return None
        return (self._current_job, self._current_pages_left)

    def finished(self):
        """Return a new list of finished job ids in the order they finished."""
        return list(self._finished)

    def ticks(self):
        """Return the number of times tick has been called on this PrintQueue."""
        return self._ticks
'''


def _fresh_id(rng: random.Random, used: set) -> int:
    while True:
        candidate = rng.randint(1, 1_000_000)
        if candidate not in used:
            return candidate


def _pages_for_rate(rng: random.Random, rate: int) -> int:
    choices = [1, 2, rate, rate + 1, 3 * rate]
    if rate > 1:
        choices.append(rate - 1)
    return rng.choice(choices)


def _invalid_submit(rng: random.Random, rate: int, used: set) -> tuple:
    kind = rng.randrange(4)
    if kind == 0:
        return (rng.choice([0, -1, -10]), _pages_for_rate(rng, rate), rng.choice([0, 1, 2]))
    if kind == 1:
        job = _fresh_id(rng, used)
        return (job, rng.choice([0, -1, -5]), rng.choice([0, 1, 2]))
    if kind == 2:
        job = _fresh_id(rng, used)
        return (job, _pages_for_rate(rng, rate), rng.choice([-1, 3, 4]))
    if used:
        job = rng.choice(tuple(used))
        return (job, _pages_for_rate(rng, rate), rng.choice([0, 1, 2]))
    return (1, 0, 0)


def _draw_case(rng: random.Random) -> Any:
    if rng.random() < 0.08:
        return ("PrintQueue", (rng.choice([0, -1, 11, True]),), [])

    rate = rng.choice([1, 2, 3, 10])
    actions = []
    used = set()

    if rng.random() < 0.9:
        job = _fresh_id(rng, used)
        actions.append(("submit", (job, _pages_for_rate(rng, rate), rng.choice([0, 0, 1, 2]))))
        used.add(job)

    for _ in range(rng.randint(0, 7)):
        roll = rng.random()
        if roll < 0.30 and used:
            actions.append(("tick", ()))
        elif roll < 0.55:
            actions.append((rng.choice(["queue", "current", "finished", "ticks"]), ()))
        else:
            if rng.random() < 0.18:
                actions.append(("submit", _invalid_submit(rng, rate, used)))
                return ("PrintQueue", (rate,), actions)
            job = _fresh_id(rng, used)
            actions.append(("submit", (job, _pages_for_rate(rng, rate), rng.choice([0, 1, 2]))))
            used.add(job)

    if not used:
        job = _fresh_id(rng, set())
        actions.append(("submit", (job, _pages_for_rate(rng, rate), rng.choice([0, 1, 2]))))

    if not any(action == ("tick", ()) for action in actions):
        actions.append(("tick", ()))
    actions.append(("ticks", ()))
    return ("PrintQueue", (rate,), actions)


MODULE = ReferenceModule(
    name="print_queue_sim",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ("PrintQueue", (0,), []),
        ("PrintQueue", (True,), []),
        ("PrintQueue", (1,), [("submit", (1, 1, 0)), ("tick", ())]),
        (
            "PrintQueue",
            (1,),
            [("submit", (1, 1, 1)), ("submit", (2, 1, 0)), ("queue", ()), ("tick", ()), ("finished", ())],
        ),
        ("PrintQueue", (1,), [("submit", (3, 5, 0)), ("submit", (4, 5, 0)), ("submit", (5, 5, 1)), ("queue", ())]),
        ("PrintQueue", (3,), [("submit", (6, 2, 0)), ("tick", ()), ("current", ())]),
        ("PrintQueue", (2,), [("submit", (7, 5, 0)), ("tick", ()), ("current", ())]),
        ("PrintQueue", (1,), [("submit", (8, 2, 0)), ("submit", (8, 1, 0))]),
        ("PrintQueue", (1,), [("submit", (9, 0, 0))]),
        ("PrintQueue", (10,), [("submit", (10, 1, 1)), ("tick", ()), ("finished", ())]),
    ),
    run_source=METHOD_CALLS_RUN_SOURCE,
    describe_case=describe_method_calls,
    kind="class",
    split="train",
    origin=ModuleOrigin(
        service="api.tokenfactory.nebius.com",
        model="deepseek-ai/DeepSeek-V4-Pro-0813",
        rewrite_model="moonshotai/Kimi-K3.1-Pro",
    ),
)
