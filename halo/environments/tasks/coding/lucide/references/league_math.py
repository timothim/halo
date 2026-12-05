"""Reference module ``league_math``: League and bracket arithmetic for finite tournaments. Drafted by
deepseek-ai/DeepSeek-V4-Pro-0813."""

import random
import string
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import ModuleOrigin, ReferenceModule

_SOURCE = '''
"""League and bracket arithmetic for finite tournaments.

A team is a non-empty string. The functions in this module accept a list or tuple of unique team
strings and return plain Python values. Every function raises ValueError on inputs outside its
documented domain.

Round-robin pairings use the circle method. Standings use three points for a win and one for a
draw. The first round of a single-elimination bracket gives byes to the strongest seeds when the
number of teams is not a power of two.
"""


def _check_teams(teams):
    """Validate and return a list of team strings.

    Raises ValueError if teams is not a list or tuple, is empty, contains a non-string, contains
    an empty string, or contains a duplicate.
    """
    if not isinstance(teams, (list, tuple)):
        raise ValueError("teams must be a list or tuple")
    if len(teams) == 0:
        raise ValueError("teams cannot be empty")
    result = []
    for team in teams:
        if not isinstance(team, str):
            raise ValueError("each team must be a string")
        if team == "":
            raise ValueError("a team cannot be an empty string")
        if team in result:
            raise ValueError(f"duplicate team {team!r}")
        result.append(team)
    return result


def _check_nonneg_int(value, label):
    """Raise ValueError unless value is a non-negative integer, bool not accepted."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    if value < 0:
        raise ValueError(f"{label} cannot be negative")


def _round_robin_core(teams):
    """Return rounds of the circle method for a list of distinct strings.

    teams length n >= 2. If n is odd a None sentinel is appended; any pair containing the sentinel
    is dropped, leaving one team idle that round.
    """
    n = len(teams)
    if n % 2 == 1:
        names = teams + [None]
        n += 1
    else:
        names = list(teams)

    fixed = names[0]
    others = names[1:]
    rounds = []
    for _ in range(n - 1):
        current = [fixed] + others
        matches = []
        for i in range(n // 2):
            a = current[i]
            b = current[n - 1 - i]
            if a is not None and b is not None:
                matches.append((a, b))
        rounds.append(tuple(matches))
        # Rotate the movable teams one place to the right: last becomes first.
        others = [others[-1]] + others[:-1]
    return rounds


def round_robin_rounds(teams):
    """Return the complete single round-robin schedule for teams.

    teams is a list or tuple of at least two unique non-empty strings. The schedule is returned as
    a list of rounds; each round is a tuple of matches; each match is a tuple of two team strings.

    The pairings follow the circle method. The first team in the input stays fixed. In a round the
    first participating team is paired with the last, the second with the second-last, and so on.
    Between rounds the movable teams rotate one place to the right. For an odd number of teams a
    bye is added; the team paired with the bye has no match that round and the match is omitted.
    The order of matches in a round is from the outermost pair inward.

    Raises ValueError if teams has fewer than two teams, or if the input is not a list or tuple of
    unique non-empty strings.

    Example with three teams ["A", "B", "C"]:
        round 1: [("B", "C")]   # A has the bye
        round 2: [("A", "C")]   # B has the bye
        round 3: [("A", "B")]   # C has the bye
    """
    checked = _check_teams(teams)
    if len(checked) < 2:
        raise ValueError("round_robin_rounds needs at least two teams")
    return _round_robin_core(checked)


def double_round_robin_rounds(teams):
    """Return a double round-robin schedule: first legs, then second legs with home/away swapped.

    teams follows the same rules as round_robin_rounds. The first half of the returned schedule is
    exactly round_robin_rounds(teams). The second half consists of the same rounds and matches in
    the same round order, but each match tuple is reversed. For an even number of teams this gives
    2 * (n - 1) rounds; for an odd number it gives 2 * n rounds.

    Raises ValueError under the same conditions as round_robin_rounds.
    """
    checked = _check_teams(teams)
    if len(checked) < 2:
        raise ValueError("double_round_robin_rounds needs at least two teams")
    first_leg = _round_robin_core(checked)
    second_leg = []
    for round_ in first_leg:
        second_leg.append(tuple((away, home) for home, away in round_))
    return first_leg + second_leg


def match_points(goals_for, goals_against):
    """Return the number of League points earned from a single match.

    The arguments are non-negative integers; bool is not accepted as an integer here. A win is
    worth 3 points, a draw 1 point, and a loss 0 points.

    Returns 3 when goals_for > goals_against, 1 when they are equal, and 0 otherwise. Raises
    ValueError if either argument is negative, not an integer, or a bool.
    """
    _check_nonneg_int(goals_for, "goals_for")
    _check_nonneg_int(goals_against, "goals_against")
    if goals_for > goals_against:
        return 3
    if goals_for == goals_against:
        return 1
    return 0


def standings(teams, results):
    """Return a League table for teams from match results.

    teams is a list or tuple of unique non-empty strings. results is a list or tuple; each element
    must be a tuple of exactly four values: (home, away, home_goals, away_goals). home and away
    must be among teams; home_goals and away_goals must be non-negative integers with bool not
    accepted.

    Each result contributes one played match to both teams. Goals for and against are accumulated
    directly. A team earns 3 points for a win, 1 for a draw, and 0 for a loss. The table is a list
    of tuples of the form

        (team, played, wins, draws, losses, goals_for, goals_against, points)

    sorted by these keys, in descending order: points, goal difference (goals_for - goals_against),
    goals_for. If all those are equal, the teams are sorted ascending lexicographically by team
    name using Python's Unicode string ordering.

    Raises ValueError if teams or results is malformed as described above, if a result names an
    unknown team, or if a goals value is negative, a bool, or a non-integer.
    """
    checked = _check_teams(teams)
    if not isinstance(results, (list, tuple)):
        raise ValueError("results must be a list or tuple")

    stats = {}
    for team in checked:
        stats[team] = [0, 0, 0, 0, 0, 0, 0]  # played, win, draw, loss, gf, ga, points

    for match in results:
        if not isinstance(match, tuple) or len(match) != 4:
            raise ValueError("each result must be a tuple (home, away, home_goals, away_goals)")
        home, away, home_goals, away_goals = match
        if home not in stats or away not in stats:
            raise ValueError(f"unknown team in result: {home!r} {away!r}")
        _check_nonneg_int(home_goals, "home_goals")
        _check_nonneg_int(away_goals, "away_goals")

        for team, scored, conceded in ((home, home_goals, away_goals), (away, away_goals, home_goals)):
            stats[team][0] += 1
            stats[team][4] += scored
            stats[team][5] += conceded

        if home_goals > away_goals:
            stats[home][1] += 1
            stats[home][6] += 3
            stats[away][3] += 1
        elif home_goals == away_goals:
            stats[home][2] += 1
            stats[away][2] += 1
            stats[home][6] += 1
            stats[away][6] += 1
        else:
            stats[away][1] += 1
            stats[away][6] += 3
            stats[home][3] += 1

    table = []
    for team in checked:
        played, wins, draws, losses, gf, ga, points = stats[team]
        table.append((team, played, wins, draws, losses, gf, ga, points))

    table.sort(key=lambda row: (-row[7], -(row[5] - row[6]), -row[5], row[0]))
    return table


def bracket_first_round(teams):
    """Return the first round of a single-elimination bracket.

    teams is a list or tuple of at least two unique non-empty strings, given in seed order from
    strongest to weakest. The return value is a list of entries. A bye is a 1-tuple `(team,)`; a
    match is a 2-tuple `(team_a, team_b)`. Byes appear first, in seed order, followed by matches in
    their standard bracket order.

    Let n be the number of teams and let p be the smallest power of two greater than or equal to n.
    The first p - n teams receive byes. The remaining teams are paired outer to inner: first playing
    team with last playing team, second with second-last, and so on. When n is already a power of
    two there are no byes, so all teams are paired outer to inner.

    Raises ValueError if teams has fewer than two teams, or if the input is not a list or tuple of
    unique non-empty strings.
    """
    checked = _check_teams(teams)
    if len(checked) < 2:
        raise ValueError("bracket_first_round needs at least two teams")

    n = len(checked)
    p = 1
    while p < n:
        p *= 2

    byes_count = p - n
    entries = [(team,) for team in checked[:byes_count]]
    playing = checked[byes_count:]
    for i in range(len(playing) // 2):
        entries.append((playing[i], playing[-1 - i]))
    return entries
'''


def _teams_arg(rng: random.Random, bad: bool) -> Any:
    """Return a valid teams sequence, or an invalid one when bad is true."""
    if bad:
        kind = rng.randrange(5)
        if kind == 0:
            return []
        if kind == 1:
            return ["A", "A"]
        if kind == 2:
            return [1, "A"]
        if kind == 3:
            return [""]
        return "AB"

    n = rng.randint(2, 9)
    if rng.random() < 0.3:
        n = rng.choice((2, 3, 4, 5, 7, 8, 9))
    teams = rng.sample(string.ascii_uppercase, n)
    if rng.random() < 0.25:
        teams = tuple(teams)
    return teams


def _draw_match_points(rng: random.Random, bad: bool) -> tuple:
    """Draw valid goals or deliberately invalid goals for match_points."""
    if bad:
        kind = rng.randrange(3)
        if kind == 0:
            return (rng.choice((-1, -5)), rng.choice((0, 3)))
        if kind == 1:
            return (True, 0)
        return (2, "1")

    goals = (0, 0, 1, 2, 3, 5, 8, rng.randint(0, 10))
    return (rng.choice(goals), rng.choice(goals))


def _draw_results(rng: random.Random, teams: Any, bad: bool) -> Any:
    """Draw results for standings; teams is assumed valid unless bad is true."""
    if bad:
        kind = rng.randrange(5)
        if kind == 0:
            return "not a list"
        if kind == 1:
            return [("A", "B", 1)]  # wrong length
        if isinstance(teams, (list, tuple)):
            if kind == 2 and len(teams) > 0:
                return [(teams[0], "Z", 1, 0)]
            if kind == 3 and len(teams) > 1:
                return [(teams[0], teams[1], -1, 0)]
            if kind == 4 and len(teams) > 1:
                return [(teams[0], teams[1], 1, "0")]
        return [("A", "B", 1, 1)]

    if not isinstance(teams, (list, tuple)):
        return []
    players = list(teams)
    if len(players) < 2:
        return []
    pairs = [(home, away) for home in players for away in players if home != away]
    rng.shuffle(pairs)
    chosen = pairs[: rng.randint(0, min(len(pairs), 6))]
    results = []
    for home, away in chosen:
        if rng.random() < 0.3:
            hg = ag = rng.choice((0, 1, 2))
        else:
            hg = rng.randint(0, 5)
            ag = rng.randint(0, 5)
        results.append((home, away, hg, ag))
    return results


def _draw_for_round_robin(rng: random.Random, bad: bool, double: bool) -> tuple:
    name = "double_round_robin_rounds" if double else "round_robin_rounds"
    return (name, (_teams_arg(rng, bad),))


def _draw_for_bracket(rng: random.Random, bad: bool) -> tuple:
    return ("bracket_first_round", (_teams_arg(rng, bad),))


def _draw_for_standings(rng: random.Random, bad: bool) -> tuple:
    if bad:
        teams_bad = rng.random() < 0.4
        teams = _teams_arg(rng, teams_bad)
        if not teams_bad and isinstance(teams, (list, tuple)):
            results_bad = rng.random() < 0.9
            results = _draw_results(rng, teams, results_bad)
        else:
            results = _draw_results(rng, ["A", "B"], rng.random() < 0.9)
        return ("standings", (teams, results))

    teams = _teams_arg(rng, False)
    results = _draw_results(rng, teams, False)
    return ("standings", (teams, results))


_FUNCTION_NAMES = (
    "round_robin_rounds",
    "double_round_robin_rounds",
    "match_points",
    "standings",
    "bracket_first_round",
)


def _draw_case(rng: random.Random) -> Any:
    function = rng.choice(_FUNCTION_NAMES)
    bad = rng.random() < 0.12

    if function == "match_points":
        return (function, _draw_match_points(rng, bad))
    if function == "standings":
        return _draw_for_standings(rng, bad)
    if function == "round_robin_rounds":
        return _draw_for_round_robin(rng, bad, double=False)
    if function == "double_round_robin_rounds":
        return _draw_for_round_robin(rng, bad, double=True)
    return _draw_for_bracket(rng, bad)


MODULE = ReferenceModule(
    name="league_math",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ("round_robin_rounds", (["A", "B", "C"],)),
        ("round_robin_rounds", (["A", "B", "C", "D"],)),
        ("double_round_robin_rounds", (["A", "B"],)),
        ("match_points", (2, 2)),
        ("match_points", (0, 1)),
        ("standings", (["A", "B", "C"], [("A", "B", 1, 0), ("B", "C", 0, 0), ("A", "C", 1, 1)])),
        ("standings", (["A", "B"], [("A", "B", 1, 1)])),
        ("bracket_first_round", (["A", "B", "C", "D"],)),
        ("bracket_first_round", (["A", "B", "C"],)),
        ("round_robin_rounds", (["A"],)),
        ("standings", (["A", "B"], [("A", "C", 0, 0)])),
        ("match_points", (-1, 0)),
    ),
    split="train",
    origin=ModuleOrigin(
        service="api.tokenfactory.nebius.com",
        model="deepseek-ai/DeepSeek-V4-Pro-0813",
        rewrite_model="moonshotai/Kimi-K3.1-Pro",
    ),
)
