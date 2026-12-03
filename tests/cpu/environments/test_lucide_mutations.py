"""Lucide's AST mutation operators: what each operator writes, the near misses that offer no site, the ``ast.walk``
site numbering and per-operator counts, docstrings and conditions left alone, a loud refusal of a site the source
lacks, and on every reference module a mutant that compiles and differs."""

from collections import Counter

import pytest

from halo.environments.tasks.coding.lucide.mutations import (
    MutationSite,
    apply_mutation,
    describe_mutation,
    mutation_sites,
    normalized_source,
)
from halo.environments.tasks.coding.lucide.reference_library import REFERENCE_MODULES

# One snippet that offers every operator; its per-operator site counts are pinned below.
ALL_OPERATORS_SOURCE = """
def f(xs, n, flag=True):
    if not xs:
        return []
    total = 0
    for i, x in enumerate(xs[1:n]):
        if x is None or x in xs[:i]:
            continue
        if x >= n and x != 0:
            break
        total += min(x, n) - 1
    return total
"""
ALL_OPERATOR_COUNTS = {
    "cmp": 1,
    "cmpdir": 1,
    "eq": 3,
    "bin": 1,
    "unstep": 1,
    "aug": 1,
    "bool": 2,
    "not": 1,
    "minmax": 1,
    "argswap": 1,
    "const+": 4,
    "const-": 4,
    "boolconst": 1,
    "loopctl": 2,
    "guard": 3,
    "slicebound": 3,
}


def test_each_operator_writes_its_bug(subtests):
    rows = [
        ("a < b", MutationSite("cmp", 0), "a <= b"),
        ("a <= b", MutationSite("cmp", 0), "a < b"),
        ("a > b", MutationSite("cmp", 0), "a >= b"),
        ("a >= b", MutationSite("cmp", 0), "a > b"),
        ("a < b", MutationSite("cmpdir", 0), "a > b"),
        ("a <= b", MutationSite("cmpdir", 0), "a >= b"),
        ("a > b", MutationSite("cmpdir", 0), "a < b"),
        ("a >= b", MutationSite("cmpdir", 0), "a <= b"),
        ("a < b <= c", MutationSite("cmpdir", 1), "a < b >= c"),
        ("a == b", MutationSite("eq", 0), "a != b"),
        ("a != b", MutationSite("eq", 0), "a == b"),
        ("x in xs", MutationSite("eq", 0), "x not in xs"),
        ("x not in xs", MutationSite("eq", 0), "x in xs"),
        ("x is None", MutationSite("eq", 0), "x is not None"),
        ("x is not None", MutationSite("eq", 0), "x is None"),
        ("a < b == c", MutationSite("eq", 0), "a < b != c"),
        ("a in b not in c", MutationSite("eq", 1), "a in b in c"),
        ("x + 1", MutationSite("bin", 0), "x - 1"),
        ("x - y", MutationSite("bin", 0), "x + y"),
        ("x += 1", MutationSite("aug", 0), "x -= 1"),
        ("x -= y", MutationSite("aug", 0), "x += y"),
        ("a and b", MutationSite("bool", 0), "a or b"),
        ("a or b", MutationSite("bool", 0), "a and b"),
        ("not x", MutationSite("not", 0), "x"),
        ("min(a, b)", MutationSite("minmax", 0), "max(a, b)"),
        ("max(a, b)", MutationSite("minmax", 0), "min(a, b)"),
        ("xs[1]", MutationSite("const+", 0), "xs[2]"),
        ("xs[1]", MutationSite("const-", 0), "xs[0]"),
        ("found = True", MutationSite("boolconst", 0), "found = False"),
        ("sorted(xs, reverse=False)", MutationSite("boolconst", 0), "sorted(xs, reverse=True)"),
        ("while a:\n    break", MutationSite("loopctl", 0), "while a:\n    continue"),
        ("for x in xs:\n    continue", MutationSite("loopctl", 0), "for x in xs:\n    break"),
        ("f(a, b)", MutationSite("argswap", 0), "f(b, a)"),
        ("d.get(key, default, c)", MutationSite("argswap", 0), "d.get(default, key, c)"),
        ("f(a, b, *rest)", MutationSite("argswap", 0), "f(b, a, *rest)"),
        (
            "for x in xs:\n    if x < 0:\n        continue",
            MutationSite("guard", 0),
            "for x in xs:\n    pass",
        ),
        (
            "def f(xs):\n    if not xs:\n        return 0\n    total = sum(xs)\n    return total",
            MutationSite("guard", 0),
            "def f(xs):\n    total = sum(xs)\n    return total",
        ),
        (
            "def f(n):\n    if n < 0:\n        raise ValueError(n)\n    return n",
            MutationSite("guard", 0),
            "def f(n):\n    return n",
        ),
        (
            "def f(n):\n    if n < 0:\n        return -1\n    elif n == 0:\n        return 0\n    return 1",
            MutationSite("guard", 0),
            "def f(n):\n    if n < 0:\n        return -1\n    return 1",
        ),
        ("x + 1", MutationSite("unstep", 0), "x"),
        ("x - 1", MutationSite("unstep", 0), "x"),
        ("range(n + 1)", MutationSite("unstep", 0), "range(n)"),
        ("(a - 1) * b", MutationSite("unstep", 0), "a * b"),
        ("xs[1:]", MutationSite("slicebound", 0), "xs[:]"),
        ("xs[:n]", MutationSite("slicebound", 0), "xs[:]"),
        ("xs[a:b]", MutationSite("slicebound", 0), "xs[:b]"),
        ("xs[a:b]", MutationSite("slicebound", 1), "xs[a:]"),
        ("xs[1::2]", MutationSite("slicebound", 0), "xs[::2]"),
    ]
    for source, site, expected in rows:
        with subtests.test(f"{source} at {site}"):
            assert apply_mutation(source, site) == expected


def test_a_near_miss_offers_no_site_of_that_operator(subtests):
    rows = [
        ("def f(x):\n    if x:\n        return 1\n    else:\n        return 2", "guard"),
        ("def f(x):\n    if x:\n        x = 0\n    return x", "guard"),
        ("f(*xs, b)", "argswap"),
        ("f(a, a)", "argswap"),
        ("f(a)", "argswap"),
        ("f(a, key=b)", "argswap"),
        ("1 + x", "unstep"),
        ("x + 2", "unstep"),
        ("x * 1", "unstep"),
        ("x + True", "unstep"),
        ("xs[:]", "slicebound"),
        ("xs[::2]", "slicebound"),
        ("while True:\n    x = 1", "boolconst"),
        ("if False:\n    x = 1", "boolconst"),
        ("y = a if True else b", "boolconst"),
        ("assert True", "boolconst"),
        ("x = None", "boolconst"),
        ("x *= 2", "aug"),
        ("a == b", "cmp"),
        ("a is b", "cmpdir"),
        ("a < b", "eq"),
    ]
    assert rows
    for source, operator in rows:
        with subtests.test(f"{operator} on {source!r}"):
            assert operator not in {site.operator for site in mutation_sites(source)}


def test_sites_follow_walk_order_per_operator():
    source = "if a < b < c and not d:\n    y = min(x + 1, 2)"
    assert mutation_sites(source) == [
        MutationSite("bool", 0),
        MutationSite("cmp", 0),
        MutationSite("cmpdir", 0),
        MutationSite("cmp", 1),
        MutationSite("cmpdir", 1),
        MutationSite("not", 0),
        MutationSite("minmax", 0),
        MutationSite("argswap", 0),
        MutationSite("bin", 0),
        MutationSite("unstep", 0),
        MutationSite("const+", 0),
        MutationSite("const-", 0),
        MutationSite("const+", 1),
        MutationSite("const-", 1),
    ]
    assert apply_mutation(source, MutationSite("cmp", 1)) == "if a < b <= c and (not d):\n    y = min(x + 1, 2)"
    assert apply_mutation(source, MutationSite("cmpdir", 0)) == "if a > b < c and (not d):\n    y = min(x + 1, 2)"
    assert apply_mutation(source, MutationSite("argswap", 0)) == "if a < b < c and (not d):\n    y = min(2, x + 1)"
    assert apply_mutation(source, MutationSite("unstep", 0)) == "if a < b < c and (not d):\n    y = min(x, 2)"
    assert apply_mutation(source, MutationSite("const+", 0)) == "if a < b < c and (not d):\n    y = min(x + 1, 3)"
    assert apply_mutation(source, MutationSite("const-", 1)) == "if a < b < c and (not d):\n    y = min(x + 0, 2)"


def test_each_operator_finds_its_pinned_number_of_sites():
    assert Counter(site.operator for site in mutation_sites(ALL_OPERATORS_SOURCE)) == ALL_OPERATOR_COUNTS


def test_every_enumerated_operator_applies_and_an_unknown_one_raises(subtests):
    sites = mutation_sites(ALL_OPERATORS_SOURCE)
    assert {site.operator for site in sites} == set(ALL_OPERATOR_COUNTS)
    reference = normalized_source(ALL_OPERATORS_SOURCE)
    for site in sites:
        with subtests.test(str(site)):
            mutant = apply_mutation(ALL_OPERATORS_SOURCE, site)
            compile(mutant, "<mutant>", "exec")
            assert mutant != reference
    with pytest.raises(ValueError, match="names no mutation site"):
        apply_mutation(ALL_OPERATORS_SOURCE, MutationSite("unknown", 0))


def test_a_stacked_guard_and_step_change_the_function_behaviour():
    source = "def tail_after(xs, n):\n    if not xs:\n        return None\n    return xs[n + 1:]"
    namespace = {}
    exec(apply_mutation(apply_mutation(source, MutationSite("guard", 0)), MutationSite("unstep", 0)), namespace)
    assert namespace["tail_after"]([], 0) == []
    assert namespace["tail_after"]([1, 2, 3], 0) == [1, 2, 3]


def test_operators_leave_other_nodes_alone():
    source = (
        "def g(a, b, xs, k):\n"
        "    while True:\n"
        "        if a:\n"
        "            a = -b * a // k % 2.5\n"
        "        else:\n"
        "            return xs[::k]\n"
        "        if b:\n"
        "            b = h(*xs, k) if True else h(a, a)"
    )
    assert mutation_sites(source) == []


def test_an_int_inside_a_docstring_is_never_a_site():
    source = 'def f(n):\n    """Return 1 + 2 when n < 3 and n > 0."""\n    return n'
    assert mutation_sites(source) == []
    source_with_code = 'def f(n):\n    """Return 1 + 2 when n < 3."""\n    return 7'
    assert mutation_sites(source_with_code) == [MutationSite("const+", 0), MutationSite("const-", 0)]
    mutant = apply_mutation(source_with_code, MutationSite("const+", 0))
    assert "Return 1 + 2 when n < 3." in mutant
    assert mutant.endswith("return 8")


def test_a_site_the_source_lacks_raises(subtests):
    rows = [
        ("a < b", MutationSite("cmp", 1)),
        ("a < b", MutationSite("bin", 0)),
        ("a < b", MutationSite("guard", 0)),
        ("a < b", MutationSite("swap", 0)),
    ]
    for source, site in rows:
        with subtests.test(f"{source} at {site}"):
            with pytest.raises(ValueError, match="names no mutation site"):
                apply_mutation(source, site)


def test_describe_mutation_names_the_changed_line(subtests):
    rows = [
        ("def f(a, b):\n    return a < b", MutationSite("cmp", 0), "line 2: 'return a < b' -> 'return a <= b'"),
        (
            "def f(xs):\n    if not xs:\n        return 0\n    return sum(xs)",
            MutationSite("guard", 0),
            "line 2: 'if not xs:' -> deleted",
        ),
        (
            "def f(n):\n    if n < 0:\n        return -1\n    elif n == 0:\n        return 0\n    return 1",
            MutationSite("guard", 0),
            "line 4: 'elif n == 0:' -> deleted",
        ),
        ("for x in xs:\n    if x < 0:\n        continue", MutationSite("guard", 0), "line 2: 'if x < 0:' -> 'pass'"),
    ]
    for source, site, expected in rows:
        with subtests.test(f"{site} on {source!r}"):
            assert describe_mutation(source, site) == expected


def test_every_reference_site_gives_a_compiling_mutant_that_differs(subtests):
    assert REFERENCE_MODULES
    for module in REFERENCE_MODULES.values():
        with subtests.test(module.name):
            sites = mutation_sites(module.source)
            assert sites, f"{module.name} offers no mutation site"
            assert len(set(sites)) == len(sites)
            assert sites == mutation_sites(module.source)
            reference = normalized_source(module.source)
            assert normalized_source(reference) == reference
            for site in sites:
                mutant = apply_mutation(module.source, site)
                compile(mutant, module.filename, "exec")
                assert mutant != reference, site
                assert apply_mutation(reference, site) == mutant, f"{site} lands elsewhere on the normalized source"
                assert describe_mutation(module.source, site).startswith("line ")


def test_a_minus_one_is_never_lowered_to_minus_zero():
    """``xs[-0]`` reads as a mistake at once; the other edits of a negative constant stay."""
    assert mutation_sites("y = xs[-1]") == [MutationSite("const+", 0)]
    assert apply_mutation("y = xs[-1]", MutationSite("const+", 0)) == "y = xs[-2]"
    assert MutationSite("const-", 0) in mutation_sites("y = xs[-2]")
    assert MutationSite("const-", 0) in mutation_sites("y = xs[1]")
    with pytest.raises(ValueError):
        apply_mutation("y = xs[-1]", MutationSite("const-", 0))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
