"""Lucide's AST mutation operators: what each operator writes, the ``ast.walk`` site numbering, docstrings left
alone, a loud refusal of a site the source lacks, and on every reference module a mutant that compiles and differs."""

import pytest

from halo.environments.tasks.coding.lucide.mutations import (
    MutationSite,
    apply_mutation,
    describe_mutation,
    mutation_sites,
    normalized_source,
)
from halo.environments.tasks.coding.lucide.reference_modules import REFERENCE_MODULES


def test_each_operator_writes_its_bug(subtests):
    rows = [
        ("a < b", MutationSite("cmp", 0), "a <= b"),
        ("a <= b", MutationSite("cmp", 0), "a < b"),
        ("a > b", MutationSite("cmp", 0), "a >= b"),
        ("a >= b", MutationSite("cmp", 0), "a > b"),
        ("x + 1", MutationSite("bin", 0), "x - 1"),
        ("x - y", MutationSite("bin", 0), "x + y"),
        ("a and b", MutationSite("bool", 0), "a or b"),
        ("a or b", MutationSite("bool", 0), "a and b"),
        ("not x", MutationSite("not", 0), "x"),
        ("min(a, b)", MutationSite("minmax", 0), "max(a, b)"),
        ("max(a, b)", MutationSite("minmax", 0), "min(a, b)"),
        ("xs[1]", MutationSite("const+", 0), "xs[2]"),
        ("xs[1]", MutationSite("const-", 0), "xs[0]"),
    ]
    for source, site, expected in rows:
        with subtests.test(f"{source} at {site}"):
            assert apply_mutation(source, site) == expected


def test_sites_follow_walk_order_per_operator():
    source = "if a < b < c and not d:\n    y = min(x + 1, 2)"
    assert mutation_sites(source) == [
        MutationSite("bool", 0),
        MutationSite("cmp", 0),
        MutationSite("cmp", 1),
        MutationSite("not", 0),
        MutationSite("minmax", 0),
        MutationSite("bin", 0),
        MutationSite("const+", 0),
        MutationSite("const-", 0),
        MutationSite("const+", 1),
        MutationSite("const-", 1),
    ]
    assert apply_mutation(source, MutationSite("cmp", 1)) == "if a < b <= c and (not d):\n    y = min(x + 1, 2)"
    assert apply_mutation(source, MutationSite("const+", 0)) == "if a < b < c and (not d):\n    y = min(x + 1, 3)"
    assert apply_mutation(source, MutationSite("const-", 1)) == "if a < b < c and (not d):\n    y = min(x + 0, 2)"


def test_operators_leave_other_nodes_alone():
    assert mutation_sites("a == b * c // d % e is not f; flag = True") == []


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
        ("a < b", MutationSite("swap", 0)),
    ]
    for source, site in rows:
        with subtests.test(f"{source} at {site}"):
            with pytest.raises(ValueError, match="names no mutation site"):
                apply_mutation(source, site)


def test_describe_mutation_names_the_changed_line():
    source = "def f(a, b):\n    return a < b"
    assert describe_mutation(source, MutationSite("cmp", 0)) == "line 2: 'return a < b' -> 'return a <= b'"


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
