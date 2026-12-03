"""Lucide's text and parsing reference modules: sources of the specified size whose every line their cases run, fair
seeded generators (short cases, every function drawn, varied outputs, a minority of raising cases), the reference's
behaviour on hand-computed calls, and enough single mutations that the hidden tests detect."""

import ast
import copy
import functools
import random
import sys
from collections import Counter

import pytest

from halo.environments.sandbox.factory import build_sandbox
from halo.environments.tasks.coding.lucide.references.csv_lines import MODULE as CSV_LINES
from halo.environments.tasks.coding.lucide.references.expr_eval import MODULE as EXPR_EVAL
from halo.environments.tasks.coding.lucide.references.markdown_inline import MODULE as MARKDOWN_INLINE
from halo.environments.tasks.coding.lucide.references.template_fill import MODULE as TEMPLATE_FILL
from halo.environments.tasks.coding.lucide.references.text_table import MODULE as TEXT_TABLE
from halo.environments.tasks.coding.lucide.task_generation import list_detectable_bugs
from tests.common.lucide_references import run_reference, unexecuted_lines

_MODULES = {module.name: module for module in (EXPR_EVAL, CSV_LINES, TEXT_TABLE, TEMPLATE_FILL, MARKDOWN_INLINE)}
_DRAWS = 400
_SHORT_DESCRIPTION = 160
_MIN_DETECTABLE_BUGS = 12


def _draws(name: str, seed: int = 0) -> list:
    rng = random.Random(seed)
    return [_MODULES[name].draw_case(rng) for _ in range(_DRAWS)]


@functools.cache
def _cases(name: str) -> tuple:
    return (*_MODULES[name].edge_cases, *_draws(name))


@functools.cache
def _results(name: str) -> tuple:
    return tuple(run_reference(_MODULES[name], list(_cases(name))))


def _public_functions(name: str) -> set[str]:
    tree = ast.parse(_MODULES[name].source)
    return {node.name for node in tree.body if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")}


def _round_trips(value) -> bool:
    return repr(ast.literal_eval(repr(value))) == repr(value)


@pytest.fixture(scope="module")
def session():
    sandbox = build_sandbox(backend="local")
    with sandbox.open_session() as opened:
        yield opened
    sandbox.close()


def test_each_source_compiles_under_a_fair_name_and_size(subtests):
    assert _MODULES
    for name, module in _MODULES.items():
        with subtests.test(name):
            compile(module.source, module.filename, "exec")
            assert module.name not in sys.stdlib_module_names and module.name != "main"
            assert module.kind == "functions"
            assert 150 <= len(module.source.strip().splitlines()) <= 300
            assert 6 <= len(module.edge_cases) <= 12


def test_the_cases_run_every_line_of_the_reference(subtests):
    assert _MODULES
    for name, module in _MODULES.items():
        with subtests.test(name):
            assert unexecuted_lines(module, list(_cases(name))) == []


def test_cases_and_outputs_survive_a_literal_round_trip(subtests):
    assert _MODULES
    for name in _MODULES:
        with subtests.test(name):
            assert all(_round_trips(case) for case in _cases(name))
            outputs = [result for result in _results(name) if not isinstance(result, Exception)]
            assert outputs and all(_round_trips(output) for output in outputs)


def test_running_a_case_leaves_it_unchanged(subtests):
    assert _MODULES
    for name, module in _MODULES.items():
        with subtests.test(name):
            cases = list(_cases(name))
            given = copy.deepcopy(cases)
            run_reference(module, cases)
            assert repr(cases) == repr(given)


def test_a_seed_gives_the_same_draws(subtests):
    assert _MODULES
    for name in _MODULES:
        with subtests.test(name):
            assert repr(_draws(name, seed=3)) == repr(_draws(name, seed=3))
            assert repr(_draws(name, seed=3)) != repr(_draws(name, seed=4))


def test_draws_give_varied_outputs(subtests):
    assert _MODULES
    for name in _MODULES:
        with subtests.test(name):
            draws = _results(name)[len(_MODULES[name].edge_cases) :]
            distinct = {f"!{type(r).__name__}" if isinstance(r, Exception) else repr(r) for r in draws}
            assert len(distinct) >= 40


def test_most_descriptions_are_short(subtests):
    assert _MODULES
    for name, module in _MODULES.items():
        with subtests.test(name):
            lengths = [len(module.describe_case(case)) for case in _draws(name)]
            assert sum(length < _SHORT_DESCRIPTION for length in lengths) * 2 >= len(lengths)


def test_every_public_function_takes_a_fair_share_of_the_draws(subtests):
    assert _MODULES
    for name in _MODULES:
        with subtests.test(name):
            drawn = Counter(case[0] for case in _draws(name))
            assert set(drawn) == _public_functions(name)
            assert min(drawn.values()) >= 0.05 * _DRAWS, drawn


def test_a_minority_of_cases_raise(subtests):
    assert _MODULES
    for name in _MODULES:
        with subtests.test(name):
            results = _results(name)
            raising = sum(isinstance(result, Exception) for result in results)
            assert 0.05 * len(results) <= raising <= 0.25 * len(results), raising


# Expected outputs worked out by hand from the docstrings; an exception class means the call raises it.
_HAND_COMPUTED = (
    ("expr_eval", ("evaluate", ("8 - 3 - 2", {})), 3),
    ("expr_eval", ("evaluate", ("-7 // 2 + -7 % 2 * 10", {})), 6),
    ("expr_eval", ("evaluate", ("2 * (x - 1) // 3", {"x": 9, "unused": 0})), 5),
    ("expr_eval", ("evaluate", ("-2 % 5 - 10 // -4", {})), 6),
    ("expr_eval", ("evaluate", ("--3 - -3", {})), 6),
    ("expr_eval", ("evaluate", ("y * 0", {})), KeyError),
    ("expr_eval", ("evaluate", ("1 // 0 + y", {})), ZeroDivisionError),
    ("expr_eval", ("evaluate", ("q // 0 * w", {})), KeyError),
    ("expr_eval", ("evaluate", ("x - 2x", {"x": 1})), ValueError),
    ("expr_eval", ("evaluate", ("(2)(3)", {})), ValueError),
    ("expr_eval", ("evaluate", ("  ", {})), ValueError),
    (
        "expr_eval",
        ("tokenize", ("007+x_1//2\t",)),
        [("number", "007"), ("operator", "+"), ("name", "x_1"), ("operator", "//"), ("number", "2")],
    ),
    ("expr_eval", ("tokenize", ("x2 2x",)), [("name", "x2"), ("number", "2"), ("name", "x")]),
    ("expr_eval", ("tokenize", ("1 / 2",)), ValueError),
    ("expr_eval", ("variables_used", ("b + a * b - (c // a)",)), ["b", "a", "c"]),
    ("expr_eval", ("variables_used", ("90 % 9",)), []),
    ("csv_lines", ("parse_record", ('a, b ,"c,d"',)), ["a", " b ", "c,d"]),
    ("csv_lines", ("parse_record", ("",)), [""]),
    ("csv_lines", ("parse_record", ('x;"say ""hi""";', ";")), ["x", 'say "hi"', ""]),
    ("csv_lines", ("parse_record", ('  "q"  ,r',)), ["q", "r"]),
    ("csv_lines", ("parse_record", ('"ab"c',)), ValueError),
    ("csv_lines", ("parse_record", ('a,"b"\n',)), ValueError),
    ("csv_lines", ("parse_record", ("a,b", '"')), ValueError),
    ("csv_lines", ("parse_text", ('a,"b\nc"\n\nd\n',)), [["a", "b\nc"], [""], ["d"]]),
    ("csv_lines", ("parse_text", ("",)), []),
    (
        "csv_lines",
        ("parse_text", ('id, name ,"note, long"\n7,"Ann ""A"" Lee"  ,',)),
        [["id", " name ", "note, long"], ["7", 'Ann "A" Lee', ""]],
    ),
    ("csv_lines", ("parse_text", ("x|\n|y", "|")), [["x", ""], ["", "y"]]),
    ("csv_lines", ("parse_text", ('"a\n',)), ValueError),
    ("csv_lines", ("format_record", (["a b", 'say "hi"', "", "x,y", " "],)), 'a b,"say ""hi""",,"x,y", '),
    ("csv_lines", ("format_record", (["p|q", "r"], "|")), '"p|q"|r'),
    ("csv_lines", ("format_record", ([],)), ValueError),
    ("csv_lines", ("format_record", (["a", 3],)), TypeError),
    ("csv_lines", ("select_columns", ("id,name,id\n1,ann,9\n\n2\n", ["id", "name"])), [["1", "ann"], ["2", ""]]),
    ("csv_lines", ("select_columns", ("a;b\n1;2;3\n", ["b", "b"], ";")), [["2", "2"]]),
    ("csv_lines", ("select_columns", ("id,name\n1,ann\n", ["qty"])), KeyError),
    ("csv_lines", ("select_columns", ("", [])), ValueError),
    (
        "text_table",
        ("render_table", ([["name", "qty"], ["apple", "3"]], "lr", None)),
        ["| name  | qty |", "|-------|-----|", "| apple |   3 |"],
    ),
    (
        "text_table",
        ("render_table", ([["ab", "c"], ["abcdef"]], "cc", [4, None])),
        ["|  ab  | c |", "|------|---|", "| abc~ |   |"],
    ),
    ("text_table", ("render_table", ([["", "x"], []], None, [1, 1])), ["|  | x |", "|--|---|", "|  |   |"]),
    ("text_table", ("render_table", ([["long word"], ["ab"]], "r", [5])), ["| long~ |", "|-------|", "|    ab |"]),
    ("text_table", ("render_table", ([["abcd"], ["a"]], "c", None)), ["| abcd |", "|------|", "|  a   |"]),
    ("text_table", ("render_table", ([], "zz", [0])), []),
    ("text_table", ("render_table", ([["a"], ["b", "c"]], None, None)), ValueError),
    ("text_table", ("render_table", ([["a", "b"]], "lx", None)), ValueError),
    ("text_table", ("column_widths", ([["abc", ""], ["a", ""]], [2, None])), [2, 0]),
    ("text_table", ("column_widths", ([["a", 1]],)), TypeError),
    ("text_table", ("column_widths", ([[]],)), ValueError),
    ("text_table", ("split_row", ("|  a | |",)), ["a", ""]),
    ("text_table", ("split_row", ("| -- |---|",)), []),
    ("text_table", ("split_row", ("||",)), [""]),
    ("text_table", ("split_row", ("|a",)), ValueError),
    ("text_table", ("parse_table", (["| a | b |", "|---|---|", "| 1 |   |"],)), [["a", "b"], ["1", ""]]),
    ("text_table", ("parse_table", (["| a |", "| b |"],)), ValueError),
    ("text_table", ("parse_table", (["| a |", "|---|", "|---|"],)), ValueError),
    ("template_fill", ("render", ("Hi {{ user.name | upper }}!", {"user": {"name": "ann"}})), "Hi ANN!"),
    (
        "template_fill",
        ("render", ("{{ a|default:none }}/{{ b|default }}/{{ c | default:x }}", {"b": " ", "c": 0})),
        "none//x",
    ),
    (
        "template_fill",
        ("render", ("{% if a %}A{% if not b %}B{% else %}C{% endif %}{% else %}D{% endif %}", {"a": [0], "b": "  "})),
        "AB",
    ),
    ("template_fill", ("render", ("\\{{ x }} \\}} {x} \\q", {"x": 1})), "{{ x }} }} {x} \\q"),
    (
        "template_fill",
        ("render", ("{{ t | join: - }} {{ t|length }} {{ f }}", {"t": ["a", 2, None], "f": False})),
        "a -2 - 3 false",
    ),
    ("template_fill", ("render", ("{% if no %}{{ missing }}{% endif %}{{ n }}", {"n": None})), ""),
    ("template_fill", ("render", ("{{ n|default:zero|upper }}{% if not %}N{% endif %}", {"n": 0, "not": 1})), "ZERON"),
    ("template_fill", ("render", ("{{ f|upper }}{{ t|join }}", {"f": True, "t": []})), "TRUE"),
    ("template_fill", ("render", ("{% if no %}{% for %}{% endif %}", {})), ValueError),
    ("template_fill", ("render", ("{% if a %}x{% else %}y{% else %}z{% endif %}", {})), ValueError),
    ("template_fill", ("render", ("{{ a | default :x }}", {"a": 1})), ValueError),
    ("template_fill", ("render", ("a {{ b", {})), ValueError),
    ("template_fill", ("render", ("{{ user.name }}", {"user": "ann"})), KeyError),
    ("template_fill", ("render", ("{{ x | upper | default:y }}", {})), KeyError),
    ("template_fill", ("render", ("{{ count | length }}", {"count": 3})), TypeError),
    ("template_fill", ("render", ("{{ t | join }}{{ t }}", {"t": [1]})), TypeError),
    ("template_fill", ("lookup", ({"a": {"b": None}}, "a.b")), None),
    ("template_fill", ("lookup", ({"a": 1}, "a..b")), ValueError),
    (
        "template_fill",
        ("referenced_names", ("{{b}}{% if not a %}{{ b|upper }}{% else %}{{c}}{% endif %}{{a}}",)),
        ["b", "a", "c"],
    ),
    ("markdown_inline", ("to_html", ("*a **b** c*",)), "<em>a <strong>b</strong> c</em>"),
    ("markdown_inline", ("to_html", ("**a *b* c**",)), "<strong>a <em>b</em> c</strong>"),
    ("markdown_inline", ("to_html", ("*a **b* c**",)), "<em>a **b</em> c**"),
    ("markdown_inline", ("to_html", ("***x***",)), "<strong>*x</strong>*"),
    ("markdown_inline", ("to_html", ("**a*b**",)), "<strong>a*b</strong>"),
    (
        "markdown_inline",
        ("to_html", ('`<*b*>` & [**k**](a&b"c) \\* \\q',)),
        '<code>&lt;*b*&gt;</code> &amp; <a href="a&amp;b&quot;c"><strong>k</strong></a> * \\q',
    ),
    ("markdown_inline", ("to_html", ("[a\\]b](u) [x] (y) ``",)), '<a href="u">a]b</a> [x] (y) <code></code>'),
    ("markdown_inline", ("to_html", ("a < b > c & `d`",)), "a &lt; b &gt; c &amp; <code>d</code>"),
    ("markdown_inline", ("to_html", ("`a` b `c",)), "<code>a</code> b `c"),
    ("markdown_inline", ("to_html", ("\\\\*x*",)), "\\<em>x</em>"),
    ("markdown_inline", ("to_plain", ("[*t*](u) **open `c*` \\\\",)), "t **open c* \\"),
    ("markdown_inline", ("to_plain", ("****",)), ""),
    ("markdown_inline", ("to_plain", ("[x](y",)), "[x](y"),
    ("markdown_inline", ("list_links", ("**[a](1)** [[b](2)",)), [("a", "1"), ("[b", "2")]),
    ("markdown_inline", ("list_links", ("*[a*b](u)*",)), [("a*b", "u")]),
    ("markdown_inline", ("list_links", ("a\nb",)), ValueError),
    ("markdown_inline", ("to_html", (None,)), TypeError),
)


def test_reference_behaviour_on_hand_computed_calls(subtests):
    assert Counter(name for name, _, _ in _HAND_COMPUTED).keys() == _MODULES.keys()
    assert min(Counter(name for name, _, _ in _HAND_COMPUTED).values()) >= 8
    for name, case, expected in _HAND_COMPUTED:
        module = _MODULES[name]
        with subtests.test(module.describe_case(case)):
            (result,) = run_reference(module, [case])
            if isinstance(expected, type) and issubclass(expected, Exception):
                assert type(result) is expected, result
            else:
                assert result == expected


def test_each_module_offers_enough_detectable_bugs(session, subtests):
    assert _MODULES
    for name, module in _MODULES.items():
        with subtests.test(name):
            assert len(list_detectable_bugs(session, module, random.Random(0))) >= _MIN_DETECTABLE_BUGS


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
