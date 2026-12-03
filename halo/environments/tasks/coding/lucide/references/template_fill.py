"""Lucide reference module ``template_fill``: a small template engine filled from a context dict."""

import random
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import ReferenceModule

_SOURCE = r'''
"""A small template engine: text with substitution tags and if blocks, filled from a context dict.

Reading a template from left to right:
- a backslash followed by "{" or "}" stands for that brace alone, which then starts no tag; any other backslash is
  an ordinary character;
- "{{" starts a substitution tag, which ends at the next "}}"; "{%" starts a block tag, which ends at the next "%}";
  a tag with no end raises ValueError;
- every other character, "}}" and "%}" included, is literal text.
The whole template is read and checked before anything is rendered, so a template error (ValueError) is raised even
from a branch that would not be rendered. Errors that depend on the context (KeyError, TypeError) come only from
what is rendered, the first one in reading order raising.

Names. A name is one or more keys joined by "." ("user.address.city"); a key is a non-empty run of ASCII letters,
digits and "_". Any other name ("", "a..b", ".a", "first name") is a template error. A name is looked up from the
context one key at a time: the current value must be a dict holding the key, or the name is missing.

Values as text: a str is itself, True is "true", False is "false", None is "", an int is written in decimal; any
other value (a list, a dict, a float) cannot be written and raises TypeError.

Truth: a missing name, None, False, 0, a str that is empty or made only of spaces, an empty list and an empty dict
are false; every other value is true.

Substitution tags. The text between "{{" and "}}" is split at every "|" and each part loses its leading and
trailing spaces. The first part is the name; each later part is a filter, applied left to right to the result of
the one before. A filter part is a filter name, optionally followed by ":" and an argument, which is the rest of the
part, taken as is. Filters:
- upper: the value as text, upper-cased.
- default: the argument (the empty string without ":") when the value is missing or false, otherwise the value.
- join: the items of a list, each as text, joined with the argument (", " without ":"); TypeError for a value that
  is not a list.
- length: the length of a str (its number of characters), a list or a dict (its number of items), as an int;
  TypeError for any other value.
An unknown filter name, a space before the ":" included ("default :x"), and an argument given to upper or length
are template errors. A filter other than default applied to a missing value, and a missing value left at the end of
the filters, raise KeyError with the name. The tag renders the final value as text.

Block tags. The text between "{%" and "%}" is split at runs of whitespace into words. The tags are
"{% if NAME %}", "{% if not NAME %}", "{% else %}" and "{% endif %}" ("{% if not %}" tests the name "not"). An if
renders its first branch when the name's value is true (false with not), and otherwise its else branch, which may
be absent. Ifs nest. Template errors: an empty block tag, an unknown first word, a wrong number of words, an else or
endif with no open if, a second else in one if, and an if never closed by an endif.
"""

_KEY_CHARACTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"
_FILTERS = ("upper", "default", "join", "length")
_FILTERS_WITHOUT_ARGUMENT = ("upper", "length")
_MISSING = object()


def _check_name(name):
    for key in name.split("."):
        if not key or any(ch not in _KEY_CHARACTERS for ch in key):
            raise ValueError(f"invalid name {name!r}")
    return name


def _tokenize(template):
    """The template as ("text", str), ("substitution", inner text) and ("block", inner text) tokens."""
    tokens = []
    text = []
    resume = 0
    for position, character in enumerate(template):
        if position < resume:
            continue
        pair = template[position : position + 2]
        if character == "\\" and position + 1 < len(template) and template[position + 1] in "{}":
            text.append(template[position + 1])
            resume = position + 2
        elif pair == "{{" or pair == "{%":
            end = template.find("}}" if pair == "{{" else "%}", position + 2)
            if end < 0:
                raise ValueError(f"a {pair!r} tag is never closed")
            if text:
                tokens.append(("text", "".join(text)))
                text = []
            tokens.append(("substitution" if pair == "{{" else "block", template[position + 2 : end]))
            resume = end + 2
        else:
            text.append(character)
    if text:
        tokens.append(("text", "".join(text)))
    return tokens


def _parse_substitution(inner):
    parts = [part.strip(" ") for part in inner.split("|")]
    filters = []
    for part in parts[1:]:
        filter_name, colon, argument = part.partition(":")
        if filter_name not in _FILTERS:
            raise ValueError(f"unknown filter {filter_name!r}")
        if colon and filter_name in _FILTERS_WITHOUT_ARGUMENT:
            raise ValueError(f"the {filter_name} filter takes no argument")
        filters.append((filter_name, argument if colon else None))
    return ("substitution", _check_name(parts[0]), filters)


def _open_body(root, open_ifs):
    if not open_ifs:
        return root
    node, in_else = open_ifs[-1]
    return node[4] if in_else else node[3]


def _parse(template):
    """The template as a list of nodes: ("text", str), ("substitution", name, filters) and
    ("if", negated, name, first branch, else branch)."""
    root = []
    open_ifs = []
    for kind, content in _tokenize(template):
        if kind == "text":
            _open_body(root, open_ifs).append(("text", content))
            continue
        if kind == "substitution":
            _open_body(root, open_ifs).append(_parse_substitution(content))
            continue
        words = content.split()
        if not words:
            raise ValueError("empty block tag")
        if words[0] == "if":
            negated = len(words) == 3 and words[1] == "not"
            if len(words) != (3 if negated else 2):
                raise ValueError(f"malformed if tag {content!r}")
            node = ("if", negated, _check_name(words[-1]), [], [])
            _open_body(root, open_ifs).append(node)
            open_ifs.append((node, False))
        elif words[0] == "else" or words[0] == "endif":
            if len(words) > 1:
                raise ValueError(f"malformed {words[0]} tag {content!r}")
            if not open_ifs:
                raise ValueError(f"{words[0]} with no open if")
            node, in_else = open_ifs.pop()
            if words[0] == "else":
                if in_else:
                    raise ValueError("a second else in one if")
                open_ifs.append((node, True))
        else:
            raise ValueError(f"unknown block tag {words[0]!r}")
    if open_ifs:
        raise ValueError("an if is never closed")
    return root


def _find(context, name):
    value = context
    for key in name.split("."):
        if not isinstance(value, dict) or key not in value:
            return _MISSING
        value = value[key]
    return value


def _is_true(value):
    if value is _MISSING:
        return False
    if isinstance(value, str):
        return value.strip(" ") != ""
    return bool(value)


def _as_text(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    if isinstance(value, (str, int)):
        return str(value)
    raise TypeError(f"cannot write a {type(value).__name__}")


def _apply_filter(value, filter_name, argument, name):
    if filter_name == "default":
        if _is_true(value):
            return value
        return "" if argument is None else argument
    if value is _MISSING:
        raise KeyError(name)
    if filter_name == "upper":
        return _as_text(value).upper()
    if filter_name == "length":
        if not isinstance(value, (str, list, dict)):
            raise TypeError(f"length of a {type(value).__name__}")
        return len(value)
    if not isinstance(value, list):
        raise TypeError(f"join of a {type(value).__name__}")
    separator = ", " if argument is None else argument
    return separator.join(_as_text(item) for item in value)


def _render(nodes, context, out):
    for node in nodes:
        if node[0] == "text":
            out.append(node[1])
        elif node[0] == "substitution":
            _, name, filters = node
            value = _find(context, name)
            for filter_name, argument in filters:
                value = _apply_filter(value, filter_name, argument, name)
            if value is _MISSING:
                raise KeyError(name)
            out.append(_as_text(value))
        elif _is_true(_find(context, node[2])) != node[1]:
            _render(node[3], context, out)
        else:
            _render(node[4], context, out)


def render(template, context):
    """The text of ``template`` filled from the dict ``context``, following the module docstring."""
    nodes = _parse(template)
    out = []
    _render(nodes, context, out)
    return "".join(out)


def lookup(context, name):
    """The value of ``name`` in the dict ``context``. Raises ValueError for an invalid name, then KeyError (with
    ``name``) when it is missing. A key that holds None is present: its value is None."""
    value = _find(context, _check_name(name))
    if value is _MISSING:
        raise KeyError(name)
    return value


def _collect_names(nodes, names):
    for node in nodes:
        if node[0] == "text":
            continue
        name = node[1] if node[0] == "substitution" else node[2]
        if name not in names:
            names.append(name)
        if node[0] == "if":
            _collect_names(node[3], names)
            _collect_names(node[4], names)


def referenced_names(template):
    """The names ``template`` uses in its substitution and if tags, each once, in the order of their first
    appearance in the text, every branch included. Needs no context; raises ValueError on a template error."""
    names = []
    _collect_names(_parse(template), names)
    return names
'''

_PRESENT = ("user.name", "user.tags", "user.address.city", "count", "zero", "flag", "off", "blank", "empty", "none")
_ABSENT = ("user.age", "nope", "count.x", "user.address.zip")
_FILTER_PARTS = ("upper", "default:none", "default", "default:-", "join", "join: / ", "length", "default:0")
# Substitutions that render without error on every context _draw_context gives.
_SAFE_SUBSTITUTIONS = (
    "user.name",
    "user.name|upper",
    "user.name | length",
    "user.name|default:anon|upper",
    "user.tags|join",
    "user.tags | join: / ",
    "user.tags|length",
    "user.tags|default:none|length",
    "user.address.city|default:?",
    "count",
    "count|default:none",
    "zero|default",
    "flag",
    "flag|upper",
    "off|default:no",
    "blank",
    "blank|default:-",
    "none",
    "none|default:0|length",
    "empty|length",
    "user.age|default:n/a",
    "nope|default",
    "count.x | default:0 | upper",
)
_LITERALS = ("Hi ", "a", ", ", "!", " ", "x}y", "}}", "%}", "\\{", "\\}", "\\n", "{x}", "50%")
_BROKEN = (
    "{{ name ",
    "{% if a %}",
    "{% endif %}",
    "{% else %}",
    "{% for a %}",
    "{% %}",
    "{{ a | lower }}",
    "{{ a..b }}",
    "{{ count | upper:x }}",
    "{% if a b %}",
    "{% if not a b %}",
    "{% if a %}{% else x %}{% endif %}",
    "{% if a %}x{% else %}y{% else %}z{% endif %}",
    "{{}}",
    "{{ a | default :x }}",
)


def _draw_context(rng: random.Random, mentioned: str) -> dict[str, Any]:
    """A context holding the top-level keys whose name occurs in ``mentioned``, so a case stays short to quote."""
    full = {
        "user": {
            "name": rng.choice(["ann", "Bo", "", "  ", "Zoë"]),
            "tags": rng.choice([[], ["a"], ["a", "b", 3], [True, None]]),
            "address": rng.choice([{"city": "Lyon"}, {"city": ""}, {}, "none"]),
        },
        "count": rng.choice([0, 1, 7, -2]),
        "zero": 0,
        "flag": rng.choice([True, False]),
        "off": False,
        "blank": rng.choice(["  ", "", " x "]),
        "empty": rng.choice([[], {}, ""]),
        "none": None,
    }
    return {key: value for key, value in full.items() if key in mentioned}


def _draw_substitution(rng: random.Random) -> str:
    if rng.random() < 0.94:
        inner = rng.choice(_SAFE_SUBSTITUTIONS)
    else:
        name = rng.choice(_PRESENT + _ABSENT)
        inner = "|".join([name, *(rng.choice(_FILTER_PARTS) for _ in range(rng.randint(0, 2)))])
    pad = rng.choice(["", " ", "  "])
    return "{{" + pad + inner + pad + "}}"


def _draw_template(rng: random.Random, depth: int) -> str:
    pieces = []
    for _ in range(rng.randint(1, 3)):
        roll = rng.random()
        if roll < 0.35:
            pieces.append(rng.choice(_LITERALS))
        elif roll < 0.7 or depth <= 0:
            pieces.append(_draw_substitution(rng))
        else:
            condition = rng.choice(_PRESENT + _ABSENT)
            negation = "not " if rng.random() < 0.3 else ""
            body = "{% if " + negation + condition + " %}" + _draw_template(rng, depth - 1)
            if rng.random() < 0.5:
                body += "{%else%}" + _draw_template(rng, depth - 1)
            pieces.append(body + "{% endif %}")
    return "".join(pieces)


def _draw_case(rng: random.Random) -> Any:
    roll = rng.random()
    template = _draw_template(rng, rng.choice([0, 1, 1, 2]))
    if rng.random() < 0.1:
        template += rng.choice(_BROKEN)
    if roll < 0.6:
        return ("render", (template, _draw_context(rng, template)))
    if roll < 0.8:
        return ("referenced_names", (template,))
    if rng.random() < 0.75:
        name = rng.choice((*_PRESENT, "user", "user.address"))
    else:
        name = rng.choice((*_ABSENT, "", "a..b", "user.", "first name"))
    return ("lookup", (_draw_context(rng, name + " " + rng.choice(_PRESENT)), name))


MODULE = ReferenceModule(
    name="template_fill",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ("render", ("Hi {{ user.name | upper }}!", {"user": {"name": "ann"}})),
        ("render", ("{{ a|default:none }}/{{ b|default }}/{{ c | default:x }}", {"b": " ", "c": 0})),
        ("render", ("{% if a %}A{% if not b %}B{% else %}C{% endif %}{% else %}D{% endif %}", {"a": [0], "b": "  "})),
        ("render", ("\\{{ x }} \\}} {x} \\q", {"x": 1})),
        ("render", ("{{ t | join: - }} {{ t|length }} {{ f }}", {"t": ["a", 2, None], "f": False})),
        ("render", ("{% if no %}{{ missing }}{% endif %}{{ n }}", {"n": None})),
        ("render", ("{% if no %}{% for %}{% endif %}", {})),
        ("render", ("{{ t | join }}{{ t }}", {"t": [1]})),
        ("render", ("{{ count | length }}", {"count": 3})),
        ("lookup", ({"a": {"b": None}}, "a.b")),
        ("lookup", ({"a": 1}, "a..b")),
        ("referenced_names", ("{{b}}{% if not a %}{{ b|upper }}{% else %}{{c}}{% endif %}{{a}}",)),
    ),
    split="train",
)
