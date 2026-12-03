"""Lucide reference module ``expr_eval``: integer arithmetic expressions over named variables."""

import random
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import ReferenceModule

_SOURCE = r'''
"""Integer arithmetic expressions over named variables: tokenizing, parsing and evaluating them.

An expression is text made of tokens, which spaces and tab characters may separate but need not:
- a number is a maximal run of the ASCII digits 0 to 9, read in base 10; leading zeros are allowed ("007" is 7);
- a name is an ASCII letter or "_" followed by a maximal run of ASCII letters, digits and "_";
- an operator is one of "+", "-", "*", "//", "%", "(" and ")".
Any other character, a single "/" included, is not part of the language.

Grammar, from the loosest binding to the tightest:
    expression := term (("+" | "-") term)*
    term       := unary (("*" | "//" | "%") unary)*
    unary      := "-" unary | atom
    atom       := number | name | "(" expression ")"
Binary operators are left-associative: "8 - 3 - 2" is (8 - 3) - 2 and "100 // 10 // 3" is (100 // 10) // 3.
Unary minus binds tighter than every binary operator: "-7 // 2" is (-7) // 2 and "-2 * 3" is (-2) * 3; it may be
repeated ("--3" is 3). There is no unary plus. "//" and "%" follow Python's floor semantics: -7 // 2 is -4 and
-7 % 2 is 1.
"""

import re

_TOKEN = re.compile(r"[ \t]+|[0-9]+|[A-Za-z_][A-Za-z0-9_]*|//|[-+*%()]")
_OPERATORS = ("+", "-", "*", "//", "%", "(", ")")
_ADDITIVE = ("+", "-")
_MULTIPLICATIVE = ("*", "//", "%")


def tokenize(text):
    """The tokens of ``text``, in order, as a list of (kind, text) tuples.

    kind is "number", "name" or "operator" and text is the token exactly as written ("007" stays "007"). Spaces and
    tabs produce no token, so an empty or blank text gives []. Tokens need no separator: "2x" gives a number then a
    name, and "x2" is one name. Raises ValueError at the first character that starts no token: a single "/" (as in
    "1 / 2" or "///"), ".", a newline or any other character outside the language.
    """
    tokens = []
    position = 0
    while position < len(text):
        match = _TOKEN.match(text, position)
        if match is None:
            raise ValueError(f"unexpected character {text[position]!r} at index {position}")
        piece = match.group()
        position = match.end()
        if piece[0] == " " or piece[0] == "\t":
            continue
        if "0" <= piece[0] <= "9":
            tokens.append(("number", piece))
        elif piece in _OPERATORS:
            tokens.append(("operator", piece))
        else:
            tokens.append(("name", piece))
    return tokens


class _Parser:
    """Recursive-descent parser over a token list. A tree node is ("number", int), ("name", str),
    ("negate", node) or ("binary", operator, left, right)."""

    def __init__(self, tokens):
        self.tokens = tokens
        self.position = 0

    def parse(self):
        if not self.tokens:
            raise ValueError("empty expression")
        node = self._expression()
        if self.position < len(self.tokens):
            raise ValueError(f"unexpected {self.tokens[self.position][1]!r} after a complete expression")
        return node

    def _peek(self):
        if self.position < len(self.tokens):
            return self.tokens[self.position]
        return ("end", "")

    def _advance(self):
        token = self._peek()
        self.position += 1
        return token

    def _at(self, symbols):
        kind, text = self._peek()
        return kind == "operator" and text in symbols

    def _expression(self):
        node = self._term()
        while self._at(_ADDITIVE):
            operator = self._advance()[1]
            node = ("binary", operator, node, self._term())
        return node

    def _term(self):
        node = self._unary()
        while self._at(_MULTIPLICATIVE):
            operator = self._advance()[1]
            node = ("binary", operator, node, self._unary())
        return node

    def _unary(self):
        if self._at(("-",)):
            self._advance()
            return ("negate", self._unary())
        return self._atom()

    def _atom(self):
        kind, text = self._advance()
        if kind == "number":
            return ("number", int(text))
        if kind == "name":
            return ("name", text)
        if kind == "operator" and text == "(":
            node = self._expression()
            if not self._at((")",)):
                raise ValueError("missing ')'")
            self._advance()
            return node
        if kind == "end":
            raise ValueError("the expression ends where an operand must start")
        raise ValueError(f"unexpected {text!r} where an operand must start")


def _parse(text):
    return _Parser(tokenize(text)).parse()


def _value(node, variables):
    kind = node[0]
    if kind == "number":
        return node[1]
    if kind == "name":
        return variables[node[1]]
    if kind == "negate":
        return -_value(node[1], variables)
    operator = node[1]
    left = _value(node[2], variables)
    right = _value(node[3], variables)
    if operator == "+":
        return left + right
    if operator == "-":
        return left - right
    if operator == "*":
        return left * right
    if operator == "//":
        return left // right
    return left % right


def evaluate(text, variables):
    """The value (an int) of the expression ``text``, each name taking its value from the dict ``variables``.

    The whole text is parsed before anything is evaluated, so a syntax error raises ValueError even where evaluating
    would also fail. Syntax errors: an empty or blank text; a character tokenize refuses; an operator or the end of
    the text where an operand must start ("* 2", "2 +", "2 * * 3", "()", "-"); an opening parenthesis with no
    matching ")" ("(1 + 2"); a token left over after a complete expression ("1 + 2)", "2 3", "2 (3)", "x y", "2x").
    Evaluation then runs left to right: the left operand of a binary operator is evaluated completely before its
    right operand, and the first failure raises. A name missing from ``variables`` raises KeyError with that name;
    "//" or "%" with a right operand equal to 0 raises ZeroDivisionError. No operand is skipped: "x * 0" raises
    KeyError when x is missing. Entries of ``variables`` the expression does not use are ignored.
    """
    return _value(_parse(text), variables)


def _collect_names(node, names):
    kind = node[0]
    if kind == "name":
        if node[1] not in names:
            names.append(node[1])
    elif kind == "negate":
        _collect_names(node[1], names)
    elif kind == "binary":
        _collect_names(node[2], names)
        _collect_names(node[3], names)


def variables_used(text):
    """The names the expression ``text`` uses, each once, in the order of their first appearance in the text.

    A number-only expression gives []. Needs no values and never raises KeyError or ZeroDivisionError; raises
    ValueError on a syntax error, exactly where evaluate does.
    """
    names = []
    _collect_names(_parse(text), names)
    return names
'''

_NAMES = ("a", "b", "x", "z", "n1", "Z", "A_2", "_t", "total", "y9")
_BAD_CHARACTERS = ("/", ".", "$", "^", "=", "\n", "&")


def _draw_spacing(rng: random.Random) -> str:
    return rng.choice(["", "", " ", " ", " ", "  ", "\t"])


def _draw_number(rng: random.Random) -> str:
    return rng.choice([str(rng.randint(0, 12)), str(rng.randint(0, 99)), "0", "9", "90", "007", "09", str(10**12)])


def _draw_expression(rng: random.Random, depth: int) -> str:
    roll = rng.random()
    if depth <= 0 or roll < 0.3:
        return _draw_number(rng) if rng.random() < 0.5 else rng.choice(_NAMES)
    if roll < 0.42:
        return "-" + _draw_spacing(rng) + _draw_expression(rng, depth - 1)
    if roll < 0.55:
        inner = _draw_expression(rng, depth - 1)
        return "(" + _draw_spacing(rng) + inner + _draw_spacing(rng) + ")"
    operator = rng.choice(["+", "-", "*", "//", "%", "+", "-", "*"])
    left, right = _draw_expression(rng, depth - 1), _draw_expression(rng, depth - 1)
    return left + _draw_spacing(rng) + operator + _draw_spacing(rng) + right


def _break_syntax(rng: random.Random, text: str) -> str:
    """``text`` with one damage that usually, not always, makes it invalid."""
    roll = rng.random()
    cut = rng.randint(0, len(text))
    if roll < 0.25:
        return text[:cut] + rng.choice(_BAD_CHARACTERS) + text[cut:]
    if roll < 0.45:
        return text + rng.choice([" +", ")", " 2", " (", "*", " x"])
    if roll < 0.6:
        return rng.choice(["(", "*", "+", "2 ", ")"]) + text
    if roll < 0.75:
        return text[:cut] + text[cut + 1 :]
    return rng.choice(["", "  ", "()", "-", "2 + * 3", "(1 + 2", "1 + 2)", "2x", "x y", "1 // 2 //", "--", "1 // (2"])


def _draw_text(rng: random.Random) -> str:
    text = _draw_expression(rng, rng.choice([1, 1, 2, 2, 3, 4]))
    return _break_syntax(rng, text) if rng.random() < 0.08 else text


def _draw_variables(rng: random.Random, text: str) -> dict[str, int]:
    used = [name for name in _NAMES if name in text]
    variables = {name: rng.choice([rng.randint(-9, 12), rng.randint(1, 5)]) for name in used}
    if used and rng.random() < 0.06:
        del variables[rng.choice(used)]
    for name in rng.sample(_NAMES, rng.randint(0, 2)):
        variables.setdefault(name, rng.randint(-3, 3))
    return variables


def _draw_case(rng: random.Random) -> Any:
    roll = rng.random()
    text = _draw_text(rng)
    if roll < 0.28:
        return ("tokenize", (text,))
    if roll < 0.75:
        return ("evaluate", (text, _draw_variables(rng, text)))
    return ("variables_used", (text,))


MODULE = ReferenceModule(
    name="expr_eval",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ("evaluate", ("8 - 3 - 2", {})),
        ("evaluate", ("-7 // 2 + -7 % 2 * 10", {})),
        ("evaluate", ("2 * (x - 1) // 3", {"x": 9, "unused": 0})),
        ("evaluate", ("y * 0", {})),
        ("evaluate", ("1 // 0 + y", {})),
        ("evaluate", ("(1 + 2", {})),
        ("evaluate", ("--3 - -3", {})),
        ("tokenize", ("007+x_1//2\t",)),
        ("tokenize", ("1 / 2",)),
        ("tokenize", (" \t ",)),
        ("variables_used", ("b + a * b - (c // a)",)),
        ("variables_used", ("90 % 9",)),
    ),
    split="train",
)
