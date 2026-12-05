"""Reference module ``text_cursor``: A text cursor that tokenizes a string into four kinds of tokens. Drafted by
deepseek-ai/DeepSeek-V4-Pro-0813."""

import random
import string
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import (
    METHOD_CALLS_RUN_SOURCE,
    ModuleOrigin,
    ReferenceModule,
    describe_method_calls,
)

_SOURCE = r'''
"""A text cursor that tokenizes a string into four kinds of tokens.

The token kinds are:

* ``"word"``  -- a maximal run of ASCII letters ``A-Z`` and ``a-z``
* ``"num"``   -- a maximal run of ASCII digits ``0-9``
* ``"space"`` -- a maximal run of characters for which Python's ``str.isspace()``
  returns True (for example ``" "``, ``"\\t"`` and ``"\\n"``)
* ``"punct"`` -- a maximal run of every other character: punctuation, symbols,
  underscores, and also non-ASCII characters

A token is returned as a 4-tuple ``(kind, lexeme, start, end)`` where
``lexeme == text[start:end]``, ``start`` is the index of the token's first
character, and ``end`` is one past its last character.  At or past the end of
the string the next-token methods return ``None``.

The cursor keeps an integer read position.  ``next_token`` advances it;
``peek_token`` reads without moving it; several other methods read or change
the position as described below.
"""

_ASCII_LOWER = "abcdefghijklmnopqrstuvwxyz"
_ASCII_UPPER = _ASCII_LOWER.upper()
_ASCII_LETTERS = _ASCII_LOWER + _ASCII_UPPER
_DIGITS = "0123456789"


def _kind_of_char(char):
    """Return the token kind of a single character."""
    if char in _ASCII_LETTERS:
        return "word"
    if char in _DIGITS:
        return "num"
    if char.isspace():
        return "space"
    return "punct"


def _next_token_from(text, start):
    """Return the token beginning at ``text[start:]``, or ``None``."""
    if start >= len(text):
        return None
    kind = _kind_of_char(text[start])
    end = start + 1
    while end < len(text) and _kind_of_char(text[end]) == kind:
        end += 1
    return (kind, text[start:end], start, end)


class TextCursor:
    """A read cursor over a string.

    The cursor starts at position 0.  It never changes the string itself;
    only the read position changes.
    """

    def __init__(self, text):
        """Create a cursor over ``text``.

        ``text`` must be a ``str``.  Raises ``TypeError`` when it is not.
        The initial read position is 0.
        """
        if not isinstance(text, str):
            raise TypeError(f"text must be a str, got {type(text).__name__}")
        self._text = text
        self._pos = 0

    def peek_token(self):
        """Return the next token without moving the read position.

        At or past the end of the string, return ``None``.
        """
        return _next_token_from(self._text, self._pos)

    def next_token(self):
        """Return the next token and advance the read position to its end.

        At or past the end of the string, return ``None`` and leave the
        read position unchanged.
        """
        token = self.peek_token()
        if token is not None:
            self._pos = token[3]
        return token

    def remaining(self):
        """Return the substring from the current read position to the end."""
        return self._text[self._pos:]

    def position(self):
        """Return the current read position as an integer index."""
        return self._pos

    def skip_spaces(self):
        """Advance past any space tokens at the current position.

        The return value is the number of space characters skipped, not the
        number of tokens.  The position is left at the first non-space token,
        or at the end of the string if only spaces remain.  A starting position
        that is not at a space token skips nothing and returns 0.
        """
        skipped = 0
        while True:
            token = self.peek_token()
            if token is None or token[0] != "space":
                return skipped
            skipped += token[3] - token[2]
            self._pos = token[3]

    def tokens(self):
        """Return every token from the current position to the end, in order.

        The cursor is advanced to the end of the string.  If already at the
        end, the returned list is empty.
        """
        result = []
        while True:
            token = self.next_token()
            if token is None:
                return result
            result.append(token)

    def reset(self):
        """Move the read position back to 0 and return ``None``."""
        self._pos = 0
        return None
'''


_KINDS = ("word", "num", "space", "punct")


def _piece(rng: random.Random, kind: str) -> str:
    if kind == "word":
        return "".join(rng.choice(string.ascii_letters) for _ in range(rng.randint(1, 6)))
    if kind == "num":
        return "".join(rng.choice(string.digits) for _ in range(rng.randint(1, 5)))
    if kind == "space":
        return "".join(rng.choice(string.whitespace) for _ in range(rng.randint(1, 4)))
    return "".join(rng.choice(string.punctuation + "«»") for _ in range(rng.randint(1, 4)))


def _text(rng: random.Random, bad: bool) -> str:
    """Draw a random text value; bad=True draws a non-string for the constructor."""
    if bad:
        return rng.choice((0, [1], None, (1, 2)))
    roll = rng.random()
    if roll < 0.07:
        return ""
    if roll < 0.14:
        return "".join(rng.choice(string.whitespace) for _ in range(rng.randint(1, 6)))

    parts = []
    last_kind = None
    for _ in range(rng.randint(1, 8)):
        if last_kind is None or rng.random() < 0.45:
            kind = rng.choice(_KINDS)
        else:
            kind = rng.choice([k for k in _KINDS if k != last_kind])
        parts.append(_piece(rng, kind))
        last_kind = kind
    return "".join(parts)


def _calls(rng: random.Random) -> list:
    once = [
        ("peek_token", ()),
        ("next_token", ()),
        ("remaining", ()),
        ("position", ()),
        ("skip_spaces", ()),
        ("tokens", ()),
        ("reset", ()),
    ]
    calls = once[:]
    rng.shuffle(calls)
    for _ in range(rng.randint(0, 4)):
        calls.append(rng.choice(once))
    rng.shuffle(calls)
    return calls


def _draw_case(rng: random.Random) -> Any:
    bad = rng.random() < 0.10
    text = _text(rng, bad)
    calls = _calls(rng)
    return ("TextCursor", (text,), calls)


MODULE = ReferenceModule(
    name="text_cursor",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        (
            "TextCursor",
            ("",),
            [
                ("peek_token", ()),
                ("next_token", ()),
                ("remaining", ()),
                ("position", ()),
                ("skip_spaces", ()),
                ("tokens", ()),
            ],
        ),
        ("TextCursor", ("  \n\t ",), [("skip_spaces", ()), ("position", ()), ("next_token", ())]),
        ("TextCursor", ("abc123",), [("next_token", ()), ("next_token", ()), ("position", ()), ("remaining", ())]),
        ("TextCursor", ("a1 b2",), [("tokens", ()), ("remaining", ()), ("position", ())]),
        ("TextCursor", ("  hi  ",), [("skip_spaces", ()), ("next_token", ()), ("skip_spaces", ()), ("position", ())]),
        (
            "TextCursor",
            ("A1 b2 C3",),
            [("peek_token", ()), ("peek_token", ()), ("next_token", ()), ("skip_spaces", ()), ("remaining", ())],
        ),
        ("TextCursor", ("word, word",), [("tokens", ()), ("reset", ()), ("tokens", ())]),
        ("TextCursor", (123,), [("peek_token", ())]),
        (
            "TextCursor",
            ("\tword\n123!?",),
            [("next_token", ()), ("next_token", ()), ("next_token", ()), ("next_token", ()), ("next_token", ())],
        ),
        (
            "TextCursor",
            ("a 1, b 2!",),
            [("peek_token", ()), ("next_token", ()), ("skip_spaces", ()), ("remaining", ()), ("tokens", ())],
        ),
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
