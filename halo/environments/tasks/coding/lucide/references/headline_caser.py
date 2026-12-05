"""Reference module ``headline_caser``: Headline casing with user-defined small words and acronyms. Drafted by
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

_SOURCE = '''
"""Headline casing with user-defined small words and acronyms.

A word is a non-empty run of ASCII letters (a-z and A-Z only); every other
character, including digits, spaces, punctuation and non-ASCII letters, is a
separator and is copied unchanged. The public class HeadlineCaser owns the
casing state and applies it to text.
"""

import re


def _default_small_words():
    return {
        "a", "an", "the", "and", "but", "or", "nor", "for", "yet", "so",
        "at", "by", "in", "of", "on", "to", "up", "as", "it"
    }


def _require_word(word):
    if not isinstance(word, str) or word == "":
        raise ValueError(f"expected a non-empty word of ASCII letters, got {word!r}")
    for char in word:
        if not ("A" <= char <= "Z" or "a" <= char <= "z"):
            raise ValueError(f"expected a non-empty word of ASCII letters, got {word!r}")
    return word


class HeadlineCaser:
    """A stateful headline title-caser.

    The object stores two pieces of style state:

    * small words: a set of lowercase words that are not capitalized when they
      appear inside a headline, away from the first and last word positions;
    * acronyms: a mapping from lowercase word keys to exact display forms that
      always win when a word's lowercase form matches a key.
    """

    def __init__(self):
        """Create a HeadlineCaser with the default small words and no acronyms.

        The default small words are: a, an, the, and, but, or, nor, for, yet,
        so, at, by, in, of, on, to, up, as, it.
        """
        self._small = _default_small_words()
        self._acronyms = {}

    def add_acronym(self, acronym):
        """Add an acronym display form to the style and return None.

        ``acronym`` must be a non-empty str made only of ASCII letters. Matching
        in ``format`` is case-insensitive: the key is ``acronym.lower()``. Adding
        a key that already exists replaces the old display form.

        Raises ValueError when ``acronym`` is not a non-empty ASCII-letter str.
        """
        _require_word(acronym)
        self._acronyms[acronym.lower()] = acronym

    def remove_acronym(self, word):
        """Remove any acronym whose case-insensitive key is ``word.lower()``.

        Return True when an acronym was removed, and False when there was no such
        acronym. ``word`` must be a non-empty str of ASCII letters; otherwise
        ValueError is raised.
        """
        _require_word(word)
        key = word.lower()
        if key in self._acronyms:
            del self._acronyms[key]
            return True
        return False

    def set_small(self, word, small):
        """Add or remove ``word`` from the small-word set and return None.

        ``word`` must be a non-empty str of ASCII letters and is matched
        case-insensitively. ``small`` must be a bool exactly: True or False, not
        1 and not 0; otherwise TypeError is raised. When ``small`` is True the
        lowercase form of ``word`` is added. When False it is removed if present.
        Raises ValueError when ``word`` is not a non-empty ASCII-letter str.
        """
        _require_word(word)
        if type(small) is not bool:
            raise TypeError("small must be a bool")
        key = word.lower()
        if small:
            self._small.add(key)
        else:
            self._small.discard(key)

    def is_small(self, word):
        """Return True if ``word.lower()`` is one of the current small words.

        ``word`` must be a non-empty str of ASCII letters; ValueError is raised
        otherwise.
        """
        _require_word(word)
        return word.lower() in self._small

    def is_acronym(self, word):
        """Return True if ``word.lower()`` is an acronym key.

        ``word`` must be a non-empty str of ASCII letters; ValueError is raised
        otherwise.
        """
        _require_word(word)
        return word.lower() in self._acronyms

    def small_words(self):
        """Return the current small words as a sorted list of lowercase strings."""
        return sorted(self._small)

    def acronyms(self):
        """Return the display forms of the current acronyms.

        The list is sorted by the lowercase form of each display. Replacing an
        acronym key with a differently cased spelling puts the new spelling in
        this list.
        """
        return [self._acronyms[key] for key in sorted(self._acronyms)]

    def _format_word(self, word, first, last):
        key = word.lower()
        if key in self._acronyms:
            return self._acronyms[key]
        if key in self._small and not first and not last:
            return word.lower()
        return word[:1].upper() + word[1:].lower()

    def format(self, text):
        """Return ``text`` title-cased with this object's current style.

        ``text`` must be a str; TypeError is raised otherwise.

        The first and last word in ``text`` are special. For each word, the
        first matching rule in this ordered list is used:

        1. If the word's lowercase form is an acronym key, use the stored
           display form exactly.
        2. If the word's lowercase form is in the small-word set and the word is
           neither the first nor the last word, use the word in all lowercase.
        3. Otherwise, capitalize the first ASCII letter and lowercase the rest.

        Empty text and text with no words are returned unchanged. Non-ASCII
        letters, digits and punctuation are separators and are copied unchanged.
        """
        if not isinstance(text, str):
            raise TypeError("text must be a str")
        words = list(re.finditer(r"[A-Za-z]+", text))
        if not words:
            return text
        parts = []
        previous_end = 0
        total = len(words)
        for index, match in enumerate(words):
            parts.append(text[previous_end:match.start()])
            parts.append(self._format_word(match.group(), index == 0, index == total - 1))
            previous_end = match.end()
        parts.append(text[previous_end:])
        return "".join(parts)
'''


_LETTERS = string.ascii_letters


_SEPARATORS = (" ", "  ", "-", ", ", "! ", "? ", ": ", "/", "_", ".", "\t")


_INVALID_WORDS = ("", "a1", "1a", "a b", "abc-", "naïve", "é", "abc def", "a\tb")


_METHOD_POOL = (
    "add_acronym",
    "add_acronym",
    "add_acronym",
    "remove_acronym",
    "remove_acronym",
    "set_small",
    "set_small",
    "set_small",
    "is_small",
    "is_small",
    "is_acronym",
    "is_acronym",
    "small_words",
    "acronyms",
    "format",
    "format",
    "format",
    "format",
    "format",
    "format",
)


def _letter_word(rng: random.Random) -> str:
    length = rng.randint(1, 8)
    if rng.random() < 0.1:
        length = rng.randint(9, 15)
    return "".join(rng.choice(_LETTERS) for _ in range(length))


def _text(rng: random.Random) -> str:
    word_count = rng.randint(0, 6)
    if word_count == 0:
        return rng.choice(("", "123!", "  ", "-", "؟ "))
    pieces = []
    if rng.random() < 0.3:
        pieces.append(rng.choice(_SEPARATORS))
    for i in range(word_count):
        pieces.append(_letter_word(rng))
        if i < word_count - 1:
            pieces.append(rng.choice(_SEPARATORS))
    if rng.random() < 0.3:
        pieces.append(rng.choice(_SEPARATORS))
    return "".join(pieces)


def _valid_call(rng: random.Random):
    method = rng.choice(_METHOD_POOL)
    if method == "add_acronym":
        return (method, (_letter_word(rng),))
    if method == "remove_acronym":
        return (method, (_letter_word(rng),))
    if method == "set_small":
        return (method, (_letter_word(rng), rng.choice((True, False))))
    if method in ("is_small", "is_acronym"):
        return (method, (_letter_word(rng),))
    if method in ("small_words", "acronyms"):
        return (method, ())
    if method == "format":
        return (method, (_text(rng),))
    raise AssertionError(f"unhandled method {method}")


def _invalid_call(rng: random.Random):
    method = rng.choice(("format", "add_acronym", "remove_acronym", "set_small", "is_small", "is_acronym"))
    if method == "format":
        return (method, (rng.choice((123, None, [], ("a",))),))
    if method == "set_small":
        if rng.random() < 0.5:
            return (method, (rng.choice(_INVALID_WORDS), rng.choice((True, False))))
        return (method, (_letter_word(rng), rng.choice((1, 0, "yes", None))))
    return (method, (rng.choice(_INVALID_WORDS),))


def _draw_case(rng: random.Random) -> Any:
    calls = []
    length = rng.randint(2, 7)
    raise_at = rng.randrange(length) if rng.random() < 0.12 else -1
    for index in range(length):
        if index == raise_at:
            calls.append(_invalid_call(rng))
            break
        calls.append(_valid_call(rng))
    return ("HeadlineCaser", (), calls)


MODULE = ReferenceModule(
    name="headline_caser",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ("HeadlineCaser", (), [("format", ("the lord of the rings",))]),
        ("HeadlineCaser", (), [("add_acronym", ("IoT",)), ("format", ("iot of things",))]),
        ("HeadlineCaser", (), [("add_acronym", ("the",)), ("format", ("the the the",))]),
        ("HeadlineCaser", (), [("format", ("123! apple BANANA",))]),
        ("HeadlineCaser", (), [("set_small", ("Hello", False)), ("format", ("hello from here",))]),
        ("HeadlineCaser", (), [("remove_acronym", ("USA",))]),
        ("HeadlineCaser", (), [("add_acronym", ("IBM",)), ("remove_acronym", ("ibm",))]),
        ("HeadlineCaser", (), [("format", (123,))]),
        ("HeadlineCaser", (), [("add_acronym", ("",))]),
        ("HeadlineCaser", (), [("set_small", ("ok", 1))]),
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
