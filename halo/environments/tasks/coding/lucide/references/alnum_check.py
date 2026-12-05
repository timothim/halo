"""Reference module ``alnum_check``: Checksums and masking for short strings drawn from the 36-character ALNUM
alphabet. Drafted by deepseek-ai/DeepSeek-V4-Pro-0813."""

from halo.environments.tasks.coding.lucide.reference_modules import ModuleOrigin, ReferenceModule

_SOURCE = '''
"""Checksums and masking for short strings drawn from the 36-character ALNUM alphabet.

The alphabet is "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ", in this order. Each character has a value equal to
its index: "0" is 0, "9" is 9, "A" is 10, "Z" is 35. A text is a non-empty string whose characters are all in
the alphabet. Functions raise ValueError only where stated.
"""

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
VALUES = {char: index for index, char in enumerate(ALPHABET)}


def _check_text(text):
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if len(text) == 0:
        raise ValueError("text must not be empty")
    for char in text:
        if char not in VALUES:
            raise ValueError(f"character {char!r} is not in the ALNUM alphabet")
    return text


def _checksum_value(text):
    total = 0
    for position, char in enumerate(reversed(text), start=1):
        total += position * VALUES[char]
    remainder = total % 89
    return (37 * remainder + 11) % 1296


def digit_value(char):
    """Return the ALNUM value of char.

    char must be a one-character string from ALPHABET. The result is the int index 0 through 35.
    Raises ValueError if char is a string whose length is not 1 or whose character is not in ALPHABET,
    and TypeError if char is not a string.
    """
    if not isinstance(char, str):
        raise TypeError("char must be a string")
    if len(char) != 1 or char not in VALUES:
        raise ValueError(f"char {char!r} must be one ALNUM character")
    return VALUES[char]


def checksum(text):
    """Return the two-character checksum for text, a non-empty string over ALPHABET.

    The checksum is computed from right to left: the rightmost character is given weight 1, the next weight 2,
    and so on. total is the sum of weight times digit_value over every character. Let remainder = total % 89.
    checksum_value = (37 * remainder + 11) % 1296. The returned checksum consists of two ALPHABET characters:
    checksum_value // 36 and checksum_value % 36, in that order.

    Examples: checksum("0") returns "0B"; checksum("A0") returns "KV".

    Raises ValueError when text is empty or contains a character outside ALPHABET, and TypeError when text is
    not a string.
    """
    _check_text(text)
    value = _checksum_value(text)
    return ALPHABET[value // 36] + ALPHABET[value % 36]


def build_code(text):
    """Return text followed by a hyphen and the two-character checksum of text.

    text must be a non-empty string over ALPHABET. build_code("A0") returns "A0-" followed by checksum("A0"),
    which is "A0-KV". Raises the same errors as checksum.
    """
    return f"{_check_text(text)}-{checksum(text)}"


def _split_code(code):
    if not isinstance(code, str):
        return None
    if code.count("-") != 1:
        return None
    body, suffix = code.split("-")
    if len(body) == 0 or len(suffix) != 2:
        return None
    if any(char not in VALUES for char in body) or any(char not in VALUES for char in suffix):
        return None
    return body, suffix


def valid_code(code):
    """Return True exactly when code is a string of the form body + "-" + suffix where body is a non-empty
    ALPHABET string, suffix is a two-character ALPHABET string, and suffix equals checksum(body).

    Any other string, including one with too few or too many hyphens, an empty body, a lowercase letter, or a
    suffix of the wrong length, gives False. This function does not raise on malformed code; it only returns a
    bool.
    """
    parts = _split_code(code)
    if parts is None:
        return False
    body, suffix = parts
    return suffix == checksum(body)


def mask_code(code):
    """Return a masked copy of a well-formed code, as judged by valid_code.

    The body before the hyphen keeps its first two characters as they are; every later body character is
    replaced by "*". The hyphen and the exact two-character checksum are kept. A body of one character stays
    as it is. For example, "ABCD-KV" becomes "AB**-KV" when "KV" is its checksum.

    Raises ValueError when code is not well-formed.
    """
    if not valid_code(code):
        raise ValueError("valid_code requires a body and its correct two-character checksum")
    body, suffix = _split_code(code)
    masked_body = body[:2] + "*" * max(0, len(body) - 2)
    return masked_body + "-" + suffix
'''


_ALPHA = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


_VALUES = {c: i for i, c in enumerate(_ALPHA)}


def _checksum_local(text):
    total = sum(pos * _VALUES[c] for pos, c in enumerate(reversed(text), 1))
    remainder = total % 89
    value = (37 * remainder + 11) % 1296
    return _ALPHA[value // 36] + _ALPHA[value % 36]


def _valid_text(rng, bad):
    if bad:
        return rng.choice(("", "a", "AB-C", "1.2", "A B", "abc", " "))
    length = rng.randint(1, 8)
    return "".join(rng.choice(_ALPHA) for _ in range(length))


def _char(rng, bad):
    if bad:
        return rng.choice(("", "a", "AA", "?", " "))
    return rng.choice(_ALPHA)


def _good_code(rng):
    body = _valid_text(rng, False)
    return f"{body}-{_checksum_local(body)}"


def _invalid_code(rng):
    body = _valid_text(rng, False)
    which = rng.random()
    if which < 0.25:
        return body
    if which < 0.50:
        return body + "-" + _checksum_local(body) + "?"
    if which < 0.75:
        return body + "-xy"
    return body + "--" + _checksum_local(body)


_FUNCTIONS = ("digit_value", "checksum", "build_code", "valid_code", "mask_code")


def _draw_case(rng):
    function = rng.choice(_FUNCTIONS)
    bad = rng.random() < 0.16

    if function == "digit_value":
        return (function, (_char(rng, bad),))

    if function in ("checksum", "build_code"):
        return (function, (_valid_text(rng, bad),))

    if function == "valid_code":
        if rng.random() < 0.45:
            return (function, (_good_code(rng),))
        return (function, (_invalid_code(rng),))

    # mask_code
    if bad:
        return (function, (_invalid_code(rng),))
    return (function, (_good_code(rng),))


MODULE = ReferenceModule(
    name="alnum_check",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ("digit_value", ("0",)),
        ("digit_value", ("Z",)),
        ("digit_value", ("a",)),
        ("checksum", ("0",)),
        ("checksum", ("A0",)),
        ("checksum", ("",)),
        ("build_code", ("A0",)),
        ("build_code", ("A B",)),
        ("valid_code", ("A0-KV",)),
        ("valid_code", ("A0-KW",)),
        ("mask_code", ("ABCD-KV",)),
        ("mask_code", ("A0-",)),
    ),
    split="train",
    origin=ModuleOrigin(
        service="api.tokenfactory.nebius.com",
        model="deepseek-ai/DeepSeek-V4-Pro-0813",
        rewrite_model="moonshotai/Kimi-K3.1-Pro",
    ),
)
