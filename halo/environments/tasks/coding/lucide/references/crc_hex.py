"""Reference module ``crc_hex``: Encode strings as hex pairs and compute, append and check a CRC-8 byte checksum.
Drafted by deepseek-ai/DeepSeek-V4-Pro-0813."""

import random
import string
from types import MappingProxyType
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import ModuleOrigin, ReferenceModule

_SOURCE = '''
"""Encode strings as hex pairs and compute, append and check a CRC-8 byte checksum.

The working alphabet is the Unicode code points 0 to 255 inclusive; a character with code point outside
that range is rejected by the functions that take text data. Hex digits are the sixteen ASCII characters
0-9, A-F and a-f. All returned checksums use uppercase hex letters.
"""

HEX_DIGITS = "0123456789abcdefABCDEF"


def _require_byte_text(text):
    for char in text:
        if ord(char) > 255:
            raise ValueError(f"character {char!r} has code point {ord(char)}; need 0..255")


def _crc_value(text):
    crc = 0
    for char in text:
        byte = ord(char)
        crc ^= byte
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0x07) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


def encode_hex(text):
    """Return text as one two-digit uppercase hex code per character.

    The code of each character is its Unicode code point, which must be in 0..255. The first digit of a
    pair is the high nibble and the second is the low nibble. An empty string gives an empty string.
    Raises ValueError when any character has a code point outside 0..255.
    """
    _require_byte_text(text)
    return "".join(f"{ord(char):02X}" for char in text)


def decode_hex(text):
    """Return the string described by pairs of hex digits.

    Every pair is read as a byte: the first digit is the high nibble and the second is the low nibble,
    and the byte becomes a character via chr. Digits may be upper or lower case. An empty string gives
    an empty string. Raises ValueError when the text has an odd number of characters or when any
    character is not a hex digit.
    """
    if len(text) % 2:
        raise ValueError("hex text must have an even number of digits")
    for char in text:
        if char not in HEX_DIGITS:
            raise ValueError(f"invalid hex digit {char!r}")
    return "".join(chr(int(text[i], 16) * 16 + int(text[i + 1], 16)) for i in range(0, len(text), 2))


def crc8(text):
    """Return the CRC-8 checksum of text as two uppercase hex digits.

    The CRC-8 parameters are: polynomial 0x07 (x^8 + x^2 + x + 1), initial register 0x00, no input or
    output bit reflection, and final XOR 0x00. For each character, its code point (0..255) is processed
    as one byte. The byte is XORed into the low eight bits of the register, then eight times: if the high
    bit of the register is set the register is shifted left one and XORed with 0x07; otherwise it is
    shifted left one; after every shift only the low eight bits are kept. The checksum of the empty string
    is "00". Raises ValueError when any character has a code point outside 0..255.
    """
    _require_byte_text(text)
    return f"{_crc_value(text):02X}"


def append_crc8(text):
    """Return text followed immediately by crc8(text).

    The checksum is always the last two characters of the returned string, and it is in uppercase.
    Raises ValueError exactly when crc8(text) does, which is when any character has a code point outside
    0..255.
    """
    return text + crc8(text)


def valid_crc8(message):
    """Return True when message is valid under the append_crc8 format.

    A message is valid exactly when it has at least two characters, the last two characters are hex digits,
    every character before them (the data) has code point 0..255, and the last two characters, compared
    case-insensitively, equal crc8(data). The data may be empty; then the message is only the two-digit
    checksum. This function returns False on every invalid message, including a message shorter than two
    characters, bad final hex digits, invalid data characters, or a wrong checksum. It never raises.
    """
    if len(message) < 2:
        return False
    data, check = message[:-2], message[-2:]
    for char in data:
        if ord(char) > 255:
            return False
    if check[0] not in HEX_DIGITS or check[1] not in HEX_DIGITS:
        return False
    return check.upper() == crc8(data)
'''


_BAD_BYTE_CHARS = ("\u0100", "\u03a9", "\u20ac", "\uffff")


_VALID_CRC8 = (("", "00"), ("A", "C0"), ("AB", "87"), ("0", "90"))


_BYTE_SAMPLE = ("", "A", "0", "\x00", "\x7f", "\xff", "hello", "a\n", "ÿ")


def _byte_text(rng: random.Random, bad: bool = False) -> str:
    if bad:
        if rng.random() < 0.5:
            return str(rng.choice(_BAD_BYTE_CHARS))
        prefix = "".join(chr(rng.randint(0, 255)) for _ in range(rng.randint(0, 2)))
        suffix = "".join(chr(rng.randint(0, 255)) for _ in range(rng.randint(0, 2)))
        return prefix + rng.choice(_BAD_BYTE_CHARS) + suffix
    if rng.random() < 0.3:
        return rng.choice(_BYTE_SAMPLE)
    return "".join(chr(rng.randint(0, 255)) for _ in range(rng.randint(0, 5)))


def _hex_text(rng: random.Random, bad: bool = False) -> str:
    if bad:
        if rng.random() < 0.45:
            length = rng.choice((1, 3, 5, 7))
            return "".join(rng.choice(string.hexdigits) for _ in range(length))
        good = "".join(rng.choice(string.hexdigits) for _ in range(rng.choice((0, 2, 4))))
        badpos = rng.randrange(len(good) + 1)
        badchar = rng.choice(("g", "G", "-", " ", "_", "\n", "\u0100"))
        return good[:badpos] + badchar + good[badpos:]
    if rng.random() < 0.25:
        return ""
    return "".join(rng.choice(string.hexdigits) for _ in range(rng.choice((2, 4, 6, 8))))


def _valid_message(rng: random.Random, bad: bool) -> str:
    if not bad and rng.random() < 0.3:
        data, check = rng.choice(_VALID_CRC8)
        return data + check
    if rng.random() < 0.15:
        return rng.choice(("", "A", "AB", "ABC"))
    if rng.random() < 0.25:
        data = _byte_text(rng, False)
        return data + rng.choice(("XX", "ZZ", "!!", "\u0100\u0100"))
    if rng.random() < 0.25:
        data = _byte_text(rng, False)
        return data + rng.choice(("00", "11", "FF"))
    return _byte_text(rng, True) + rng.choice(("00", "11", "FF"))


_DRAWERS = MappingProxyType(
    {
        "encode_hex": lambda rng, bad: (_byte_text(rng, bad),),
        "decode_hex": lambda rng, bad: (_hex_text(rng, bad),),
        "crc8": lambda rng, bad: (_byte_text(rng, bad),),
        "append_crc8": lambda rng, bad: (_byte_text(rng, bad),),
        "valid_crc8": lambda rng, bad: (_valid_message(rng, bad),),
    }
)


def _draw_case(rng: random.Random) -> Any:
    function = rng.choice(tuple(_DRAWERS))
    bad = rng.random() < 0.12
    return (function, _DRAWERS[function](rng, bad))


MODULE = ReferenceModule(
    name="crc_hex",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ("encode_hex", ("ÿ",)),
        ("encode_hex", ("Ā",)),
        ("decode_hex", ("4a",)),
        ("decode_hex", ("abc",)),
        ("decode_hex", ("Z0",)),
        ("crc8", ("",)),
        ("crc8", ("A",)),
        ("crc8", ("Ā",)),
        ("append_crc8", ("A",)),
        ("valid_crc8", ("AC0",)),
        ("valid_crc8", ("AB87",)),
        ("valid_crc8", ("A00",)),
        ("valid_crc8", ("",)),
    ),
    split="train",
    origin=ModuleOrigin(
        service="api.tokenfactory.nebius.com",
        model="deepseek-ai/DeepSeek-V4-Pro-0813",
        rewrite_model="moonshotai/Kimi-K3.1-Pro",
    ),
)
