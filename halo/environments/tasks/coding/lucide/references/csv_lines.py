"""Lucide reference module ``csv_lines``: CSV records parsed, formatted and selected by header name."""

import random
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import ReferenceModule

_SOURCE = r'''
"""CSV records and multi-record CSV text: parsing, formatting, and selecting columns by header name.

A record is a list of fields (strings) written one after another with the delimiter between them. The delimiter is
a single character other than a double quote, a space and a newline; it is "," unless given. Every function checks
the delimiter first and raises ValueError for any other one.

Reading a field. A field is quoted when its first character other than a space is a double quote. The spaces before
that opening quote are dropped, and the field's value is the text up to the closing quote, in which two double
quotes in a row stand for one double quote, while the delimiter, spaces and newlines are ordinary characters. After
the closing quote only spaces may come before the next delimiter, newline or the end of the text; they are dropped,
and any other character raises ValueError, as does an opening quote with no closing quote.
Every other field is unquoted: its value is the text up to the next delimiter, newline or end of the text, kept
exactly, spaces and double quotes included (the record 'a b ,x"y' holds the fields "a b " and 'x"y').
A record ends at a newline that is outside quotes, or at the end of the text. A carriage return is an ordinary
character.

For example, with the default delimiter, the text made of the line
    id, name ,"note, long"
then a newline and the line
    7,"Ann ""A"" Lee"  ,
holds two records: ["id", " name ", "note, long"] and ["7", 'Ann "A" Lee', ""].
"""


def _check_delimiter(delimiter):
    if len(delimiter) != 1 or delimiter in '" \n':
        raise ValueError(f"invalid delimiter {delimiter!r}")


def _read_records(text, delimiter):
    """The records of ``text``, read one character at a time. A newline outside quotes ends a record; the last
    record is kept unless the text is empty or ends with such a newline."""
    records = []
    fields = []
    value = []
    state = "start"
    for character in text:
        if state == "closing":
            if character == '"':
                value.append('"')
                state = "quoted"
                continue
            state = "after"
        if state == "quoted":
            if character == '"':
                state = "closing"
            else:
                value.append(character)
        elif character == delimiter or character == "\n":
            fields.append("".join(value))
            value = []
            state = "start"
            if character == "\n":
                records.append(fields)
                fields = []
        elif state == "after":
            if character != " ":
                raise ValueError(f"unexpected {character!r} after a closing quote")
        elif state == "start" and character == '"':
            value = []
            state = "quoted"
        else:
            value.append(character)
            if character != " ":
                state = "unquoted"
    if state == "quoted":
        raise ValueError("unterminated quoted field")
    if fields or value or state != "start":
        fields.append("".join(value))
        records.append(fields)
    return records


def parse_record(line, delimiter=","):
    """The fields of the single record ``line``, as a list of strings.

    An empty line is one empty field ([""]), and a delimiter at the end adds a last empty field ("a," gives
    ["a", ""]). Raises ValueError for an invalid delimiter, a quoted field that is never closed ('"ab'), a character
    other than a space after a closing quote ('"a"b'), or a newline outside quotes, which would end the record before
    the end of ``line`` ("a" followed by a newline included).
    """
    _check_delimiter(delimiter)
    records = _read_records(line + "\n", delimiter)
    if len(records) > 1:
        raise ValueError("a newline outside quotes ends the record before the end of the line")
    return records[0]


def parse_text(text, delimiter=","):
    """The records of ``text``, in order, as a list of field lists.

    Each record ends at a newline outside quotes or at the end of the text. A newline that ends the text ends the
    last record without starting another one: an empty text gives [], "a" or "a" followed by a newline gives
    [["a"]], and a text that is just one newline gives [[""]]. An empty line between two records is a record of one
    empty field. Raises ValueError for an invalid delimiter, a quoted field that is never closed (a quoted field may
    hold newlines, so it can run to the end of the text) and a character other than a space after a closing quote.
    """
    _check_delimiter(delimiter)
    return _read_records(text, delimiter)


def format_record(fields, delimiter=","):
    """The text of the record ``fields`` (a list of strings), such that parse_record reads ``fields`` back.

    Fields are joined with the delimiter. A field is quoted, that is written between double quotes with every double
    quote inside it doubled, exactly when it contains the delimiter, a double quote or a newline; every other field,
    the empty one and one made of spaces included, is written as it is. For example the fields "a b", "x,y", "" and
    'a"b' give the record 'a b,"x,y",,"a""b"' with the default delimiter, and [""] gives the empty text.
    Raises ValueError for an invalid delimiter and for an empty list (a record has at least one field), then
    TypeError at the first field that is not a str.
    """
    _check_delimiter(delimiter)
    if not fields:
        raise ValueError("a record has at least one field")
    written = []
    for field in fields:
        if not isinstance(field, str):
            raise TypeError(f"field {field!r} is not a str")
        if delimiter in field or '"' in field or "\n" in field:
            written.append('"' + field.replace('"', '""') + '"')
        else:
            written.append(field)
    return delimiter.join(written)


def select_columns(text, names, delimiter=","):
    """The values of the columns named in ``names`` (a list of strings), for each data record of ``text``.

    ``text`` is read as parse_text reads it. Its first record is the header; every later record is a data record,
    except that a record made of a single empty field (an empty line) is skipped. A name selects the first header
    field equal to it, and may appear more than once in ``names``. Returns one list per data record, in order,
    holding that record's values for ``names`` in the order of ``names`` ([] for each record when ``names`` is
    empty). A data record too short to reach a selected column gives "" for it; fields beyond the header are
    ignored. Raises ValueError as parse_text does, then ValueError when the text holds no record, then KeyError
    with the first name of ``names`` that is not in the header.
    """
    records = parse_text(text, delimiter)
    if not records:
        raise ValueError("the text holds no header record")
    header = records[0]
    positions = []
    for name in names:
        if name not in header:
            raise KeyError(name)
        positions.append(header.index(name))
    rows = []
    for record in records[1:]:
        if len(record) == 1 and not record[0]:
            continue
        rows.append([record[index] if index < len(record) else "" for index in positions])
    return rows
'''

_DELIMITERS = (",", ",", ",", ";", "\t", "|")
_PLAIN_FIELDS = ("a", "bc", "x y", "", "", " ", " lead", "trail ", "42", "-1.5", "\r", "o'k")
_SPECIAL_FIELDS = ('say "hi"', '"', "1,5", "two\nlines", "a;b", "p|q", ' "x"', "\t")
_COLUMNS = ("id", "name", "qty", "note")


def _draw_field(rng: random.Random) -> str:
    return rng.choice(_SPECIAL_FIELDS) if rng.random() < 0.25 else rng.choice(_PLAIN_FIELDS)


def _write_field(rng: random.Random, field: str, delimiter: str) -> str:
    """``field`` written so that a correct reader gets it back, quoted when it must be and sometimes when not."""
    if not any(special in field for special in (delimiter, '"', "\n")) and rng.random() < 0.75:
        return field
    padding_before, padding_after = (" " * rng.choice([0, 0, 0, 1, 2]) for _ in range(2))
    return padding_before + '"' + field.replace('"', '""') + '"' + padding_after


def _draw_line(rng: random.Random, delimiter: str, fields: list[str]) -> str:
    line = delimiter.join(_write_field(rng, field, delimiter) for field in fields)
    if rng.random() < 0.1:
        cut = rng.randint(0, len(line))
        line = line[:cut] + rng.choice(['"', '"x"y', "\n", '""']) + line[cut:]
    return line


def _draw_delimiter(rng: random.Random) -> str:
    return rng.choice(['"', " ", ";;", "\n", ""]) if rng.random() < 0.03 else rng.choice(_DELIMITERS)


def _draw_text(rng: random.Random, delimiter: str, header: list[str] | None) -> str:
    records = [] if header is None else [header]
    for _ in range(rng.randint(0, 4)):
        records.append([_draw_field(rng) for _ in range(rng.randint(1, 5))] if rng.random() < 0.85 else [""])
    text = "\n".join(_draw_line(rng, delimiter, record) for record in records)
    return text + "\n" if rng.random() < 0.4 else text


def _with_delimiter(name: str, arguments: tuple, delimiter: str, rng: random.Random) -> Any:
    if delimiter == "," and rng.random() < 0.5:
        return (name, arguments)
    return (name, (*arguments, delimiter))


def _draw_case(rng: random.Random) -> Any:
    roll = rng.random()
    delimiter = _draw_delimiter(rng)
    if roll < 0.3:
        line = _draw_line(rng, delimiter, [_draw_field(rng) for _ in range(rng.randint(1, 5))])
        return _with_delimiter("parse_record", (line,), delimiter, rng)
    if roll < 0.52:
        return _with_delimiter("parse_text", (_draw_text(rng, delimiter, None),), delimiter, rng)
    if roll < 0.72:
        count = rng.randint(0, 5) if rng.random() < 0.1 else rng.randint(1, 5)
        fields: list[Any] = [_draw_field(rng) for _ in range(count)]
        if fields and rng.random() < 0.04:
            fields[rng.randrange(len(fields))] = rng.choice([7, None, ["a"]])
        return _with_delimiter("format_record", (fields,), delimiter, rng)
    header = [rng.choice(_COLUMNS) for _ in range(rng.randint(1, 4))]
    names = rng.sample(header, rng.randint(0, len(header))) + (["price"] if rng.random() < 0.06 else [])
    if names and rng.random() < 0.15:
        names.append(names[0])
    text = _draw_text(rng, delimiter, header) if rng.random() < 0.94 else ""
    return _with_delimiter("select_columns", (text, names), delimiter, rng)


MODULE = ReferenceModule(
    name="csv_lines",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ("parse_record", ('a, b ,"c,d"',)),
        ("parse_record", ("",)),
        ("parse_record", ('x;"say ""hi""";', ";")),
        ("parse_record", ('  "q"  ,r',)),
        ("parse_record", ('"ab"c',)),
        ("parse_record", ("a,b", '"')),
        ("parse_text", ('a,"b\nc"\n\nd\n',)),
        ("parse_text", ("",)),
        ("format_record", (["a b", 'say "hi"', "", "x,y", " "],)),
        ("format_record", ([],)),
        ("select_columns", ("id,name,id\n1,ann,9\n\n2\n", ["id", "name"])),
        ("select_columns", ("id,name\n1,ann\n", ["qty"])),
    ),
    split="train",
)
