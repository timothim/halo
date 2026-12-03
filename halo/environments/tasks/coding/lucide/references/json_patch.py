"""The ``json_patch`` reference module: paths into nested dicts and lists, and patches applied without mutation."""

import copy
import random
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import ReferenceModule, reference_member

_SOURCE = '''
"""Paths into a document of nested dicts and lists, and patches that edit a copy of it.

A path is a string naming one location in a document. The empty path "" names the whole document. Any other path is
a sequence of tokens, each written as "/" followed by the token: "/a/0/b" holds the tokens "a", "0" and "b", "/"
holds one empty token and "/a/" holds "a" and an empty token. Inside a token, "~1" stands for "/" and "~0" for "~";
any other "~" (one at the end of the token, or followed by another character) makes the path malformed. A path
that is not "" and does not start with "/" is malformed too.

Tokens are applied from the document down, left to right. In a dict, a token names the member whose key is the
token string. In a list, a token names an element by its index, written in decimal digits with no leading zero
("0", "7", "12", never "07", "-1" or "+1"); the token "-" names the position just after the last element.

Errors: a malformed path or index raises ValueError; a dict key that is not there raises KeyError; a list index
past the end, or "-" where an element is needed, raises IndexError; a token applied to a value that is neither a
dict nor a list raises TypeError. A malformed path raises before any token is applied; otherwise the first token, in
order, that fails decides. No function modifies the document it is given.
"""

import copy

OPERATION_MEMBERS = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


def parse_path(path):
    """The list of the tokens of `path`, unescaped; [] for "". A malformed path raises ValueError."""
    if path == "":
        return []
    if not path.startswith("/"):
        raise ValueError(f"path {path!r} must be empty or start with /")
    tokens = []
    for written in path[1:].split("/"):
        token = []
        position = 0
        while position < len(written):
            character = written[position]
            if character != "~":
                token.append(character)
                position += 1
                continue
            if position + 1 >= len(written) or written[position + 1] not in ("0", "1"):
                raise ValueError(f"bad escape in {written!r}")
            token.append("~" if written[position + 1] == "0" else "/")
            position += 2
        tokens.append("".join(token))
    return tokens


def parse_index(token):
    """The list index a token names, as an int. A token that is not a well-formed index ("-" included) raises
    ValueError."""
    if token == "0":
        return 0
    if token == "" or token[0] == "0" or not all("0" <= character <= "9" for character in token):
        raise ValueError(f"{token!r} is not a list index")
    return int(token)


def resolve(document, path):
    """The value at `path` in `document`: the document itself for "".

    Raises as the module docstring states; "-" in a list raises IndexError.
    """
    value = document
    for token in parse_path(path):
        if isinstance(value, dict):
            if token not in value:
                raise KeyError(token)
            value = value[token]
        elif isinstance(value, list):
            if token == "-":
                raise IndexError("- names no element")
            index = parse_index(token)
            if index >= len(value):
                raise IndexError(f"index {index} is past the end")
            value = value[index]
        else:
            raise TypeError(f"cannot apply {token!r} to {type(value).__name__}")
    return value


def add_value(document, path, value):
    """A copy of `document` with a copy of `value` added at `path`.

    The parent is the value at the path without its last token. In a dict parent, the last token is the key that
    takes the value, replacing any value it had. In a list parent, the value is inserted at the index the last token
    names, shifting later elements up by one; the index may equal the length of the list, and "-" also appends.
    Checks, in order: a malformed path raises ValueError; "" raises ValueError; reaching the parent raises what
    resolve raises; a parent that is neither a dict nor a list raises TypeError; in a list parent, a last token that
    is neither "-" nor a well-formed index raises ValueError, and an index above the length raises IndexError.
    """
    tokens = parse_path(path)
    if not tokens:
        raise ValueError("cannot add at the whole document")
    result = copy.deepcopy(document)
    parent = resolve(result, path.rpartition("/")[0])
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = copy.deepcopy(value)
    elif isinstance(parent, list):
        index = len(parent) if key == "-" else parse_index(key)
        if index > len(parent):
            raise IndexError(f"index {index} is past the end")
        parent.insert(index, copy.deepcopy(value))
    else:
        raise TypeError(f"cannot add into {type(parent).__name__}")
    return result


def remove_value(document, path):
    """A copy of `document` without the value at `path`; later elements of a list shift down by one.

    Checks, in order: a malformed path raises ValueError; "" raises ValueError; otherwise it raises what
    resolve(document, path) raises.
    """
    tokens = parse_path(path)
    if not tokens:
        raise ValueError("cannot remove the whole document")
    result = copy.deepcopy(document)
    resolve(result, path)
    parent = resolve(result, path.rpartition("/")[0])
    if isinstance(parent, dict):
        del parent[tokens[-1]]
    else:
        del parent[parse_index(tokens[-1])]
    return result


def apply_patch(document, operations):
    """The document that `operations`, applied in order, make from `document`; `document` itself when there is none.

    Each operation is a dict whose "op" member names it, with the members OPERATION_MEMBERS lists for it (others are
    ignored); an unknown or missing "op", or a missing member, raises ValueError before the operation runs. Each
    operation works on the result of the previous one:
    - add: add_value at "path" with "value".
    - remove: remove_value at "path".
    - replace: remove_value at "path", then add_value at "path" with "value" on the result.
    - move: the value at "from" is removed with remove_value, then added at "path" with add_value; "path" is read
      in the document after the removal. A "from" whose tokens are a proper prefix of the tokens of "path" (moving
      a value into itself) raises ValueError; "from" equal to "path" is allowed.
    - copy: the value at "from" (the whole document for "") is added at "path" with add_value.
    For move and copy, errors come in this order: a malformed "from", a malformed "path", the prefix rule (move
    only), resolving "from", then the removal (move only) and the addition.
    - test: the value at "path" must equal "value" (by ==, so 1, 1.0 and True are equal); otherwise ValueError.
      An error resolving "path" raises as resolve does.
    The first operation that raises decides the exception.
    """
    result = document
    for operation in operations:
        name = operation.get("op")
        if name not in OPERATION_MEMBERS:
            raise ValueError(f"unknown operation {name!r}")
        for member in OPERATION_MEMBERS[name]:
            if member not in operation:
                raise ValueError(f"{name} needs a {member!r} member")
        path = operation["path"]
        if name == "add":
            result = add_value(result, path, operation["value"])
        elif name == "remove":
            result = remove_value(result, path)
        elif name == "replace":
            result = add_value(remove_value(result, path), path, operation["value"])
        elif name == "test":
            if resolve(result, path) != operation["value"]:
                raise ValueError(f"test failed at {path!r}")
        else:
            source = parse_path(operation["from"])
            target = parse_path(path)
            if name == "move" and len(source) < len(target) and target[: len(source)] == source:
                raise ValueError("cannot move a value into itself")
            value = resolve(result, operation["from"])
            if name == "move":
                result = remove_value(result, operation["from"])
            result = add_value(result, path, value)
    return result
'''

_KEYS = ("a", "b", "c", "x/y", "m~n")
_FUNCTION_WEIGHTS = (
    ("parse_path", 2),
    ("parse_index", 1),
    ("resolve", 2),
    ("add_value", 2),
    ("remove_value", 2),
    ("apply_patch", 5),
)
_INDICES = ("0", "1", "3", "10", "42")
_BAD_INDICES = ("01", "00", "-", "", "1a", "+1", "-1")
_MALFORMED_PATHS = ("a", "a/b", "/a~", "/a~2", "/~x/b", "/b/~")
# The share of draws, per function, that are meant to raise.
_FAULTY_SHARE = 0.15


# A draw follows the documents a patch goes through on the reference.
_APPLY_PATCH = reference_member(_SOURCE, "apply_patch")


def _escape(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def _draw_value(rng: random.Random, depth: int) -> Any:
    kind = rng.random()
    if depth >= 2 or kind < 0.4:
        return rng.randint(0, 9)
    if kind < 0.7:
        return {key: _draw_value(rng, depth + 1) for key in rng.sample(_KEYS, rng.randint(0, 3))}
    return [_draw_value(rng, depth + 1) for _ in range(rng.randint(0, 3))]


def _draw_document(rng: random.Random) -> Any:
    if rng.random() < 0.2:
        return [_draw_value(rng, 1) for _ in range(rng.randint(0, 3))]
    return {key: _draw_value(rng, 1) for key in rng.sample(_KEYS, rng.randint(1, 3))}


def _locations(value: Any, path: str = "") -> list[tuple[str, Any]]:
    """Every (path, value) pair of ``value``, itself first."""
    found = [(path, value)]
    if isinstance(value, dict):
        for key, member in value.items():
            found += _locations(member, f"{path}/{_escape(key)}")
    elif isinstance(value, list):
        for index, element in enumerate(value):
            found += _locations(element, f"{path}/{index}")
    return found


def _draw_existing(rng: random.Random, document: Any) -> str:
    """A path to a value inside ``document``, or "" when it holds none."""
    inner = [path for path, _ in _locations(document) if path]
    return rng.choice(inner) if inner else ""


def _draw_new(rng: random.Random, document: Any) -> str:
    """A path where add_value can put a value: a fresh or existing key of a dict, or a position in a list."""
    containers = [(path, value) for path, value in _locations(document) if isinstance(value, dict | list)]
    path, container = rng.choice(containers)
    if isinstance(container, dict):
        return f"{path}/{_escape(rng.choice(_KEYS))}"
    return f"{path}/{rng.choice(('-', str(len(container)), str(rng.randint(0, len(container)))))}"


def _draw_faulty_path(rng: random.Random, document: Any) -> str:
    """A path that most often names no value of ``document``: malformed, the whole document, a missing key, an index
    past the end, "-", a bad index, or a token below a number."""
    base = _draw_existing(rng, document)
    return rng.choice((rng.choice(_MALFORMED_PATHS), "", f"{base}/q", f"{base}/7", f"{base}/-", f"{base}/01"))


def _draw_operation(rng: random.Random, document: Any, faulty: bool) -> dict[str, Any]:
    name = rng.choice(("add", "add", "remove", "replace", "move", "copy", "test"))
    if faulty and rng.random() < 0.25:
        return rng.choice(({"op": "swap", "path": "/a"}, {"op": name}, {"path": "/a", "value": 1}))
    existing = _draw_faulty_path(rng, document) if faulty else _draw_existing(rng, document)
    if name == "test" and faulty and rng.random() < 0.5:
        return {"op": name, "path": _draw_existing(rng, document), "value": _draw_value(rng, 1)}
    if name in ("add", "replace", "test"):
        path = _draw_new(rng, document) if name == "add" and not faulty else existing
        value = rng.choice((_draw_value(rng, 1), copy.deepcopy(dict(_locations(document)).get(existing, 0))))
        return {"op": name, "path": path, "value": value}
    if name == "remove":
        return {"op": name, "path": existing}
    source = _draw_existing(rng, document)
    if faulty:
        source, target = rng.choice(((source, f"{source}/b"), (existing, _draw_new(rng, document))))
    else:
        target = source if rng.random() < 0.15 else _draw_new(rng, document)
    return {"op": name, "from": source, "path": target}


def _draw_patch(rng: random.Random, document: Any, faulty: bool) -> list[dict[str, Any]]:
    """One to three operations, each drawn on the document the previous ones make on the reference; only the last
    may be ``faulty``, and a draw that raises where none should is drawn again."""
    operations: list[dict[str, Any]] = []
    count = rng.randint(1, 3)
    while len(operations) < count:
        last = len(operations) == count - 1
        operation = _draw_operation(rng, document, faulty and last)
        try:
            document = _APPLY_PATCH(document, [operation])
        except (KeyError, IndexError, TypeError, ValueError):
            if not (faulty and last):
                continue
        operations.append(operation)
    return operations


def _draw_case(rng: random.Random) -> Any:
    names, weights = zip(*_FUNCTION_WEIGHTS, strict=True)
    name = rng.choices(names, weights=weights)[0]
    faulty = rng.random() < _FAULTY_SHARE
    if name == "parse_index":
        return (name, (rng.choice(_BAD_INDICES if faulty else _INDICES),))
    document = _draw_document(rng)
    if name == "parse_path":
        path = rng.choice(_MALFORMED_PATHS) if faulty else _draw_existing(rng, document)
        return (name, (path,))
    if name == "apply_patch":
        return (name, (document, _draw_patch(rng, document, faulty)))
    if name == "add_value":
        path = _draw_faulty_path(rng, document) if faulty else _draw_new(rng, document)
        return (name, (document, path, _draw_value(rng, 1)))
    path = _draw_faulty_path(rng, document) if faulty else _draw_existing(rng, document)
    return (name, (document, path))


MODULE = ReferenceModule(
    name="json_patch",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ("parse_path", ("/a~01b/~1/",)),
        ("parse_index", ("07",)),
        ("resolve", ({"l": [1, 2]}, "/l/2")),
        ("resolve", ({"l": [1, 2]}, "/l/-")),
        ("add_value", ({"l": [1, 2]}, "/l/2", 9)),
        ("add_value", ({"l": [1, 2]}, "/l/3", 9)),
        ("remove_value", ({"a": 1}, "")),
        ("apply_patch", ({"a": [1, 2, 3]}, [{"op": "move", "from": "/a/0", "path": "/a/2"}])),
        ("apply_patch", ({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b"}])),
        (
            "apply_patch",
            ({"a": 1}, [{"op": "test", "path": "/a", "value": 1}, {"op": "copy", "from": "", "path": "/c"}]),
        ),
        ("apply_patch", ({"a": 1}, [{"op": "replace", "path": "/b", "value": 2}])),
        (
            "apply_patch",
            ({"a": [1]}, [{"op": "test", "path": "/a", "value": [1.0]}, {"op": "test", "path": "/a/0", "value": 2}]),
        ),
    ),
    split="eval",
)
