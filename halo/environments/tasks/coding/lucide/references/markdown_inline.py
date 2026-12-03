"""Lucide reference module ``markdown_inline``: a subset of inline Markdown converted to HTML or plain text."""

import random
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import ReferenceModule

_SOURCE = r'''
"""A subset of inline Markdown: bold, italic, code spans, links and backslash escapes, as HTML or as plain text.

The input is one line of text, read from left to right:
- A backslash followed by a backslash, a backtick, "*", "[", "]", "(" or ")" stands for that second character as
  plain text. Any other backslash, one at the very end included, is plain text.
- A backtick starts a code span that ends at the next backtick. Everything between them, backslashes and asterisks
  included, is the code, with no formatting ("``" is an empty code span). A backtick with no later backtick is
  plain text.
- "[" starts a link when a "]" closes the link text, "(" comes right after that "]", and a ")" comes later. The
  link text ends at the first "]" after the "[" that no backslash skips: scanning from the "[", a backslash makes
  the character right after it not count. Backticks do not hide a "]". The URL is the text between "(" and the
  next ")", taken exactly as written. The link text is read on its own with these same rules, except that a "["
  inside it is plain text; its markers pair only with markers of the same link text. Without all three parts, "["
  is plain text and reading goes on with the character after it.
- A run of asterisks is read as "**" markers from its start, with one "*" left over when the run is odd ("***" is
  "**" then "*"). "**" marks bold and "*" marks italic.
- Every other character is plain text.

Markers pair up through the spans still open, newest last. A marker closes the newest open span of its own kind
("**" closes bold, "*" closes italic); every span opened after that one and still open is turned back into plain
text, its marker followed by its contents. A marker with no open span of its kind opens a new one. Spans still open
at the end of the text, or at the end of a link text, are turned back into plain text the same way, newest first.
So "*a **b** c*" is italic holding a bold "b", "**a *b* c**" is bold holding an italic "b", "*a **b* c**" is an
italic "a **b" followed by the plain text " c**", "****" is an empty bold span, and spaces play no part in matching.
Asterisks inside a code span or a URL are not markers.
"""

_ESCAPABLE = "\\`*[]()"


def _check_text(text):
    if not isinstance(text, str):
        raise TypeError(f"expected a str, got {type(text).__name__}")
    if "\n" in text:
        raise ValueError("inline Markdown is a single line")


def _link_bounds(text, start):
    """The index of the "]" that ends the link text and of the ")" that ends the URL, for a "[" at ``start``; None
    when that "[" starts no link."""
    skipping = False
    for position in range(start + 1, len(text)):
        if skipping:
            skipping = False
        elif text[position] == "\\":
            skipping = True
        elif text[position] == "]":
            if position + 1 < len(text) and text[position + 1] == "(":
                url_end = text.find(")", position + 2)
                if url_end >= 0:
                    return position, url_end
            return None
    return None


def _innermost(root, open_spans):
    return open_spans[-1][1] if open_spans else root


def _reopen_as_text(root, open_spans):
    marker, children = open_spans.pop()
    target = _innermost(root, open_spans)
    target.append(marker)
    target.extend(children)


def _place_marker(marker, root, open_spans):
    for depth in range(len(open_spans) - 1, -1, -1):
        if open_spans[depth][0] == marker:
            while len(open_spans) > depth + 1:
                _reopen_as_text(root, open_spans)
            _, children = open_spans.pop()
            _innermost(root, open_spans).append(("strong" if marker == "**" else "em", children))
            return
    open_spans.append((marker, []))


def _parse(text, in_link):
    """The nodes of ``text``: plain strings, ("code", str), ("link", nodes, url), ("strong", nodes), ("em", nodes)."""
    root = []
    open_spans = []
    resume = 0
    for position, character in enumerate(text):
        if position < resume:
            continue
        target = _innermost(root, open_spans)
        if character == "\\" and position + 1 < len(text) and text[position + 1] in _ESCAPABLE:
            target.append(text[position + 1])
            resume = position + 2
        elif character == "`" and text.find("`", position + 1) >= 0:
            end = text.find("`", position + 1)
            target.append(("code", text[position + 1 : end]))
            resume = end + 1
        elif character == "[" and not in_link and (bounds := _link_bounds(text, position)) is not None:
            close, url_end = bounds
            target.append(("link", _parse(text[position + 1 : close], True), text[close + 2 : url_end]))
            resume = url_end + 1
        elif character == "*":
            marker = "**" if text.startswith("**", position) else "*"
            _place_marker(marker, root, open_spans)
            resume = position + len(marker)
        else:
            target.append(character)
    while open_spans:
        _reopen_as_text(root, open_spans)
    return root


def _escape(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _html(nodes):
    out = []
    for node in nodes:
        if isinstance(node, str):
            out.append(_escape(node))
        elif node[0] == "code":
            out.append("<code>" + _escape(node[1]) + "</code>")
        elif node[0] == "link":
            url = _escape(node[2]).replace('"', "&quot;")
            out.append('<a href="' + url + '">' + _html(node[1]) + "</a>")
        else:
            out.append(f"<{node[0]}>{_html(node[1])}</{node[0]}>")
    return "".join(out)


def _plain(nodes):
    out = []
    for node in nodes:
        if isinstance(node, str):
            out.append(node)
        elif node[0] == "code":
            out.append(node[1])
        else:
            out.append(_plain(node[1]))
    return "".join(out)


def to_html(text):
    """``text`` as HTML: bold as <strong>...</strong>, italic as <em>...</em>, a code span as <code>...</code> and a
    link as <a href="URL">...</a>. In plain text and code, "&", "<" and ">" become "&amp;", "&lt;" and "&gt;"; in
    the URL they do too, and a double quote becomes "&quot;"; double quotes elsewhere are kept. Raises TypeError
    when ``text`` is not a str, and ValueError when it holds a newline.
    """
    _check_text(text)
    return _html(_parse(text, False))


def to_plain(text):
    """``text`` without its markup: spans give their contents, a code span its code, a link its text (its URL is
    dropped), an escape its character, and markers turned back into plain text stay. Nothing is HTML-escaped. Raises
    as to_html does.
    """
    _check_text(text)
    return _plain(_parse(text, False))


def _collect_links(nodes, links):
    for node in nodes:
        if isinstance(node, str) or node[0] == "code":
            continue
        if node[0] == "link":
            links.append((_plain(node[1]), node[2]))
        else:
            _collect_links(node[1], links)


def list_links(text):
    """The links of ``text`` in order of appearance, inside bold or italic spans too, as (plain text of the link
    text, URL) tuples; [] when there is none. Raises as to_html does.
    """
    _check_text(text)
    links = []
    _collect_links(_parse(text, False), links)
    return links
'''

_FRAGMENTS = (
    "a",
    "[open",
    "b c",
    "x&y",
    "1<2",
    "go>",
    " ",
    " ",
    "*",
    "*",
    "**",
    "**",
    "***",
    "`x*y`",
    "`a\\b`",
    "``",
    "`",
    "[t](u)",
    "[**b**](http://e.io?a=1&b=2)",
    '[a *i*](q"r)',
    "[x]",
    "[x] (u)",
    "[a\\]b](u)",
    "[`]`](v)",
    "[[n](m)",
    "]",
    "(",
    ")",
    "\\*",
    "\\[",
    "\\\\",
    "\\q",
    "\\`",
)


def _draw_text(rng: random.Random) -> Any:
    roll = rng.random()
    if roll < 0.05:
        return rng.choice([None, 7, ["a"], ("*a*",)])
    text = "".join(rng.choice(_FRAGMENTS) for _ in range(rng.randint(0, 8)))
    if roll > 0.94:
        cut = rng.randint(0, len(text))
        text = text[:cut] + "\n" + text[cut:]
    elif rng.random() < 0.1:
        text += "\\"
    return text


def _draw_case(rng: random.Random) -> Any:
    roll = rng.random()
    name = "to_html" if roll < 0.45 else "to_plain" if roll < 0.75 else "list_links"
    return (name, (_draw_text(rng),))


MODULE = ReferenceModule(
    name="markdown_inline",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ("to_html", ("*a **b** c*",)),
        ("to_html", ("**a *b* c**",)),
        ("to_html", ("*a **b* c**",)),
        ("to_html", ("***x***",)),
        ("to_html", ('`<*b*>` & [**k**](a&b"c) \\* \\q',)),
        ("to_html", ("[a\\]b](u) [x] (y) ``",)),
        ("to_plain", ("[*t*](u) **open `c*` \\\\",)),
        ("to_plain", ("****",)),
        ("list_links", ("**[a](1)** [[b](2)",)),
        ("list_links", ("a\nb",)),
        ("to_html", (None,)),
    ),
    split="eval",
)
