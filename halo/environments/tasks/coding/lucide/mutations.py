"""AST mutation operators that inject one small, plausible bug into a reference module's source."""

import ast
from collections import Counter
from collections.abc import Iterator
from typing import NamedTuple

_CMP_SWAP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt}
_BIN_SWAP = {ast.Add: ast.Sub, ast.Sub: ast.Add}
_BOOL_SWAP = {ast.And: ast.Or, ast.Or: ast.And}
_MINMAX_SWAP = {"min": "max", "max": "min"}


class MutationSite(NamedTuple):
    """One mutation: its operator and its position among the nodes that operator applies to, in ``ast.walk`` order."""

    operator: str
    index: int


def _operators_at(node: ast.AST) -> list[tuple[str, int]]:
    """The (operator, position) mutations ``node`` offers; the position picks an operator of a chained comparison."""
    if isinstance(node, ast.Compare):
        return [("cmp", position) for position, op in enumerate(node.ops) if type(op) in _CMP_SWAP]
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_SWAP:
        return [("bin", 0)]
    if isinstance(node, ast.BoolOp):
        return [("bool", 0)]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return [("not", 0)]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _MINMAX_SWAP:
        return [("minmax", 0)]
    # A docstring is a str constant, so no int in it is ever a site; ``type(...) is int`` also leaves bools out.
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return [("const+", 0), ("const-", 0)]
    return []


def _walk_sites(tree: ast.AST) -> Iterator[tuple[MutationSite, ast.AST, int]]:
    """Every site of ``tree`` with the node it mutates and the position inside that node, in ``ast.walk`` order."""
    seen: Counter[str] = Counter()
    for node in ast.walk(tree):
        for operator, position in _operators_at(node):
            yield MutationSite(operator, seen[operator]), node, position
            seen[operator] += 1


def mutation_sites(source: str) -> list[MutationSite]:
    """Every site ``apply_mutation`` accepts for ``source``, each of which changes the printed code.

    A mutation can renumber the sites after it (a dropped ``not``, a 0 turned into -1), so a caller that stacks two
    mutations checks that both orders give the same source.
    """
    return [site for site, _, _ in _walk_sites(ast.parse(source))]


class _NodeReplacer(ast.NodeTransformer):
    """Swaps one node, found by identity, for another."""

    def __init__(self, old: ast.AST, new: ast.AST) -> None:
        self.old, self.new = old, new

    def visit(self, node: ast.AST) -> ast.AST:
        return self.new if node is self.old else self.generic_visit(node)


def apply_mutation(source: str, site: MutationSite) -> str:
    """``source`` with the mutation at ``site`` applied, printed by ``ast.unparse``.

    Raises ``ValueError`` when ``site`` names no site of ``source``.
    """
    tree = ast.parse(source)
    match = next(((node, position) for found, node, position in _walk_sites(tree) if found == site), None)
    if match is None:
        raise ValueError(
            f"{site} names no mutation site of the source; take a site from mutation_sites on that same source"
        )
    node, position = match
    if site.operator == "cmp":
        node.ops[position] = _CMP_SWAP[type(node.ops[position])]()
    elif site.operator == "bin":
        node.op = _BIN_SWAP[type(node.op)]()
    elif site.operator == "bool":
        node.op = _BOOL_SWAP[type(node.op)]()
    elif site.operator == "not":
        tree = _NodeReplacer(node, node.operand).visit(tree)
    elif site.operator == "minmax":
        node.func.id = _MINMAX_SWAP[node.func.id]
    elif site.operator == "const+":
        node.value += 1
    else:
        node.value -= 1
    return ast.unparse(tree)


def normalized_source(source: str) -> str:
    """``source`` printed by the printer mutants go through, so a mutant differs from it by one token."""
    return ast.unparse(ast.parse(source))


def describe_mutation(source: str, site: MutationSite) -> str:
    """The line the mutation at ``site`` changes, as ``line N: 'before' -> 'after'`` on the normalized source."""
    before = normalized_source(source).splitlines()
    after = apply_mutation(source, site).splitlines()
    line = next(i for i, (old, new) in enumerate(zip(before, after, strict=True)) if old != new)
    return f"line {line + 1}: {before[line].strip()!r} -> {after[line].strip()!r}"
