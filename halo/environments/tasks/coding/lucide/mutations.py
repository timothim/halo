"""AST mutation operators that inject one small, plausible bug into a reference module's source.

Beside one-token swaps, some operators drop code (a guard clause, a ``+ 1`` step, a slice bound), so the mutant
reads as ordinary code and only a check of its behaviour against the specification finds the bug.
"""

import ast
from collections import Counter
from collections.abc import Iterator
from itertools import zip_longest
from types import MappingProxyType
from typing import NamedTuple

_COMPARE_SWAPS = MappingProxyType(
    {
        "cmp": MappingProxyType({ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt}),
        "cmpdir": MappingProxyType({ast.Lt: ast.Gt, ast.Gt: ast.Lt, ast.LtE: ast.GtE, ast.GtE: ast.LtE}),
        "eq": MappingProxyType(
            {
                ast.Eq: ast.NotEq,
                ast.NotEq: ast.Eq,
                ast.In: ast.NotIn,
                ast.NotIn: ast.In,
                ast.Is: ast.IsNot,
                ast.IsNot: ast.Is,
            }
        ),
    }
)
_ADD_SUB_SWAP = MappingProxyType({ast.Add: ast.Sub, ast.Sub: ast.Add})
_BOOL_SWAP = MappingProxyType({ast.And: ast.Or, ast.Or: ast.And})
_MINMAX_SWAP = MappingProxyType({"min": "max", "max": "min"})
_GUARD_EXITS = (ast.Return, ast.Raise, ast.Continue, ast.Break)
_SLICE_BOUNDS = ("lower", "upper")


class MutationSite(NamedTuple):
    """One mutation: its operator and its position among the nodes that operator applies to, in ``ast.walk`` order."""

    operator: str
    index: int


def _condition_ids(tree: ast.AST) -> frozenset[int]:
    """The ids of the nodes ``tree`` tests in an ``if``, ``while``, ternary or ``assert``."""
    return frozenset(
        id(node.test) for node in ast.walk(tree) if isinstance(node, ast.If | ast.While | ast.IfExp | ast.Assert)
    )


def _negated_ids(tree: ast.AST) -> frozenset[int]:
    """The ids of the operands ``tree`` negates with a unary minus."""
    return frozenset(
        id(node.operand) for node in ast.walk(tree) if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)
    )


def _operators_at(node: ast.AST, conditions: frozenset[int], negated: frozenset[int]) -> list[tuple[str, int]]:
    """The (operator, position) mutations ``node`` offers; the position picks an operator of a chained comparison or
    a bound of a slice. Two edits read as bugs and are no site: a bool constant whose id is in ``conditions``
    (``while False:``), and the 1 of a ``-1`` lowered to ``-0``."""
    if isinstance(node, ast.Compare):
        return [
            (name, position)
            for position, op in enumerate(node.ops)
            for name, swap in _COMPARE_SWAPS.items()
            if type(op) in swap
        ]
    if isinstance(node, ast.BinOp) and type(node.op) in _ADD_SUB_SWAP:
        unit_step = isinstance(node.right, ast.Constant) and type(node.right.value) is int and node.right.value == 1
        return [("bin", 0), ("unstep", 0)] if unit_step else [("bin", 0)]
    if isinstance(node, ast.AugAssign) and type(node.op) in _ADD_SUB_SWAP:
        return [("aug", 0)]
    if isinstance(node, ast.BoolOp):
        return [("bool", 0)]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return [("not", 0)]
    if isinstance(node, ast.Call):
        sites = [("minmax", 0)] if isinstance(node.func, ast.Name) and node.func.id in _MINMAX_SWAP else []
        first_two = node.args[:2]
        if (
            len(first_two) == 2
            and not any(isinstance(arg, ast.Starred) for arg in first_two)
            and ast.unparse(first_two[0]) != ast.unparse(first_two[1])
        ):
            sites.append(("argswap", 0))
        return sites
    # A docstring is a str constant, so no int in it is ever a site; ``type(...) is int`` also leaves bools out.
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return [("const+", 0)] if node.value == 1 and id(node) in negated else [("const+", 0), ("const-", 0)]
    if isinstance(node, ast.Constant) and type(node.value) is bool and id(node) not in conditions:
        return [("boolconst", 0)]
    if isinstance(node, ast.Break | ast.Continue):
        return [("loopctl", 0)]
    if isinstance(node, ast.If) and not node.orelse and isinstance(node.body[-1], _GUARD_EXITS):
        return [("guard", 0)]
    if isinstance(node, ast.Slice):
        return [
            ("slicebound", position)
            for position, bound in enumerate(_SLICE_BOUNDS)
            if getattr(node, bound) is not None
        ]
    return []


def _walk_sites(tree: ast.AST) -> Iterator[tuple[MutationSite, ast.AST, int]]:
    """Every site of ``tree`` with the node it mutates and the position inside that node, in ``ast.walk`` order."""
    conditions, negated = _condition_ids(tree), _negated_ids(tree)
    seen: Counter[str] = Counter()
    for node in ast.walk(tree):
        for operator, position in _operators_at(node, conditions, negated):
            yield MutationSite(operator, seen[operator]), node, position
            seen[operator] += 1


def mutation_sites(source: str) -> list[MutationSite]:
    """Every site ``apply_mutation`` accepts for ``source``, each of which changes the printed code.

    A mutation can renumber the sites after it (a dropped ``not``, a 0 turned into -1, a deleted guard clause with
    sites inside it), so a caller that stacks two mutations checks that both orders give the same source.
    """
    return [site for site, _, _ in _walk_sites(ast.parse(source))]


class _NodeReplacer(ast.NodeTransformer):
    """Swaps one node, found by identity, for another."""

    def __init__(self, old: ast.AST, new: ast.AST) -> None:
        self.old, self.new = old, new

    def visit(self, node: ast.AST) -> ast.AST:
        return self.new if node is self.old else self.generic_visit(node)


def _delete_statement(tree: ast.AST, statement: ast.stmt) -> None:
    """Removes ``statement`` from the block that holds it. An emptied ``else`` goes (a deleted ``elif`` leaves no
    ``else: pass``); any other emptied block gets a ``pass``."""
    for parent in ast.walk(tree):
        for field, block in ast.iter_fields(parent):
            if isinstance(block, list) and any(item is statement for item in block):
                kept = [item for item in block if item is not statement]
                setattr(parent, field, kept if kept or field == "orelse" else [ast.Pass()])
                return


def apply_mutation(source: str, site: MutationSite) -> str:
    """``source`` with the mutation at ``site`` applied, printed by ``ast.unparse``.

    Raises ``ValueError`` when ``site`` names no site of ``source``.
    """
    tree = ast.parse(source)
    target = next(((node, position) for found, node, position in _walk_sites(tree) if found == site), None)
    if target is None:
        raise ValueError(
            f"{site} names no mutation site of the source; take a site from mutation_sites on that same source"
        )
    node, position = target
    match site.operator:
        case "cmp" | "cmpdir" | "eq":
            node.ops[position] = _COMPARE_SWAPS[site.operator][type(node.ops[position])]()
        case "bin" | "aug":
            node.op = _ADD_SUB_SWAP[type(node.op)]()
        case "bool":
            node.op = _BOOL_SWAP[type(node.op)]()
        case "not":
            _NodeReplacer(node, node.operand).visit(tree)
        case "unstep":
            _NodeReplacer(node, node.left).visit(tree)
        case "loopctl":
            _NodeReplacer(node, ast.Continue() if isinstance(node, ast.Break) else ast.Break()).visit(tree)
        case "minmax":
            node.func.id = _MINMAX_SWAP[node.func.id]
        case "argswap":
            node.args[0], node.args[1] = node.args[1], node.args[0]
        case "const+":
            node.value += 1
        case "const-":
            node.value -= 1
        case "boolconst":
            node.value = not node.value
        case "guard":
            _delete_statement(tree, node)
        case "slicebound":
            setattr(node, _SLICE_BOUNDS[position], None)
    return ast.unparse(tree)


def normalized_source(source: str) -> str:
    """``source`` printed by the printer mutants go through, so a mutant differs from it only where it was mutated."""
    return ast.unparse(ast.parse(source))


def describe_mutation(source: str, site: MutationSite) -> str:
    """The first line the mutation at ``site`` changes, as ``line N: 'before' -> 'after'`` on the normalized source.

    A mutation that only deletes lines (a guard clause) reads ``line N: 'before' -> deleted``, naming its first line.
    """
    before = normalized_source(source).splitlines()
    after = apply_mutation(source, site).splitlines()
    line = next(i for i, (old, new) in enumerate(zip_longest(before, after)) if old != new)
    removed = len(before) - len(after)
    if removed > 0 and before[line + removed :] == after[line:]:
        return f"line {line + 1}: {before[line].strip()!r} -> deleted"
    return f"line {line + 1}: {before[line].strip()!r} -> {after[line].strip()!r}"
