"""Walking the Kernel IR tree: every node under a statement, the names a subtree refers to,
and the statements of a body in order."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator

from emmy.compiler.ir.expr import Var
from emmy.compiler.ir.kernel.ir import TreeHalve
from emmy.compiler.ir.stmt.blocks import Cond, Loop, StridedLoop
from emmy.compiler.ir.stmt.leaves import Accum, Assign, Let, Load, Select, SelectBranch, Write


def walk(node) -> Iterator:
    """Every IR node (statement or expression) under `node`, parents before children."""
    stack = [node]
    while stack:
        item = stack.pop()
        if dataclasses.is_dataclass(item) and not isinstance(item, type):
            yield item
            stack.extend(reversed([getattr(item, f.name) for f in dataclasses.fields(item)]))
        elif isinstance(item, (tuple, list)):
            stack.extend(reversed(item))


def string_leaves(node) -> Iterator[str]:
    """The string fields of one IR node, looking inside tuples (names, args, values) and the
    records they hold (a Select's branches)."""
    for f in dataclasses.fields(node):
        value = getattr(node, f.name)
        if isinstance(value, str):
            yield value
        elif isinstance(value, tuple):
            for v in value:
                if isinstance(v, str):
                    yield v
                elif isinstance(v, SelectBranch):
                    yield from string_leaves(v)


def names_used(node) -> set[str]:
    """Every name an IR subtree refers to: its Vars, plus TreeHalve's tid variable (a string)."""
    found: set[str] = set()
    for item in walk(node):
        if isinstance(item, Var):
            found.add(item.name)
        elif isinstance(item, TreeHalve):
            found.add(item.tid_var)
    return found


def statements(body) -> Iterator:
    """Every statement of a body, those in nested branches and loops included."""
    for stmt in body:
        yield stmt
        for field in ("body", "else_body"):
            yield from statements(getattr(stmt, field, None) or ())


def names_defined(stmt) -> tuple[str, ...]:
    """The names a plain statement defines."""
    if isinstance(stmt, Load):
        return tuple(stmt.names)
    if isinstance(stmt, (Assign, Accum, Let, Select)):
        return (stmt.name,)
    return ()


def straight_line(body) -> Iterator:
    """The statements of a body, descending into branches but not into nested loops."""
    for stmt in body:
        yield stmt
        if isinstance(stmt, Cond):
            yield from straight_line(stmt.body)
            yield from straight_line(stmt.else_body)


def defines(stmt) -> set[str]:
    """The names a statement defines, in the bodies it holds too; a loop also defines its
    variable."""
    found = {name for inner in statements((stmt,)) for name in names_defined(inner)}
    return found | {inner.axis.name for inner in statements((stmt,)) if isinstance(inner, (Loop, StridedLoop))}


def reads(stmt) -> set[str] | None:
    """The value names a statement reads from outside itself (an accumulator reads itself), or
    None for a statement that is not a plain value, load, write, loop or branch."""
    if isinstance(stmt, Assign):
        return set(stmt.args)
    if isinstance(stmt, Accum):
        return {stmt.name, stmt.value} | ({stmt.base} if stmt.base else set())
    if isinstance(stmt, Let):
        return names_used(stmt.value)
    if isinstance(stmt, Load):
        return names_used(stmt.index)
    if isinstance(stmt, Write):
        return names_used(stmt.index) | set(stmt.values)
    if isinstance(stmt, Select):
        return names_used(stmt) | {branch.value for branch in stmt.branches}
    if isinstance(stmt, (Loop, StridedLoop, Cond)):
        found = names_used(stmt.cond) if isinstance(stmt, Cond) else set()
        if isinstance(stmt, StridedLoop):
            found |= names_used(stmt.start) | names_used(stmt.step) | (names_used(stmt.end) if stmt.end is not None else set())
        seeded = {inner.name for inner in straight_line(stmt.body) if isinstance(inner, Accum)} if getattr(stmt, "seed", False) else set()
        for inner in list(stmt.body) + list(getattr(stmt, "else_body", None) or ()):
            inside = reads(inner)
            if inside is None:
                return None
            found |= inside
        return found - (defines(stmt) - _carried(stmt)) - seeded
    return None


def _carried(stmt) -> set[str]:
    """Accumulators a loop or branch folds without seeding them: they come from outside."""
    found: set[str] = set()
    for inner in statements((stmt,)):
        if isinstance(inner, (Loop, StridedLoop, Cond)):
            seeded = getattr(inner, "seed", False)
            for leaf in straight_line(inner.body):
                if isinstance(leaf, Accum) and not seeded:
                    found.add(leaf.name)
    return found
