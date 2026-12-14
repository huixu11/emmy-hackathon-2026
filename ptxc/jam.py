"""Two cells a thread, where a Tile's threads fill shared tiles together.

Emmy's tiled matmul gives every thread of a block a 2 x 2 patch of the output and has all of
them copy the operands' tiles into shared memory. A multiprocessor issues only so many
instructions at a time, and with every warp of a full block computing, the kernel's time is
the instructions it runs. So the first half of the block's threads compute two patches each,
neighbours along the Tile's last axis (the output's columns), and the other half only fill
the tiles and wait at the barriers: whole warps of each, since a warp runs every instruction
that any of its lanes does.

    thread p of the first half:   the patches (y, 2c) and (y, 2c + 1), y = p / H, c = p mod H
    thread p of the second half:  nothing between the fills        (H: half the last axis)

What the two patches read alike (the rows of A) is then loaded once for both, and what
differs (the columns of B) is four neighbours where it was two: one vector load. m01's inner
trip goes from 5.5 instructions a patch to 4.75.

The rewrite is IR to IR, before lowering. A statement that depends on the last axis, through
what it reads or the accumulator it folds, is emitted twice, the second time under names of
its own and with the axis one further; the others once. The loops that only compute, and
the stores, run for the first half only. Every sum keeps its order, so results keep their
bits. Which thread fills what stays as the IR has it.
"""

from __future__ import annotations

import dataclasses

from emmy.compiler.ir.expr import BinaryExpr, Literal, Var
from emmy.compiler.ir.stmt.blocks import Cond, Loop, StridedLoop
from emmy.compiler.ir.stmt.body import Body
from emmy.compiler.ir.stmt.leaves import Accum, Assign, Init, Let, Load, Write

from . import options
from .irtree import defines, names_used, reads, statements, string_leaves, walk

_FILLS = ("Smem", "CpAsyncCopy", "CpAsyncCommit", "CpAsyncWait", "Sync")  # what every thread does
_VALUES = (Assign, Accum, Load, Write, Init, Let)
_TWIN = "__j"   # the second patch's names
_HERE = "__h"   # the coordinates of the first of the two patches a thread computes


def jammed(kernel):
    """(kernel, loop bodies): the kernel with two cells a thread and the bodies of its loops
    that now compute both, or the kernel as it is and nothing where the rewrite does not apply."""
    same = kernel, frozenset()
    if not options.on("jam") or len(kernel.body) != 1 or type(kernel.body[0]).__name__ != "Tile":
        return same
    tile = kernel.body[0]
    kinds = {type(s).__name__ for s in statements(tile.body)}
    if "CpAsyncCopy" not in kinds or tile.aux_threads or not tile.axes:
        return same
    if len(tile.axes) < 2 or kernel.block is None:
        return same
    (row, rows), (axis, extent) = ((a.name, a.extent.as_static()) for a in tile.axes[-2:])
    half = (extent or 0) // 2
    # The last two axes number the threads of a block, and half of them are whole warps.
    if not rows or not extent or extent % 2 or rows * extent != kernel.block or (rows * half) % 32:
        return same
    for stmt in statements(tile.body):
        if not isinstance(stmt, (*_VALUES, Loop, StridedLoop)) and type(stmt).__name__ not in _FILLS:
            return same
        if isinstance(stmt, Write) and (stmt.atomic or stmt.output not in kernel.buffers):
            return same  # a sum across threads, or a store to shared memory: not a patch's own
    # What depends on the axis: the names computed from it, and the accumulators that fold them.
    depends = {axis}
    while True:
        more = set(depends)
        for stmt in statements(tile.body):
            if isinstance(stmt, _VALUES):
                needs, gives = _needs(stmt), _gives(stmt)
                if needs is None:
                    return same
                if (needs | gives) & more:
                    more |= gives
        if more == depends:
            break
        depends = more
    names = depends - {axis}
    taken = {leaf for node in walk(tile) for leaf in string_leaves(node)} | names_used(tile)
    if not names or any(name + _TWIN in taken for name in names) or {axis + _HERE, row + _HERE} & taken:
        return same
    for stmt in statements(tile.body):
        if type(stmt).__name__ in _FILLS and names_used(stmt) & names:
            return same
        if isinstance(stmt, (Loop, StridedLoop)) and (names_used(stmt.axis) | _header(stmt)) & depends:
            return same

    def twice(stmt) -> bool:
        return bool((_needs(stmt) | _gives(stmt)) & depends)

    def copy(stmt, twin: bool):
        at = Var(axis + _HERE)
        if twin:
            at = BinaryExpr("+", at, Literal(1, "int"))
        name = (lambda n: n + _TWIN if twin and n in names else n)
        index = (lambda e: _with(_with(e, axis, at), row, Var(row + _HERE)))
        if isinstance(stmt, Load):
            return dataclasses.replace(stmt, names=tuple(map(name, stmt.names)), index=index(stmt.index))
        if isinstance(stmt, Assign):
            return dataclasses.replace(stmt, name=name(stmt.name), args=tuple(map(name, stmt.args)))
        if isinstance(stmt, Accum):
            return dataclasses.replace(stmt, name=name(stmt.name), value=name(stmt.value),
                                       base=name(stmt.base) if stmt.base else stmt.base)
        if isinstance(stmt, Init):
            return dataclasses.replace(stmt, name=name(stmt.name))
        if isinstance(stmt, Let):
            return dataclasses.replace(stmt, name=name(stmt.name), value=index(stmt.value))
        return dataclasses.replace(stmt, values=tuple(map(name, stmt.values)), index=index(stmt.index))  # a Write

    bodies: set[int] = set()
    number = BinaryExpr("+", BinaryExpr("*", Var(row), Literal(extent, "int")), Var(axis))  # of the thread in its block
    even = BinaryExpr("<", number, Literal(rows * half, "int"))  # the half that computes

    def block(stmts) -> list:
        out: list = []
        stmts = list(stmts)
        skip = False
        for k, stmt in enumerate(stmts):
            if skip:  # the fold of the product before it, emitted with it
                skip = False
                continue
            after = stmts[k + 1] if k + 1 < len(stmts) else None
            if isinstance(stmt, Assign) and twice(stmt) and isinstance(after, Accum) and after.value == stmt.name:
                # A product and the fold that takes it stay neighbours: one fma (lower._is_fma_pair).
                out += [copy(stmt, False), copy(after, False), copy(stmt, True), copy(after, True)]
                skip = True
            elif isinstance(stmt, (Loop, StridedLoop)):
                inner = Body(block(stmt.body))
                loop = dataclasses.replace(stmt, body=inner)
                if all(isinstance(s, (*_VALUES, Loop, StridedLoop)) for s in statements(stmt.body)) \
                        and any(isinstance(s, _VALUES) and twice(s) for s in statements(stmt.body)):
                    bodies.add(id(inner))  # it only computes: for the even thread, both patches
                    out.append(Cond(even, Body([loop])))
                else:
                    out.append(loop)
            elif isinstance(stmt, _VALUES) and not twice(stmt):
                out.append(stmt if isinstance(stmt, Init) else copy(stmt, False))  # with the first patch's row
            elif isinstance(stmt, _VALUES):
                pair = [copy(stmt, False), copy(stmt, True)]
                if isinstance(stmt, Write):
                    if out and isinstance(out[-1], Cond) and all(isinstance(s, Write) for s in out[-1].body):
                        out[-1] = Cond(even, Body([*out[-1].body, *pair]))
                    else:
                        out.append(Cond(even, Body(pair)))
                else:
                    out += pair
            else:
                out.append(stmt)
        return out

    # (a thread of the other half gets coordinates inside the Tile too: it computes nothing
    # with them, but a load outside the loops stays in its buffer)
    here = [Let(row + _HERE, BinaryExpr("%", BinaryExpr("/", number, Literal(half, "int")), Literal(rows, "int")), None),
            Let(axis + _HERE, BinaryExpr("*", BinaryExpr("%", number, Literal(half, "int")), Literal(2, "int")), None)]
    body = Body([*here, *block(tile.body)])
    return dataclasses.replace(kernel, body=Body([dataclasses.replace(tile, body=body)])), frozenset(bodies)


def _needs(stmt) -> set[str] | None:
    """The names a value statement reads, its index names among them; None when unknown."""
    if isinstance(stmt, Init):
        return set()
    needs = reads(stmt)
    return None if needs is None else needs | names_used(stmt)


def _gives(stmt) -> set[str]:
    """The names a value statement defines or starts."""
    return {stmt.name} if isinstance(stmt, Init) else defines(stmt)


def _header(loop) -> set[str]:
    """The names a loop's bounds read."""
    parts = [getattr(loop, field, None) for field in ("start", "step", "end")]
    return set().union(*(names_used(part) for part in parts if part is not None)) if any(p is not None for p in parts) else set()


def _with(expr, name: str, value):
    """`expr` (an expression, or a tuple of them) with the Var `name` replaced by `value`."""
    if isinstance(expr, tuple):
        return tuple(_with(e, name, value) for e in expr)
    if isinstance(expr, Var):
        return value if expr.name == name else expr
    if dataclasses.is_dataclass(expr) and not isinstance(expr, type):
        return dataclasses.replace(expr, **{f.name: _with(getattr(expr, f.name), name, value)
                                            for f in dataclasses.fields(expr) if f.init})
    return expr
