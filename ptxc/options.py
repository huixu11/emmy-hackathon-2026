"""The optional rewrites, each of which can be switched off by name:

    python compile.py --disable share+batch kernel.ir.json       (or PTXC_DISABLE=share,fma)
    python compile.py --enable name kernel.ir.json             (or PTXC_ENABLE=name)

With no switch given the compiler is the one the timings measure. The switches are for
measuring what each rewrite is worth (tools/gpu_runner.py races two settings on one GPU), and
for the fallback: a kernel whose lowering fails with them on is lowered again with all of them
off (compile_file).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager

REWRITES = {
    "share": "work the lanes of a warp repeat, done by one lane and passed to the others (lanes.py)",
    "scan": "what a trip derives from a running max the lanes share, worked out by one lane (lanes.py)",
    "block": "online softmax updated once for a block of keys, not once a key: the same sums, rounded elsewhere (lanes._merge_plan)",
    "batch": "the loads of shared loops issued in batches, ahead of the arithmetic that uses them, in a kernel without the hint (lanes.py)",
    "place": "a Tile's cells numbered so that the lanes with work to share are neighbours (lanes._placement)",
    "split": "a trip's shared part taken by several lanes, each with a part of its sums, where its operand is stored by rows (lanes._split)",
    "pad": "a row of cells given a whole aligned group of lanes, the lanes left over without a cell (lanes._placement)",
    "deal": "a cooperative reduction's threads take runs of 4 neighbours, one vector load, not every T-th element (loops._deal)",
    "tree": "a halving tree's partials folded by every thread in registers, in the tree's order, with no barrier a level (lower._tree_in_registers)",
    "spread": "a launch's idle threads given to the cells, whose lanes each take a part of the cell's sums (loops._spread_lanes)",
    "chains": "each neighbour of a dealt run folds into a partial of its own, joined after the loop (lower.visit_StridedLoop)",
    "oneexp": "online softmax's two exponentials taken as one, the other being exp(0) (lower._exp_pair)",
    "tight": "a block's weights stored side by side, a slot no wider than they are, and read several trips to a vector (lanes._merged_block)",
    "keep": "what every block of an unrolled shared loop loads alike, loaded by the first block only (lanes._share_loop)",
    "mix": "the parts of rows that are in two parts taking turns through the launch, not all of one part first (lower.visit_Tile)",
    "jam": "two cells a thread where a Tile's threads fill shared tiles together, the other thread of each pair only filling (jam.py)",
    "hint": ".minnctapersm 1 for a launch of a few blocks, or of one wave of blocks when lanes share work (lower.one_wave)",
    "unroll": "the blocks of a shared loop one after the other, where what they hold fits the registers (lanes._blocks_unrolled)",
    "guard": "a Select among loads made for it alone reads only the element it selects (lower._select_load)",
}
# Rewrites that stay off unless asked for (compile.py --enable): measured, and not a gain.
OFF_BY_DEFAULT: frozenset[str] = frozenset()

_off: set[str] = set(OFF_BY_DEFAULT)


def on(name: str) -> bool:
    if name not in REWRITES:
        raise KeyError(f"unknown rewrite {name!r}")
    return name not in _off


def parse(text: str | None) -> tuple[str, ...]:
    """Names from `a,b` or `a+b`; `all` is every rewrite."""
    names = tuple(n for n in (text or "").replace("+", ",").split(",") if n)
    if "all" in names:
        return tuple(REWRITES)
    unknown = [n for n in names if n not in REWRITES]
    if unknown:
        raise ValueError(f"unknown rewrite {unknown[0]!r}; there are: {', '.join(REWRITES)}")
    return names


@contextmanager
def switched(off: Iterable[str] = (), on: Iterable[str] = ()) -> Iterator[None]:
    """Compile with these rewrites off, and these on."""
    before = set(_off)
    _off.update(off)
    _off.difference_update(on)
    try:
        yield
    finally:
        _off.clear()
        _off.update(before)
