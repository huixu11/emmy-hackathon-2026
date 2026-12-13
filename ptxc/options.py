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
