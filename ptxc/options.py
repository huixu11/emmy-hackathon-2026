"""The optional rewrites, each of which can be switched off by name:

    python compile.py --disable share+fma kernel.ir.json       (or PTXC_DISABLE=share,fma)
    python compile.py --enable hint kernel.ir.json             (or PTXC_ENABLE=hint)

With no switch given the compiler is the one the timings measure. The switches are for
measuring what each rewrite is worth (tools/gpu_runner.py races two settings on one GPU), and
for the fallback: a kernel whose lowering fails with them on is lowered again with them off.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager

REWRITES = {
    "share": "work the lanes of a warp repeat, done by one lane and passed to the others (lanes.py)",
    "place": "a rasterized Tile's cells numbered row by row when that gives lanes work to share",
    "hint": ".minnctapersm 1 for a launch that fits the GPU in one wave",
}
# Rewrites that stay off unless asked for (compile.py --enable): measured, and not a gain.
#   hint  over 347 problems on an L40S it is 0.99x the time: w_m_skinny takes 0.39x and
#         c_f16_v_a_256x16 0.58x, but a01 takes 1.38x and x_a_long_kv 1.25x.
OFF_BY_DEFAULT = frozenset({"hint"})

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
