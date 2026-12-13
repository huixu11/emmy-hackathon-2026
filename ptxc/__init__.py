"""ptxc: a Kernel IR -> PTX compiler for the Emmy hackathon.

    kernel.py      load the IR, the buffers and the launch contract
    lower.py       walk the IR statements and emit PTX for each
    loops.py       the shape of each loop: unrolled, counted, prefetching; accumulator seeding
    tensorcore.py  register fragments, ldmatrix, mma.sync
    index.py       integer index arithmetic, predicates, addresses
    facts.py       the known range and divisor of every index register
    fmath.py       f32 elementwise operations
    dtypes.py      how each dtype is held, read, written and converted
    lanes.py       work the lanes of a warp repeat, done by one lane and passed on
    options.py     the optional rewrites and their switches
    scope.py       IR name scopes and the reuse cache
    irtree.py      walking the IR tree
    cse.py         dropping recomputed rcp.rn / div.rn / sqrt.rn
    vectorize.py   merging scalar loads into vector loads
    ptx.py         registers, labels, instruction text, module layout
"""

import os
import sys
from pathlib import Path

from . import dtypes as dt
from . import options
from .errors import CompileError
from .kernel import load_kernel
from .lower import KernelLowering

__all__ = ["PTX_LIMIT", "CompileError", "compile_file"]

PTX_LIMIT = 1_900_000  # the runner takes at most 2,000,000 characters of PTX


def compile_file(ir_path: str | Path, exact_f64: bool | None = None, disable: tuple[str, ...] | None = None,
                 enable: tuple[str, ...] | None = None, strict: bool | None = None) -> str:
    """Compile one Kernel IR json file to the text of a PTX module.

    f64 values are held in f32 registers, as emmy's own CUDA holds them, unless exact_f64 (or,
    when it is None, the environment variable PTXC_EXACT_F64=1) asks for f64 arithmetic.
    `disable` and `enable` name optional rewrites to leave out or to add (options.py; None:
    those in PTXC_DISABLE and PTXC_ENABLE).

    A kernel whose lowering fails with optional rewrites on is lowered again with all of them
    off, and a line on stderr says so: the rewrites are the newest code, and what they cannot do
    the plain lowering often can. With `strict` (None: PTXC_STRICT=1, which the tests set) the
    failure is raised instead."""
    if exact_f64 is None:
        exact_f64 = os.environ.get("PTXC_EXACT_F64", "0") not in ("", "0")
    if disable is None:
        disable = options.parse(os.environ.get("PTXC_DISABLE"))
    if enable is None:
        enable = options.parse(os.environ.get("PTXC_ENABLE"))
    if strict is None:
        strict = os.environ.get("PTXC_STRICT", "0") not in ("", "0")
    with dt.exact_f64(exact_f64):
        kernel = load_kernel(Path(ir_path))
        with options.switched(off=disable, on=enable):
            used = [name for name in options.REWRITES if options.on(name)]
            try:
                return _fitting(kernel)
            except Exception as error:
                if strict or not used:
                    raise
                failed = error
        with options.switched(off=options.REWRITES):
            ptx = _fitting(kernel)  # what fails here too is raised: the kernel's own trouble
        print(f"ptxc: {Path(ir_path).name} lowered without {'+'.join(used)}, which failed: "
              f"{type(failed).__name__}: {failed}", file=sys.stderr)
        return ptx


def _fitting(kernel) -> str:
    """The kernel's PTX, short enough for the runner. A module that would be too long (long
    loops unrolled whole) is lowered again with f64 reads as one `cvt` each, then with less
    unrolling (integer f64 reads first again). A kernel whose lanes share work is lowered
    twice: to find how large a slot each thread needs, then with that."""
    tries = [(scale, integer_reads) for scale in (1.0, 0.5, 0.25, 0.0) for integer_reads in (True, False)]
    while tries:
        scale, integer_reads = tries.pop(0)
        with dt.integer_f64_reads(integer_reads):
            lowering = KernelLowering(kernel, unroll_scale=scale)
            ptx = lowering.run()
            if lowering.lane_slot is None and 0 < lowering.lane_need < lowering._slot():
                # Lanes share work through slots (lanes.py) that can be smaller: again.
                lowering = KernelLowering(kernel, unroll_scale=scale, lane_slot=lowering.lane_need)
                ptx = lowering.run()
        if len(ptx) <= PTX_LIMIT:
            return ptx
        if integer_reads and not lowering.b.f64_reads:
            tries.pop(0)  # it read no f64: the same module again
    raise CompileError(f"the PTX is {len(ptx)} characters even without unrolling, over the runner's limit")
