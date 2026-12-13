"""ptxsim: run a PTX kernel module without a GPU.

    machine.py   the SIMT machine: registers, memory, threads, barriers, and what it checks
    ops.py       what each instruction does
    tensor.py    ldmatrix and mma.sync
    parse.py     PTX text -> instructions
    problem.py   a problem folder: launch its kernels as meta.json says, compare with expected.npz

It shares no code with ptxc. Arithmetic is numpy's IEEE arithmetic; the approximate instructions
(ex2.approx, lg2.approx, ...) return the correctly rounded result where a GPU may be an ulp off,
and mma.sync sums in double precision, so results match a GPU's within rounding, not bit for bit.
"""

from .machine import Machine, run
from .parse import SimError, parse
from .problem import run_problem

__all__ = ["Machine", "SimError", "parse", "run", "run_problem"]
