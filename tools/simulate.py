#!/usr/bin/env python3
"""Check problems without a GPU: compile each kernel and run its PTX in ptxsim.

    python tools/simulate.py                           # the 15 open problems
    python tools/simulate.py --dir tests/problems      # another folder of problems
    python tools/simulate.py problems/a01_attention --stats

The simulator runs every thread of the launch on numpy and compares the outputs with
expected.npz, as submit.py does on the runner. It also reports what a GPU leaves undefined
(ptxsim/machine.py lists the checks). It does not tell how fast a kernel is: --stats prints the
instructions each thread executes, which is work, not time.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from ptxc import compile_file  # noqa: E402
from ptxsim import SimError, run_problem  # noqa: E402


def work(result) -> str:
    """Instructions per thread, and the loads and stores among them."""
    total = sum(n for op, n in result.stats.items() if not op.startswith(("bytes.", "mma.")))
    def share(prefix):
        return sum(n for op, n in result.stats.items() if op.startswith(prefix)) / max(result.threads, 1)
    return (f"{total / max(result.threads, 1):.0f} instructions a thread "
            f"(global loads {share('ld.global'):.0f}, shared loads {share('ld.shared'):.0f}, "
            f"fma {share('fma'):.0f}, ex2 {share('ex2'):.0f}, shuffles {share('shfl'):.0f})")


def check(pdir: Path, exact_f64: bool, sanitize: bool, stats: bool) -> tuple[bool, str]:
    start = time.perf_counter()
    try:
        result = run_problem(pdir, lambda ir: compile_file(ir, exact_f64=exact_f64 or None), sanitize=sanitize)
        ok, lines = result.ok, result.lines
        lines += [f"note: {text} ({n} times)" for text, n in result.warnings.items()]
        if stats:
            lines.append(work(result))
    except SimError as exc:
        ok, lines = False, [f"simulator: {exc}"]
    took = time.perf_counter() - start
    return ok, f"{'PASS' if ok else 'FAIL'}  {pdir.name:28s} {' | '.join(lines)}  ({took:.1f} s)"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("problems", nargs="*", type=Path, help="problem folders (default: all of --dir)")
    ap.add_argument("--dir", type=Path, default=REPO / "problems")
    ap.add_argument("--stats", action="store_true", help="print the work each thread does")
    ap.add_argument("--no-checks", action="store_true", help="skip the shared-memory checks (faster)")
    ap.add_argument("--exact-f64", action="store_true", help="compile with f64 arithmetic in f64")
    ap.add_argument("--jobs", type=int, default=1, help="problems to run at a time")
    args = ap.parse_args()
    problems = args.problems or sorted(p for p in args.dir.iterdir() if (p / "meta.json").exists())
    job = [(p, args.exact_f64, not args.no_checks, args.stats) for p in problems]
    failed = 0
    with ProcessPoolExecutor(args.jobs) as pool:
        for ok, line in pool.map(check, *zip(*job)):
            print(line, flush=True)
            failed += not ok
    print(f"\n{len(problems) - failed}/{len(problems)} passed in the simulator")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
