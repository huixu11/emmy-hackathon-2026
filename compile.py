#!/usr/bin/env python3
"""Kernel IR -> PTX.

    python compile.py path/to/kernel.ir.json > out.ptx
    python compile.py --exact-f64 path/to/kernel.ir.json > out.ptx
    python compile.py --disable share+fma --enable hint path/to/kernel.ir.json > out.ptx

PTX goes to stdout; diagnostics go to stderr with a nonzero exit code. f64 values are computed
in f32, as emmy's own CUDA does, unless --exact-f64 (or PTXC_EXACT_F64=1) is given. --disable
and --enable leave out or add optional rewrites by name (ptxc/options.py lists them).
"""

import sys

from ptxc import CompileError, compile_file, options

USAGE = "usage: python compile.py [--exact-f64] [--disable a+b] [--enable c] path/to/kernel.ir.json > out.ptx"


def main(argv: list[str]) -> int:
    args, exact, switches = [], False, {"--disable": None, "--enable": None}
    rest = iter(argv[1:])
    for a in rest:
        flag, eq, text = a.partition("=")
        if a == "--exact-f64":
            exact = True
        elif flag in switches:
            try:
                switches[flag] = options.parse(text if eq else next(rest, ""))
            except ValueError as exc:
                print(f"compile.py: {exc}", file=sys.stderr)
                return 2
        else:
            args.append(a)
    if len(args) != 1:
        print(USAGE, file=sys.stderr)
        return 2
    try:
        ptx = compile_file(args[0], exact_f64=True if exact else None, disable=switches["--disable"],
                           enable=switches["--enable"])
    except CompileError as exc:
        print(f"compile.py: {args[0]}: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:  # a missing or unreadable IR file
        print(f"compile.py: {exc}", file=sys.stderr)
        return 1
    sys.stdout.write(ptx)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
