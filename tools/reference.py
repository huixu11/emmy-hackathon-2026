#!/usr/bin/env python3
"""A benchmark baseline, not part of the compiler: stands in for compile.py and prints the PTX
that NVRTC makes of a problem's Emmy reference CUDA (<entry>.ref.cu next to the IR), so that
`--compiler tools/reference.py` times the reference under the same launches as ptxc.

    python tools/reference.py problems/r04_row_sum/k_sum_1_reduce.ir.json > ref.ptx

Needs `pip install nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12` (the compiler library and
the CUDA headers the reference includes).
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path


def _find(pattern: str) -> Path:
    for site in sys.path:
        found = sorted(Path(site).glob(pattern))
        if found:
            return found[0]
    sys.exit(f"{pattern} not found: pip install nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12")


def main() -> int:
    if len(sys.argv) != 2:
        sys.exit("usage: python tools/reference.py path/to/kernel.ir.json > ref.ptx")
    ir = Path(sys.argv[1])
    source = ir.with_name(ir.name.removesuffix(".ir.json") + ".ref.cu")
    if not source.exists() or not source.read_text().strip():
        sys.exit(f"{source.name}: no reference CUDA next to the IR")
    ctypes.CDLL(str(_find("nvidia/cuda_nvrtc/lib/libnvrtc-builtins.so*")), mode=ctypes.RTLD_GLOBAL)
    nvrtc = ctypes.CDLL(str(_find("nvidia/cuda_nvrtc/lib/libnvrtc.so*")))
    include = _find("nvidia/cuda_runtime/include/cuda_fp16.h").parent

    program = ctypes.c_void_p()
    text = source.read_bytes()
    nvrtc.nvrtcCreateProgram(ctypes.byref(program), text, source.name.encode(), 0, None, None)
    options = [b"--gpu-architecture=compute_89", b"-default-device", b"--std=c++17", b"--include-path=" + str(include).encode()]
    status = nvrtc.nvrtcCompileProgram(program, len(options), (ctypes.c_char_p * len(options))(*options))
    if status:
        size = ctypes.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
        log = ctypes.create_string_buffer(size.value)
        nvrtc.nvrtcGetProgramLog(program, log)
        sys.exit(f"nvrtc rejected {source.name}:\n{log.value.decode(errors='replace')[-600:]}")
    size = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(program, ctypes.byref(size))
    ptx = ctypes.create_string_buffer(size.value)
    nvrtc.nvrtcGetPTX(program, ptx)
    sys.stdout.write(ptx.value.decode())
    return 0


if __name__ == "__main__":
    sys.exit(main())
