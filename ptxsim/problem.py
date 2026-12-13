"""Run a problem folder offline, as the organizers' checker runs it on the GPU: each kernel of
meta.json in order under its own launch, intermediates passed on, final outputs compared with
expected.npz within the problem's tolerance."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .machine import Machine
from .ops import _from_half, bf16_bits
from .parse import SimError

_STORED = {"f32": np.float32, "f16": np.float16, "f64": np.float64, "i32": np.int32, "i64": np.int64,
           "bf16": np.uint16, "bool": np.uint8}


def _encode(values: np.ndarray, dtype: str) -> np.ndarray:
    """Values as the buffer holds them: bf16 as its 16 bits, bool as a byte."""
    if dtype == "bf16":
        return bf16_bits(np.asarray(values, np.float32))
    if dtype == "bool":
        return np.asarray(values).astype(np.bool_).astype(np.uint8)
    return np.asarray(values).astype(_STORED[dtype])


def _decode(stored: np.ndarray, dtype: str) -> np.ndarray:
    return _from_half(stored, "bf16") if dtype == "bf16" else stored


@dataclass
class Result:
    ok: bool = True
    lines: list[str] = field(default_factory=list)
    stats: Counter = field(default_factory=Counter)      # instruction -> thread executions, all kernels
    warnings: Counter = field(default_factory=Counter)
    threads: int = 0                                     # threads launched, all kernels


def run_problem(pdir: Path, compile_kernel: Callable[[Path], str], sanitize: bool = True) -> Result:
    """`compile_kernel(ir_path)` gives the PTX of one kernel."""
    meta = json.loads((pdir / "meta.json").read_text())
    expected = dict(np.load(pdir / "expected.npz"))
    produced: dict[str, np.ndarray] = {}
    result = Result()
    for k in meta["kernels"]:
        ptx = compile_kernel(pdir / f"{k['entry']}.ir.json")
        buffers: dict[str, np.ndarray] = {}
        for a in k["args"]:
            n = math.prod(a["shape"])
            if a.get("intermediate"):
                if a["name"] not in produced:
                    raise SimError(f"{a['name']} is needed before the kernel that makes it has run")
                buffers[a["name"]] = produced[a["name"]].copy()
            elif a.get("output"):
                buffers[a["name"]] = np.zeros(n, _STORED[a["dtype"]])
            elif "seed" in a:
                buffers[a["name"]] = _encode(np.random.default_rng(a["seed"]).standard_normal(n), a["dtype"])
            else:
                buffers[a["name"]] = _encode(np.asarray(a["data"]).reshape(-1), a["dtype"])
        if len(k["grid"]) > 1 and math.prod(k["grid"][1:]) * math.prod(k["block"][1:]) != 1:
            raise SimError(f"only 1-D launches are supported, got {k['grid']} x {k['block']}")
        machine = Machine(ptx, k["grid"][0], k["block"][0], buffers, k.get("smem_bytes", 0), sanitize)
        if machine.m.entry != k["entry"]:
            raise SimError(f"the entry is {machine.m.entry!r}, the launch names {k['entry']!r}")
        machine.run()
        machine.read_back()
        result.stats.update(machine.stats)
        result.warnings.update(machine.warnings)
        result.threads += machine.grid * machine.block
        for a in k["args"]:
            if not a.get("output"):
                continue
            produced[a["name"]] = buffers[a["name"]]
            if a["name"] not in expected:
                continue
            ref = expected[a["name"]]
            got = _decode(buffers[a["name"]], a["dtype"]).astype(np.float32).reshape(ref.shape)
            if a["dtype"] in ("bf16", "bool"):
                ref = ref.astype(np.float32)
            passed = bool(np.allclose(got, ref, rtol=meta["rtol"], atol=meta["atol"]))
            err = float(np.max(np.abs(got - ref))) if got.size else 0.0
            result.lines.append(f"[{k['entry']}] {'PASS' if passed else 'FAIL'}  {a['name']}: max abs err {err:.3e}")
            result.ok &= passed
    return result
