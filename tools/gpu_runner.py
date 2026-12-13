#!/usr/bin/env python3
"""Check and time problems on a GPU rented from Modal (the hackathon's runner is gone).

    modal run tools/gpu_runner.py                                 # the 15 open problems
    modal run tools/gpu_runner.py --dir tests/problems --iters 100
    modal run tools/gpu_runner.py --problems problems/a01_attention,problems/m01_matmul_512
    modal run tools/gpu_runner.py --compiler tools/reference.py   # Emmy's CUDA, through NVRTC
    modal run tools/gpu_runner.py --compiler compile.py,tools/reference.py --rounds 2 --iters 100 --out race

Each kernel is compiled here (`--compiler`, by default compile.py) and assembled here with
ptxas for the GPU's architecture. The cubins go to one Modal function with a GPU, which runs
every problem as submit.py ran it on the organizers' runner: the kernels of meta.json in
order under their own launches, intermediates passed on, final outputs compared with
expected.npz. Lines print as tools/run_problems.py printed them.

Timing. `--iters N` launches each kernel N times after a warmup (fewer when one launch takes
over 0.2 ms: about 20 ms of launches). The time shown is per launch, with the launches issued
back to back and one wait at the end, the median of 9 such rounds: that leaves out the wait a
single launch pays, which is several times a 3 us kernel. Times on one GPU model do not compare
with another's; PTXC_GPU picks the model (default L40S, sm_89: the architecture the modules
declare). Nor do the times of two runs of this script: a container's launch floor moves by 10%
from one to the next, so compilers to be compared go in one run (`--compiler a,b`), where they
take turns on the same GPU.

Needs `pip install modal` and a Modal token (`modal token set ...`), and ptxas ($PTXAS, PATH,
or `pip install nvidia-cuda-nvcc-cu12`).
"""

from __future__ import annotations

import json
import math
import os
import pickle
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
GPU = os.environ.get("PTXC_GPU", "L40S")
ARCH = os.environ.get("PTXC_ARCH", "sm_89")
_DATA = ("problems", "tests/problems", "tests/problems_packed")

app = modal.App("ptxc-gpu-runner")
image = modal.Image.debian_slim(python_version="3.12").pip_install("numpy")
for _folder in _DATA:  # what a launch needs: the launch contract and the expected outputs
    if (REPO / _folder).is_dir():
        image = image.add_local_dir(REPO / _folder, f"/data/{_folder}",
                                    ignore=["**/*.ir.json", "**/*.ir.txt", "**/*.ref.cu"])

_STORED = {"f32": "<f4", "f16": "<f2", "f64": "<f8", "i32": "<i4", "i64": "<i8", "bf16": "<u2", "bool": "u1"}


@app.function(gpu=GPU, image=image, timeout=3600, max_containers=1)
def launch(batch: bytes) -> bytes:
    """Run problems on the GPU. `batch`: zlib(pickle(list of {problem, cubins, iters})) ->
    zlib(pickle(list of {problem, ok, lines, us})), `us` the last kernel's time per launch."""
    import ctypes
    import time

    import numpy as np

    cuda = ctypes.CDLL("libcuda.so.1")

    def check(status: int, what: str) -> None:
        if status:
            raise RuntimeError(f"{what} failed with CUDA error {status}")

    check(cuda.cuInit(0), "cuInit")
    device, context = ctypes.c_int(), ctypes.c_void_p()
    check(cuda.cuDeviceGet(ctypes.byref(device), 0), "cuDeviceGet")
    check(cuda.cuCtxCreate_v2(ctypes.byref(context), 0, device), "cuCtxCreate")
    name = ctypes.create_string_buffer(128)
    cuda.cuDeviceGetName(name, 128, device)

    def bf16(x: np.ndarray) -> np.ndarray:  # float32 -> bfloat16 bits, round to nearest even
        bits = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
        out = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
        return np.where(np.isnan(x), ((bits >> 16) | 0x40).astype(np.uint16), out)

    def encode(values: np.ndarray, dtype: str) -> np.ndarray:
        if dtype == "bf16":
            return bf16(values)
        if dtype == "bool":
            return np.asarray(values).astype(np.bool_).astype(np.uint8)
        return np.asarray(values).astype(_STORED[dtype])

    def decode(stored: np.ndarray, dtype: str) -> np.ndarray:
        if dtype == "bf16":
            return (stored.astype(np.uint32) << 16).view(np.float32)
        return stored

    def run_problem(job: dict) -> dict:
        pdir = Path("/data") / job["problem"]
        meta = json.loads((pdir / "meta.json").read_text())
        expected = dict(np.load(pdir / "expected.npz"))
        produced: dict[str, np.ndarray] = {}
        lines, ok, last_us, allocated, modules = [], True, None, [], []
        try:
            for k in meta["kernels"]:
                module, function = ctypes.c_void_p(), ctypes.c_void_p()
                check(cuda.cuModuleLoadData(ctypes.byref(module), job["cubins"][k["entry"]]), "cuModuleLoadData")
                modules.append(module)
                check(cuda.cuModuleGetFunction(ctypes.byref(function), module, k["entry"].encode()),
                      f"the entry {k['entry']!r} was not found: cuModuleGetFunction")
                pointers, host, zero = [], {}, []
                for a in k["args"]:
                    n = math.prod(a["shape"])
                    if a.get("intermediate"):
                        data = produced[a["name"]]
                    elif a.get("output"):
                        data = np.zeros(n, _STORED[a["dtype"]])
                    elif "seed" in a:
                        data = encode(np.random.default_rng(a["seed"]).standard_normal(n), a["dtype"])
                    else:
                        data = encode(np.asarray(a["data"]).reshape(-1), a["dtype"])
                    data = np.ascontiguousarray(data)
                    pointer = ctypes.c_uint64()
                    check(cuda.cuMemAlloc_v2(ctypes.byref(pointer), ctypes.c_size_t(max(data.nbytes, 16))), "cuMemAlloc")
                    allocated.append(pointer)
                    check(cuda.cuMemcpyHtoD_v2(pointer, data.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(data.nbytes)), "cuMemcpyHtoD")
                    pointers.append(pointer)
                    host[a["name"]] = data
                    if a["name"] in k.get("zero_outputs", []):
                        zero.append((pointer, data.nbytes))
                params = (ctypes.c_void_p * len(pointers))(*[ctypes.addressof(p) for p in pointers])
                if k.get("smem_bytes", 0) > 48 * 1024:  # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
                    check(cuda.cuFuncSetAttribute(function, 8, k["smem_bytes"]), "cuFuncSetAttribute")

                def start() -> None:
                    check(cuda.cuLaunchKernel(function, k["grid"][0], *k["grid"][1:], k["block"][0], *k["block"][1:],
                                              k.get("smem_bytes", 0), None, params, None), "cuLaunchKernel")

                def clear() -> None:
                    for pointer, nbytes in zero:
                        check(cuda.cuMemsetD8_v2(pointer, 0, ctypes.c_size_t(nbytes)), "cuMemsetD8")

                start()
                check(cuda.cuCtxSynchronize(), "the launch")
                for a in k["args"]:
                    if a.get("output"):
                        out = host[a["name"]].copy()
                        check(cuda.cuMemcpyDtoH_v2(out.ctypes.data_as(ctypes.c_void_p), pointers[k["args"].index(a)],
                                                   ctypes.c_size_t(out.nbytes)), "cuMemcpyDtoH")
                        produced[a["name"]] = out
                us = None
                if job["iters"] > 1:
                    begin = time.perf_counter_ns()
                    start()
                    check(cuda.cuCtxSynchronize(), "the warmup")
                    once = (time.perf_counter_ns() - begin) / 1000
                    # A round is `iters` launches, fewer for a kernel that takes milliseconds.
                    per_round = max(1, min(job["iters"], int(20_000 / once)))
                    for _ in range(min(per_round, 20)):
                        start()
                    check(cuda.cuCtxSynchronize(), "the warmup")
                    rounds = []
                    for _ in range(9):
                        clear()
                        check(cuda.cuCtxSynchronize(), "cuCtxSynchronize")
                        begin = time.perf_counter_ns()
                        for _ in range(per_round):
                            start()
                        check(cuda.cuCtxSynchronize(), "the timed launches")
                        rounds.append((time.perf_counter_ns() - begin) / per_round / 1000)
                    us = sorted(rounds)[len(rounds) // 2]
                for a in k["args"]:
                    if not a.get("output") or a["name"] not in expected:
                        continue
                    ref = expected[a["name"]]
                    got = decode(produced[a["name"]], a["dtype"]).astype(np.float32).reshape(ref.shape)
                    if a["dtype"] in ("bf16", "bool"):
                        ref = ref.astype(np.float32)
                    passed = bool(np.allclose(got, ref, rtol=meta["rtol"], atol=meta["atol"]))
                    err = float(np.max(np.abs(got - ref))) if got.size else 0.0
                    timed = "" if us is None else f"  ({us:.3f} us)"
                    lines.append(f"[{k['entry']}] {'PASS' if passed else 'FAIL'}  {a['name']}: max abs err {err:.3e}{timed}")
                    ok &= passed
                    last_us = us
        except Exception as exc:  # noqa: BLE001 - one problem's failure is its result, not the batch's
            ok = False
            lines.append(f"{type(exc).__name__}: {exc}")
        finally:
            cuda.cuCtxSynchronize()
            for pointer in allocated:
                cuda.cuMemFree_v2(pointer)
            for module in modules:
                cuda.cuModuleUnload(module)
        return {"problem": job["problem"], "ok": ok, "lines": lines, "us": last_us}

    jobs = pickle.loads(zlib.decompress(batch))
    results = [run_problem(job) for job in jobs]
    return zlib.compress(pickle.dumps({"gpu": name.value.decode(), "results": results}))


def _ptxas() -> str:
    found = os.environ.get("PTXAS") or shutil.which("ptxas")
    if not found:
        for site in sys.path:
            candidate = Path(site) / "nvidia" / "cuda_nvcc" / "bin" / "ptxas"
            if candidate.exists():
                found = str(candidate)
                break
    if not found:
        sys.exit("ptxas not found: set $PTXAS, or pip install nvidia-cuda-nvcc-cu12")
    return found


def build(pdir: Path, compiler: str, ptxas: str, flags: list[str]) -> dict[str, bytes] | str:
    """entry -> cubin for every kernel of a problem, or the reason there is none. `compiler` is
    a script and any arguments of its own: "compile.py --disable hint"."""
    meta = json.loads((pdir / "meta.json").read_text())
    cubins = {}
    with tempfile.TemporaryDirectory() as tmp:
        for k in meta["kernels"]:
            ir = pdir / f"{k['entry']}.ir.json"
            r = subprocess.run([sys.executable, *shlex.split(compiler), *flags, str(ir)], capture_output=True, text=True)
            if r.returncode:
                return f"[{k['entry']}] the compiler failed: {r.stderr.strip()[-300:]}"
            ptx, cubin = Path(tmp) / "k.ptx", Path(tmp) / "k.cubin"
            ptx.write_text(r.stdout)
            a = subprocess.run([ptxas, f"-arch={ARCH}", str(ptx), "-o", str(cubin)], capture_output=True, text=True)
            if a.returncode:
                return f"[{k['entry']}] ptxas rejected it: {a.stderr.strip()[:300]}"
            cubins[k["entry"]] = cubin.read_bytes()
    return cubins


@app.local_entrypoint()
def main(problems: str = "", dir: str = "problems", compiler: str = str(REPO / "compile.py"),
         iters: int = 1, flags: str = "", rounds: int = 1, out: str = "", batch_mb: float = 1.0):
    """--problems a,b,c (folders) or --dir. --compiler takes several, comma-separated, each with
    arguments of its own (`"compile.py,compile.py --disable hint,tools/reference.py"`): each
    problem then runs under every one of them in turn, in one container, `--rounds` times in
    alternating order, and each compiler's time is the lowest of its rounds. --flags go to
    every compiler. --out PREFIX also writes each compiler's lines to PREFIX.<compiler>.txt."""
    from concurrent.futures import ThreadPoolExecutor

    if problems:
        folders = [Path(p) for p in problems.split(",") if p]
    else:
        folders = sorted(p for p in Path(dir).iterdir() if (p / "meta.json").exists())
    compilers = [c for c in compiler.split(",") if c]
    ptxas = _ptxas()
    with ThreadPoolExecutor(os.cpu_count() or 2) as pool:
        built = {c: list(pool.map(lambda p: build(p, c, ptxas, flags.split()), folders)) for c in compilers}

    # One job per problem, compiler and round; a problem's jobs sit together, and the compilers
    # swap places from round to round, so no compiler always runs first on a warm cache.
    jobs, report = [], {c: {} for c in compilers}
    for i, pdir in enumerate(folders):
        for r in range(rounds):
            for c in (compilers if r % 2 == 0 else compilers[::-1]):
                cubins = built[c][i]
                if isinstance(cubins, str):
                    report[c][pdir.name] = {"ok": False, "lines": [cubins], "us": None}
                else:
                    jobs.append((c, pdir.name, {"problem": str(pdir.resolve().relative_to(REPO)), "cubins": cubins, "iters": iters}))
    batches, pending, size = [], [], 0
    for job in jobs:
        weight = len(zlib.compress(pickle.dumps(job[2])))
        if pending and size + weight > batch_mb * 1e6:  # a call's arguments stay small enough to go inline
            batches.append(pending)
            pending, size = [], 0
        pending.append(job)
        size += weight
    if pending:
        batches.append(pending)
    gpu = None
    for batch in batches:
        reply = pickle.loads(zlib.decompress(launch.remote(zlib.compress(pickle.dumps([job for _, _, job in batch])))))
        gpu = reply["gpu"]
        for (c, name, _), result in zip(batch, reply["results"]):
            seen = report[c].get(name)
            if seen is None or not result["ok"] or (seen["ok"] and (result["us"] or 0) < (seen["us"] or 0)):
                report[c][name] = result  # a failure, else the round with the lowest time

    code = 0
    for c in compilers:
        failed, text = 0, []
        for pdir in folders:
            result = report[c][pdir.name]
            last = result["lines"][-1] if result["lines"] else ""
            text.append(f"{'PASS' if result['ok'] else 'FAIL'}  {pdir.name:20s} {last}")
            if not result["ok"]:
                failed += 1
                text += ["      " + line for line in result["lines"]]
        text.append(f"\n{len(folders) - failed}/{len(folders)} passed on {gpu or 'no GPU'} ({ARCH}) with {c}")
        if out:
            label = re.sub(r"[^A-Za-z0-9]+", "_", Path(shlex.split(c)[0]).stem + " " + " ".join(shlex.split(c)[1:])).strip("_")
            Path(f"{out}.{label}.txt").write_text("\n".join(text) + "\n")
        if not out or len(compilers) == 1:
            print("\n".join(text))
        else:
            print(text[-1].strip())
        code |= bool(failed)
    if code:
        raise SystemExit(1)
