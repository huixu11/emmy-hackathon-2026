"""Offline tests of the compiler (no GPU needed).

    python -m unittest discover -s tests -v

Every problem under problems/, problems/hidden, tests/problems and tests/problems_packed must compile to PTX
whose entry and parameters match meta.json, and the same PTX on every run. With ptxas on PATH
(or named by $PTXAS) each module must also assemble for sm_89, the f64 ones in both f64 modes.
The checks on the GPU are tools/run_problems.py and tools/run_packed.py.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from ptxc import PTX_LIMIT, CompileError, compile_file  # noqa: E402
from ptxc import dtypes as dt  # noqa: E402
from ptxc import options  # noqa: E402
from ptxc.cse import eliminate_common_subexpressions  # noqa: E402
from ptxc.lanes import Lanes, cell_strides  # noqa: E402
from ptxc.ptx import Instr, PtxBuilder  # noqa: E402
from ptxsim import SimError, run, run_problem  # noqa: E402

PROBLEM_DIRS = [REPO / "problems", REPO / "problems/hidden", REPO / "tests/problems", REPO / "tests/problems_packed"]
KERNELS = sorted(ir for d in PROBLEM_DIRS if d.exists() for ir in d.glob("*/*.ir.json"))
PTXAS = os.environ.get("PTXAS") or shutil.which("ptxas")
# A rewrite that fails on a kernel here is a bug to see, not one for compile_file to step around.
os.environ.setdefault("PTXC_STRICT", "1")


def _launch(ir: Path) -> dict:
    meta = json.loads((ir.parent / "meta.json").read_text())
    entry = ir.name.removesuffix(".ir.json")
    return next(k for k in meta["kernels"] if k["entry"] == entry)


class EveryProblem(unittest.TestCase):
    def test_compiles_to_the_launch_contract(self):
        """The entry is the IR's kernel name and the parameters are meta.json's arg_order."""
        self.assertGreater(len(KERNELS), 150)
        for ir in KERNELS:
            with self.subTest(kernel=f"{ir.parent.name}/{ir.name}"):
                ptx = compile_file(str(ir))
                launch = _launch(ir)
                self.assertIn(".target sm_89", ptx)
                self.assertIn(f".visible .entry {launch['entry']}(", ptx)
                params = re.findall(r"\.param \.u64 param_(\w+)", ptx)
                self.assertEqual(params, launch["arg_order"])
                self.assertIn(f".maxntid {launch['block'][0]}, 1, 1", ptx)
                self.assertLessEqual(len(ptx), PTX_LIMIT)  # the runner's limit on a module

    @unittest.skipUnless(PTXAS, "ptxas not found (set $PTXAS or put it on PATH)")
    def test_assembles_with_ptxas(self):
        with tempfile.TemporaryDirectory() as td:
            for ir in KERNELS:
                for exact in (False, True) if "f64" in ir.parent.name else (False,):
                    with self.subTest(kernel=f"{ir.parent.name}/{ir.name}", exact_f64=exact):
                        path = Path(td) / "k.ptx"
                        path.write_text(compile_file(str(ir), exact_f64=exact))
                        r = subprocess.run([PTXAS, "-arch=sm_89", str(path), "-o", os.devnull],
                                           capture_output=True, text=True)
                        self.assertEqual(r.returncode, 0, r.stderr[-500:])

    def test_same_ptx_on_every_run(self):
        """Nothing may depend on Python's string hashing, which changes from process to process."""
        picks = [ir for ir in KERNELS if ir.parent.name in
                 ("a01_attention", "v_a_rect", "m01_matmul_512", "t_m_f16_128x128x128", "d_f_f16_softmax",
                  "t_s_f16_causal_1x1x64x32")]
        for ir in picks:
            with self.subTest(kernel=ir.parent.name):
                outs = {subprocess.run([sys.executable, str(REPO / "compile.py"), str(ir)], capture_output=True,
                                       text=True, env={**os.environ, "PYTHONHASHSEED": seed}).stdout
                        for seed in ("1", "2", "3")}
                self.assertEqual(len(outs), 1)


class Errors(unittest.TestCase):
    def test_missing_file_is_one_line(self):
        r = subprocess.run([sys.executable, str(REPO / "compile.py"), "no/such/kernel.ir.json"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 1)
        self.assertEqual(r.stdout, "")
        self.assertEqual(len(r.stderr.strip().splitlines()), 1)

    def test_unsupported_input_stops_with_a_message(self):
        """An IR the compiler cannot translate stops it, never with wrong PTX."""
        ir = next(p for p in KERNELS if p.parent.name == "p00_scalar_add")
        raw = json.loads(ir.read_text())
        for node in raw["nodes"].values():
            for out in node["outputs"]:
                out["dtype"] = "f8e4m3"
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / ir.name
            bad.write_text(json.dumps(raw))
            with self.assertRaises(CompileError):
                compile_file(str(bad))


class DataTypes(unittest.TestCase):
    def test_immediates_round_to_the_dtype(self):
        self.assertEqual(dt.immediate(1.0, dt.F32), "0f3F800000")
        self.assertEqual(dt.immediate(0.1, dt.F16), "0f3DCCC000")    # 0.0999755859375
        self.assertEqual(dt.immediate(0.1, dt.BF16), "0f3DCD0000")   # 0.10009765625
        self.assertEqual(dt.immediate(-1e30, dt.F16), "0fFF800000")  # past f16's range: -inf
        self.assertEqual(dt.immediate(0.1, dt.F64), "0d3FB999999999999A")

    def test_integer_identities_clamp(self):
        self.assertEqual(dt.immediate(-1e30, dt.I32), str(-2 ** 31))
        self.assertEqual(dt.immediate(float("inf"), dt.I64), str(2 ** 63 - 1))

    def test_f64_is_computed_in_f32_unless_exact(self):
        """By default an f64 value is held in f32, as emmy's CUDA holds it; --exact-f64 keeps f64."""
        ir = next(p for p in KERNELS if p.parent.name == "d_p_f64_mul")
        default, exact = compile_file(str(ir), exact_f64=False), compile_file(str(ir), exact_f64=True)
        self.assertIn("cvt.rn.f32.f64", default)
        self.assertIn("mul.rn.f32", default)
        self.assertIn("cvt.f64.f32", default)
        self.assertNotIn("mul.rn.f64", default)
        self.assertIn("mul.rn.f64", exact)
        self.assertNotIn("cvt.rn.f32.f64", exact)

    def test_f64_reads_in_loops_split_between_cvt_and_integers(self):
        """In a loop 2 f64 reads in 5 stay cvt and 3 are rounded in integer instructions (the
        f64 unit and the ALUs run side by side); straight-line code reads with cvt alone."""
        looped = compile_file(str(next(p for p in KERNELS if p.parent.name == "c_f64_m01_matmul_512")))
        self.assertGreater(looped.count("cvt.rn.f32.f64"), 0)
        self.assertGreater(looped.count("shf.r.wrap.b32"), looped.count("cvt.rn.f32.f64"))
        straight = compile_file(str(next(p for p in KERNELS if p.parent.name == "d_p_f64_mul")))
        self.assertIn("cvt.rn.f32.f64", straight)
        self.assertNotIn("shf.r.wrap.b32", straight)

    def test_fragments_from_global_load_aligned_pairs_as_words(self):
        """A register's two adjacent f16 values in one aligned word load as that word; where a
        K guard can split the pair (K = 50, odd tiles), each half loads on its own."""
        sdpa = compile_file(str(next(p for p in KERNELS if p.parent.name == "c_f16_x_a_sdpa_b2h4")))
        self.assertIn("ld.global.nc.b32", sdpa)
        self.assertNotIn("ld.global.nc.b16", sdpa)
        odd = compile_file(str(next(p for p in KERNELS if p.parent.name == "t_m_f16_100x70x50")))
        self.assertIn("ld.global.nc.b16", odd)

    def test_integer_f64_reads_round_as_cvt(self):
        """dtypes._read_f64's integer form, run instruction by instruction in numpy, against
        numpy's float32(float64): random bit patterns (NaN and inf among them), exact f32 ties,
        both ends of f32's range and the subnormals between."""
        b = PtxBuilder()
        b.f64_reads = 1  # 2 reads in 5 stay cvt, this one is the integer form
        dt._read_f64(b, "%f0", "%fd0", integer=True)
        x = _f64_samples(np.random.default_rng(5), 50_000)
        got = _interpret(b.flat(), {"%fd0": x.view(np.uint64)})["%f0"].astype(np.uint32).view(np.float32)
        with np.errstate(over="ignore", invalid="ignore"):
            want = x.astype(np.float32)
        nan = np.isnan(want)
        self.assertTrue(np.isnan(got[nan]).all())
        np.testing.assert_array_equal(got[~nan].view(np.uint32), want[~nan].view(np.uint32))

    def test_f64_states_cross_lanes_in_two_halves(self):
        """shfl.sync moves 32 bits: an f64 running max goes over as two halves."""
        ir = next(p for p in KERNELS if p.parent.name == "c_f64_f02_row_softmax")
        ptx = compile_file(str(ir), exact_f64=True)
        self.assertRegex(ptx, r"mov\.b64\s+\{%r\d+, %r\d+\}, %fd\d+;")
        self.assertRegex(ptx, r"mov\.b64\s+%fd\d+, \{%r\d+, %r\d+\};")
        self.assertNotRegex(ptx, r"shfl\.sync\.bfly\.b32\s+%f\d+, %fd")

    def test_names(self):
        self.assertIs(dt.dtype("__half"), dt.F16)
        self.assertIs(dt.dtype("float"), dt.F32)
        self.assertIs(dt.common([dt.I32, dt.F16]), dt.F32)
        self.assertIs(dt.common([dt.I32, dt.F64]), dt.F64)
        with self.assertRaises(CompileError):
            dt.dtype("f8e4m3")


def _f64_samples(rng, n: int) -> np.ndarray:
    """f64 values that exercise a conversion to f32 at every exponent and rounding case."""
    u = np.uint64
    bits = rng.integers(0, 2**64 - 1, n, dtype=np.uint64, endpoint=True)
    edge = (rng.integers(760, 906, n, dtype=np.uint64) << u(52)) | (bits & u(0x800FFFFFFFFFFFFF))  # 2^-263..2^-117
    parts = [bits.view(np.float64), edge.view(np.float64), rng.standard_normal(n)]
    for lo, hi in ((-151, -124), (-20, 20), (126, 129)):
        f = (np.exp2(rng.uniform(lo, hi, n)) * rng.choice([-1, 1], n)).astype(np.float32)
        g = np.nextafter(f, np.float32(np.inf), dtype=np.float32)
        tie = f.astype(np.float64) / 2 + g.astype(np.float64) / 2
        parts += [tie, np.nextafter(tie, -np.inf), np.nextafter(tie, np.inf)]
    parts.append(np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 2.0**-149, 2.0**-150, 2.0**-126, 2.0**128, 5e-324]))
    with np.errstate(over="ignore"):
        return np.concatenate(parts)


def _interpret(lines, regs: dict) -> dict:
    """Run straight-line integer and f32 PTX elementwise over numpy arrays: the instructions
    dtypes._read_f64 emits. 32-bit registers are held in uint64 arrays."""
    m32 = np.uint64(0xFFFFFFFF)

    def val(op):
        if op in regs:
            return regs[op]
        return np.uint64(int(op[2:], 16) if op.startswith("0f") else int(op, 0))

    def f32(v):
        return np.asarray(v, np.uint64).astype(np.uint32).view(np.float32)

    for ins in lines:
        op, (d, *src) = ins.opcode, ins.operands
        if op == "mov.b64" and d.startswith("{"):
            lo, hi = d[1:-1].split(", ")
            regs[lo], regs[hi] = val(src[0]) & m32, val(src[0]) >> np.uint64(32)
            continue
        if op == "mov.b64":
            lo, hi = src[0][1:-1].split(", ")
            regs[d] = (val(hi) << np.uint64(32)) | val(lo)
            continue
        a = [val(s) for s in src]
        if op == "shf.r.wrap.b32":
            r = (((a[1] << np.uint64(32)) | a[0]) >> (a[2] & np.uint64(31))) & m32
        elif op == "shf.l.wrap.b32":
            n = a[2] & np.uint64(31)
            r = ((a[1] << n) | (a[0] >> (np.uint64(32) - n))) & m32
        elif op == "lop3.b32":
            r = np.uint64(0)
            for i in range(8):
                if a[3] >> np.uint64(i) & np.uint64(1):
                    r = r | ((a[0] if i & 4 else ~a[0]) & (a[1] if i & 2 else ~a[1]) & (a[2] if i & 1 else ~a[2]))
            r = r & m32
        elif op == "mul.rn.f32":
            r = (f32(a[0]) * f32(a[1])).view(np.uint32).astype(np.uint64)
        else:
            r = {"and.b32": lambda: a[0] & a[1], "or.b32": lambda: a[0] | a[1], "add.u32": lambda: (a[0] + a[1]) & m32,
                 "max.u32": lambda: np.maximum(a[0], a[1]), "min.u32": lambda: np.minimum(a[0], a[1]),
                 "shr.u32": lambda: a[0] >> a[1], "setp.lt.u32": lambda: a[0] < a[1],
                 "setp.gt.u64": lambda: a[0] > a[1], "selp.b32": lambda: np.where(a[2], a[0], a[1])}[op]()
        regs[d] = r
    return regs


class CommonSubexpressions(unittest.TestCase):
    def _cse(self, *lines):
        out = eliminate_common_subexpressions([Instr(*line) if isinstance(line, tuple) else line for line in lines])
        return [(i.opcode, i.operands) if isinstance(i, Instr) else i for i in out]

    def test_a_recomputation_reads_the_first_result(self):
        out = self._cse(("rcp.rn.f32", ["%f2", "%f1"]), ("st.global.f32", ["[%rd1]", "%f2"]),
                        ("rcp.rn.f32", ["%f3", "%f1"]), ("st.global.f32", ["[%rd1+4]", "%f3"]))
        self.assertEqual(out, [("rcp.rn.f32", ["%f2", "%f1"]), ("st.global.f32", ["[%rd1]", "%f2"]),
                               ("st.global.f32", ["[%rd1+4]", "%f2"])])

    def test_an_f64_round_trip_of_an_f32_is_the_f32(self):
        out = self._cse(("ex2.approx.ftz.f32", ["%f2", "%f1"]), ("cvt.f64.f32", ["%fd1", "%f2"]),
                        ("cvt.rn.f32.f64", ["%f3", "%fd1"]), ("add.rn.f32", ["%f4", "%f3", "%f3"]))
        self.assertEqual(out, [("ex2.approx.ftz.f32", ["%f2", "%f1"]), ("cvt.f64.f32", ["%fd1", "%f2"]),
                               ("add.rn.f32", ["%f4", "%f2", "%f2"])])

    def test_kept_when_a_source_changes_or_a_block_ends(self):
        changed = (("rcp.rn.f32", ["%f2", "%f1"]), ("add.f32", ["%f1", "%f1", "%f4"]), ("rcp.rn.f32", ["%f3", "%f1"]))
        labelled = (("rcp.rn.f32", ["%f2", "%f1"]), "$L1_loop:", ("rcp.rn.f32", ["%f3", "%f1"]))
        twice = (("rcp.rn.f32", ["%f2", "%f1"]), ("rcp.rn.f32", ["%f3", "%f1"]), ("mov.f32", ["%f3", "%f5"]))
        for lines in (changed, labelled, twice):
            with self.subTest(lines=lines):
                self.assertEqual(len(self._cse(*lines)), len(lines))


def _only_kernel(problem: str) -> Path:
    (ir,) = (REPO / problem).glob("*.ir.json")
    return ir


class LaneSharing(unittest.TestCase):
    """Attention's lanes compute a block of keys' scores once between them (ptxc/lanes.py)."""

    A01 = "problems/a01_attention"

    def test_a_row_fills_a_warp(self):
        """a01's Tile is (row block, column block, row, column): numbered with the row axes
        slowest, the 32 lanes of a warp have one row's scores to share; as it stands, 16."""
        ir = _only_kernel(self.A01)
        self.assertIn("trips in blocks of 32", compile_file(ir))
        self.assertIn("trips in blocks of 16", compile_file(ir, disable=("place",)))

    def test_cell_strides(self):
        self.assertEqual(cell_strides([2, 3, 4]), [12, 4, 1])
        self.assertEqual(cell_strides([2, 3, 4], (0, 2, 1)), [12, 1, 3])
        self.assertEqual(cell_strides([2, 3, 4], (2, 1, 0)), [1, 2, 6])

    def test_slots_fit_static_shared_memory(self):
        for problem in (self.A01, "tests/problems/y_s_2x2x32x32", "tests/problems/y_s_2x2x64x32"):
            with self.subTest(problem=problem):
                ptx = compile_file(_only_kernel(problem))
                (size,) = re.findall(r"\.shared \.align 16 \.b8 sh_lanes\[(\d+)\];", ptx)
                self.assertLessEqual(int(size), 48 * 1024)

    def test_off_leaves_no_trace(self):
        ptx = compile_file(_only_kernel(self.A01), disable=("share",))
        for word in ("sh_lanes", "bar.warp.sync", "_cold"):
            self.assertNotIn(word, ptx)

    def test_every_gate_keeps_its_loads(self):
        """A gate's branch goes to a block that reads one register of every load issued since
        the branch or label before the gate, so ptxas cannot move those loads past it. (Gates
        are for a kernel without the hint: with it ptxas issues loads early itself.)"""
        lines = compile_file(_only_kernel(self.A01), disable=("hint",)).splitlines()
        blocks: dict[str, str] = {}   # label -> the text of its block
        label = None
        for line in lines:
            if re.fullmatch(r"\$L\d+_\w+:", line):
                label = line[:-1]
            elif label is not None:
                blocks[label] = blocks.get(label, "") + line + "\n"
        gates, loads = 0, []
        for line in lines:
            if re.fullmatch(r"\$L\d+_\w+:", line):
                loads = []
            elif re.match(r"\s+ld\.(global|shared)", line):
                loads.append(re.search(r"%[a-z]+\d+", line)[0])
            elif m := re.match(r"\s+@%p\d+ bra\s+(\$L\d+_cold);", line):
                gates += 1
                self.assertTrue(loads, "a gate with no load to keep")
                used = set(re.findall(r"%[a-z]+\d+", blocks[m[1]]))
                self.assertLessEqual(set(loads), used)
                self.assertIn("st.shared.f32\t[sh_lanes]", blocks[m[1]])
                self.assertTrue(blocks[m[1]].rstrip("}\n").endswith("ret;"))
                loads = []
            elif re.match(r"\s+(@%p\d+ )?bra\s", line):
                loads = []
        self.assertGreater(gates, 0)

    def test_gates_only_without_the_hint_and_with_batches_of_f32(self):
        a01 = _only_kernel(self.A01)
        self.assertNotIn("_cold", compile_file(a01))  # 4 blocks: the hint, and ptxas places the loads
        self.assertIn("_cold", compile_file(a01, disable=("hint",)))
        self.assertNotIn("_cold", compile_file(a01, disable=("hint", "batch")))
        self.assertNotIn("_cold", compile_file(_only_kernel("tests/problems/c_f64_a01_attention")))

    def test_the_replay_takes_the_exponentials_out_of_every_trip(self):
        """Online softmax kept trip by trip: with the replay each lane takes the two
        exponentials of its own trip only, per row; without it, of every trip of the block."""
        ir = _only_kernel("tests/problems/x_a_16")
        with_replay, without = compile_file(ir, disable=("block",)), compile_file(ir, disable=("block", "scan"))
        self.assertIn("replayed", with_replay)
        self.assertLess(with_replay.count("ex2.approx"), without.count("ex2.approx"))

    def test_same_bits_as_unshared(self):
        """With no sum regrouped (block and split off) sharing changes which lane computes a
        value and never the value: in the simulator the outputs are the same bytes, whatever
        else is on. x_a_16 has threads without a cell, v_a_32x64 its rows in two parts,
        w_a_sdpa its keys stored by rows."""
        exact = ("block", "split")
        for problem, others in (("tests/problems/x_a_16", ("scan", "batch", "place", "hint", "unroll", "pad", "oneexp")),
                                ("tests/problems/y_a_64x64x32x64", ("scan", "hint")),
                                ("tests/problems/v_a_32x64", ("mix",)), ("tests/problems/w_a_sdpa", ())):
            pdir = REPO / problem
            want = _simulated(pdir, ("share",))
            for off in [exact] + [exact + (other,) for other in others]:
                with self.subTest(problem=problem, off=off):
                    got = _simulated(pdir, off)
                    self.assertEqual(want.keys(), got.keys())
                    for name in want:
                        self.assertEqual(want[name].tobytes(), got[name].tobytes())

    def test_softmax_by_block(self):
        """Online softmax updated once for a block of keys: the block's max by butterfly, one
        exponential pair a lane, and the normaliser as parts added up after the loop. The sums
        are regrouped, so the result is checked against the problem's tolerance."""
        pdir = REPO / "problems/hidden/h_a1_attention_96"
        by_block, by_trip = compile_file(_only_kernel(str(pdir.relative_to(REPO)))), \
            compile_file(_only_kernel(str(pdir.relative_to(REPO))), disable=("block",))
        self.assertIn("the max of this block's scores", by_block)
        self.assertIn("parts of acc3", by_block)
        self.assertIn("shfl.sync.bfly", by_block)
        self.assertNotIn("shfl.sync.bfly", by_trip)
        self.assertNotIn("replayed", by_block)
        self.assertTrue(run_problem(pdir, compile_file).ok)

    def test_lanes_share_a_key_stored_by_rows(self):
        """k[key, d]: two lanes read 64 bytes each of a key's row of 32 and add their parts of
        the dot product; kt[d, key] puts the lanes' elements side by side as it is."""
        pdir = REPO / "tests/problems/w_a_sdpa"
        ir = _only_kernel(str(pdir.relative_to(REPO)))
        self.assertIn("2 lanes compute one trip's shared part together", compile_file(ir))
        self.assertNotIn("lanes compute one trip's shared part together", compile_file(ir, disable=("split",)))
        self.assertNotIn("lanes compute one trip's shared part together", compile_file(_only_kernel(self.A01)))
        self.assertTrue(run_problem(pdir, compile_file).ok)

    def test_a_row_of_22_cells_takes_32_lanes(self):
        """16 rows of 22 cells in 512 threads: each row on a warp, and the 10 lanes left over
        share the work and store nothing."""
        pdir = REPO / "tests/problems/y_a_16x64x512x64"
        ir = _only_kernel(str(pdir.relative_to(REPO)))
        padded = compile_file(ir)
        self.assertIn("trips in blocks of 32", padded)
        self.assertRegex(padded, r"@%p\d+ st\.global")
        self.assertNotIn("sh_lanes", compile_file(ir, disable=("pad",)))
        self.assertTrue(run_problem(pdir, compile_file).ok)

    def test_a_row_in_two_parts(self):
        """32 rows of 22 cells in 768 threads have no room for 32 lanes a row: 16 cells go on
        a group of 16 lanes and 6 on a group of 8, the body lowered for each. Rows of 11
        cells would need a group of 4, too small to pay."""
        pdir = REPO / "tests/problems/v_a_32x64"
        ir = _only_kernel(str(pdir.relative_to(REPO)))
        parts = compile_file(ir)
        self.assertEqual(re.findall(r"trips in blocks of (\d+)", parts), ["16", "8"])
        self.assertNotIn("sh_lanes", compile_file(ir, disable=("pad",)))
        self.assertTrue(run_problem(pdir, compile_file).ok)
        _same_bits(self, "tests/problems/v_a_32x64", ("mix",))  # which thread has which part changes no value
        # Rows of 11 cells as 8 + 3: a part of 4 lanes, which pays only when the parts take turns.
        cross = _only_kernel("tests/problems/x_a_cross")
        self.assertEqual(re.findall(r"trips in blocks of (\d+)", compile_file(cross)), ["4", "4"])
        self.assertNotIn("sh_lanes", compile_file(cross, disable=("mix",)))
        self.assertTrue(run_problem(REPO / "tests/problems/x_a_cross", compile_file).ok)

    def test_weights_side_by_side(self):
        """With one row a thread, a lane's slot is one weight wide, so four keys' weights are one
        vector load; and what every unrolled block loads alike is loaded once. Neither changes
        a value."""
        problem = "tests/problems/y_a_48x32x48x32"
        ir = _only_kernel(problem)
        self.assertIn("ld.shared.v4.f32", compile_file(ir))
        self.assertNotIn("ld.shared.v4.f32", compile_file(ir, disable=("tight",)))
        self.assertLess(compile_file(ir).count("ld.global"), compile_file(ir, disable=("keep",)).count("ld.global"))
        _same_bits(self, problem, ("tight",))
        _same_bits(self, problem, ("keep",))
        # Where lanes share a key, the first of them stores the weight, in the key's place.
        self.assertRegex(compile_file(_only_kernel("tests/problems/y_s_1x4x128x64")), r"@%p\d+ st\.shared\.f32")
        _same_bits(self, "tests/problems/y_s_4x2x32x64", ("tight",))

    def test_blocks_unrolled_when_the_registers_allow(self):
        """With the hint a shared loop's blocks follow one another, unless what the loop holds
        throughout (a01: 4 query rows of 64) leaves a block no registers."""
        hidden = _only_kernel("problems/hidden/h_a1_attention_96")  # 4 rows of 48, 3 blocks
        self.assertNotRegex(compile_file(hidden), r"\$L\d+_block:")
        self.assertRegex(compile_file(hidden, disable=("unroll",)), r"\$L\d+_block:")
        self.assertRegex(compile_file(_only_kernel(self.A01)), r"\$L\d+_block:")


class Regrouped(unittest.TestCase):
    """Rewrites outside attention: who folds which element, and how partials meet."""

    def test_a_long_sum_is_dealt_in_vectors(self):
        """128 threads sum 65536 elements: each takes runs of 4 neighbours, a vector load, into
        4 partials. A sum of 4096 (32 trips) is left as the IR has it."""
        pdir = REPO / "problems/r02_big_sum"
        ir = _only_kernel("problems/r02_big_sum")
        dealt, plain = compile_file(ir), compile_file(ir, disable=("deal",))
        self.assertIn("ld.global.nc.v4.f32", dealt)
        self.assertNotIn("ld.global.nc.v4.f32", plain)
        self.assertNotEqual(dealt, compile_file(ir, disable=("chains",)))
        self.assertNotIn("ld.global.nc.v4.f32", compile_file(_only_kernel("problems/hidden/h_r1_sum_4096")))
        for off in ((), ("chains",), ("deal",)):
            self.assertTrue(run_problem(pdir, lambda ir, off=off: compile_file(ir, disable=off)).ok, off)

    def test_a_small_tree_is_folded_in_registers(self):
        """4 partials: every thread reads them and folds them as the tree pairs them, with one
        barrier where there were three, and the same bits. 3 states of 16 partials keep the tree."""
        ir = _only_kernel("problems/f03_l2norm")
        folded, tree = compile_file(ir), compile_file(ir, disable=("tree",))
        self.assertIn("folded in registers", folded)
        self.assertEqual((folded.count("bar.sync"), tree.count("bar.sync")), (1, 3))
        for problem in ("problems/f03_l2norm", "problems/r04_row_sum", "problems/f02_row_softmax"):
            _same_bits(self, problem, ("tree",))
        self.assertIn("tree stride", compile_file(_only_kernel("tests/problems/t_s_f16_mask_1x2x64x64")))

    def test_one_exponential_of_two(self):
        """Online softmax's exp(m - g) and exp(s - g), g = max(m, s): one of them is exp(0).
        One exp is taken, in the loop and where two partial states merge, with the same bits."""
        ir = _only_kernel("problems/f02_row_softmax")
        self.assertLess(compile_file(ir).count("ex2.approx"), compile_file(ir, disable=("oneexp",)).count("ex2.approx"))
        for problem in ("problems/f02_row_softmax", "tests/problems/v_a_256x16", "tests/problems/u_f_masked_softmax"):
            _same_bits(self, problem, ("oneexp",))

    def test_idle_threads_join_the_cells(self):
        """64 cells in a block of 256 threads: each cell gets 4 lanes, which take the trips of
        its sums in turn and add up; one of them stores."""
        pdir = REPO / "tests/problems/w_m_skinny"
        ir = _only_kernel("tests/problems/w_m_skinny")
        spread = compile_file(ir)
        self.assertIn("the sums of the cell's 4 lanes added up", spread)
        self.assertRegex(spread, r"@%p\d+ st\.global")
        self.assertNotIn("shfl.sync", compile_file(ir, disable=("spread",)))
        self.assertTrue(run_problem(pdir, compile_file).ok)
        self.assertNotIn("lanes added up", compile_file(_only_kernel("problems/m02_matmul_rect")))  # no thread to spare

    def test_two_patches_a_thread_in_a_tiled_matmul(self):
        """Half the block's threads compute two patches each and share what both read; the
        other half only fill the tiles. Every sum keeps its order: the same bits."""
        ir = _only_kernel("problems/hidden/h_m1_matmul_256")
        jammed, plain = compile_file(ir), compile_file(ir, disable=("jam",))
        self.assertEqual(jammed.count("fma.rn.f32"), 2 * plain.count("fma.rn.f32"))
        self.assertLess(jammed.count("ld.shared"), 2 * plain.count("ld.shared"))
        _same_bits(self, "problems/hidden/h_m1_matmul_256", ("jam",))
        self.assertEqual(compile_file(_only_kernel("problems/m02_matmul_rect")),
                         compile_file(_only_kernel("problems/m02_matmul_rect"), disable=("jam",)))  # no shared tiles


def _simulated(pdir: Path, off: tuple[str, ...]) -> dict[str, np.ndarray]:
    """The output buffers of a one-kernel problem, run in ptxsim with its checks on."""
    (k,) = json.loads((pdir / "meta.json").read_text())["kernels"]
    buffers = {}
    for a in k["args"]:
        n = int(np.prod(a["shape"]))
        if a.get("output"):
            buffers[a["name"]] = np.zeros(n, np.float32)
        elif "seed" in a:
            buffers[a["name"]] = np.random.default_rng(a["seed"]).standard_normal(n).astype(np.float32)
        else:
            buffers[a["name"]] = np.asarray(a["data"], np.float32).reshape(-1)
        assert a["dtype"] == "f32", a
    run(compile_file(pdir / f"{k['entry']}.ir.json", disable=off), k["grid"][0], k["block"][0], buffers,
        k.get("smem_bytes", 0))
    return {a["name"]: buffers[a["name"]] for a in k["args"] if a.get("output")}


def _same_bits(case: unittest.TestCase, problem: str, off: tuple[str, ...], base: tuple[str, ...] = ()) -> None:
    """The problem's outputs in the simulator are the same bytes with the rewrites `off` switched off."""
    pdir = REPO / problem
    want, got = _simulated(pdir, base), _simulated(pdir, base + off)
    case.assertEqual(want.keys(), got.keys())
    for name in want:
        case.assertEqual(want[name].tobytes(), got[name].tobytes(), f"{problem}: {name} with {off} off")


class GuardedLoads(unittest.TestCase):
    ROLL = REPO / "tests/problems/u_p_roll"  # roll(x, 7) - x: the IR loads x[i - 7] and x[i + n - 7], and selects

    def test_a_select_among_loads_reads_the_chosen_element_only(self):
        ir = _only_kernel(str(self.ROLL.relative_to(REPO)))
        guarded, plain = compile_file(ir), compile_file(ir, disable=("guard",))
        self.assertEqual(guarded.count("selp.b32"), 4)  # an index chosen for each of a thread's 4 elements
        self.assertNotIn("selp.b32", plain)
        self.assertNotIn("selp.f32", guarded)

    def test_no_read_outside_the_buffer(self):
        self.assertTrue(run_problem(self.ROLL, compile_file).ok)
        with self.assertRaisesRegex(SimError, "outside every buffer"):
            run_problem(self.ROLL, lambda ir: compile_file(ir, disable=("guard",)))


class Options(unittest.TestCase):
    def test_names(self):
        self.assertEqual(options.parse("share,scan"), ("share", "scan"))
        self.assertEqual(options.parse("share+scan"), ("share", "scan"))
        self.assertEqual(options.parse(None), ())
        self.assertEqual(set(options.parse("all")), set(options.REWRITES))
        with self.assertRaises(ValueError):
            options.parse("no_such_rewrite")

    def test_switched_for_one_compile_only(self):
        before = {name: options.on(name) for name in options.REWRITES}
        with options.switched(off=("share", "hint")):
            self.assertFalse(options.on("share"))
            with options.switched(on=("hint",)):
                self.assertTrue(options.on("hint"))
            self.assertFalse(options.on("hint"))
        self.assertEqual(before, {name: options.on(name) for name in options.REWRITES})

    def test_one_wave_of_blocks_may_use_every_register(self):
        """.minnctapersm 1 for a launch of a few blocks; of up to 128 where lanes share work,
        if the data is f32."""
        skinny = _only_kernel("tests/problems/w_m_skinny")  # 1 block
        self.assertIn(".minnctapersm 1", compile_file(skinny))
        self.assertNotIn(".minnctapersm", compile_file(skinny, disable=("hint",)))
        self.assertNotIn(".minnctapersm", compile_file(_only_kernel("problems/m01_matmul_512")))  # 128 blocks
        a02 = _only_kernel("problems/a02_attention_128")  # 128 blocks, lanes share
        self.assertIn(".minnctapersm 1", compile_file(a02))
        self.assertNotIn(".minnctapersm", compile_file(a02, disable=("share",)))
        self.assertNotIn(".minnctapersm", compile_file(_only_kernel("tests/problems/c_f64_a02_attention_128")))

    def test_a_rewrite_that_fails_is_left_out(self):
        """What the optional rewrites cannot do, the plain lowering does, and says so."""
        ir = _only_kernel(LaneSharing.A01)
        plain = compile_file(ir, disable=tuple(options.REWRITES))
        with mock.patch.object(Lanes, "_lane_slots", side_effect=RuntimeError("no slots today")):
            said = io.StringIO()
            with contextlib.redirect_stderr(said):
                self.assertEqual(compile_file(ir, strict=False), plain)
            self.assertIn(f"lowered without {'+'.join(options.REWRITES)}, which failed: RuntimeError: no slots today",
                          said.getvalue())
            with self.assertRaises(RuntimeError):
                compile_file(ir, strict=True)
        self.assertNotEqual(compile_file(ir), plain)


_SIM_HEAD = """.version 8.0
.target sm_89
.address_size 64

.shared .align 4 .b8 sh[128];

.visible .entry k(
\t.param .u64 param_x,
\t.param .u64 param_y
)
{
\t.reg .b64\t%rd<4>;
\t.reg .b32\t%r<4>;
\t.reg .f32\t%f<4>;
\tld.param.u64\t%rd0, [param_x];
\tld.param.u64\t%rd1, [param_y];
\tmov.u32\t%r0, %tid.x;
\tmul.wide.u32\t%rd2, %r0, 4;
\tadd.s64\t%rd0, %rd0, %rd2;
\tadd.s64\t%rd1, %rd1, %rd2;
\tld.global.f32\t%f0, [%rd0];
"""


class Simulator(unittest.TestCase):
    """ptxsim runs the PTX of a launch on numpy, and reports what a GPU leaves undefined."""

    def _run(self, body: str, threads: int = 32):
        x = np.arange(threads, dtype=np.float32)
        y = np.zeros(threads, np.float32)
        run(_SIM_HEAD + body + "\tret;\n}\n", 1, threads, {"x": x, "y": y})
        return x, y

    def test_a_problem_passes(self):
        result = run_problem(REPO / "tests/problems/x_a_16", compile_file)
        self.assertTrue(result.ok, result.lines)
        self.assertEqual(result.threads, 256)

    def test_arithmetic_per_thread(self):
        x, y = self._run("\tfma.rn.f32\t%f1, %f0, 0f40000000, 0f3F800000;\n\tst.global.f32\t[%rd1], %f1;\n")
        np.testing.assert_array_equal(y, 2 * x + 1)

    def test_a_neighbours_value_through_shared_memory(self):
        """Each lane stores its value and, past the barrier, reads the next lane's."""
        through = ("\tmov.u32\t%r1, sh;\n\tmad.lo.u32\t%r2, %r0, 4, %r1;\n\tst.shared.f32\t[%r2], %f0;\n"
                   "{barrier}\tadd.u32\t%r3, %r0, 1;\n\tand.b32\t%r3, %r3, 31;\n\tmad.lo.u32\t%r3, %r3, 4, %r1;\n"
                   "\tld.shared.f32\t%f1, [%r3];\n\tst.global.f32\t[%rd1], %f1;\n")
        x, y = self._run(through.format(barrier="\tbar.warp.sync\t0xffffffff;\n"))
        np.testing.assert_array_equal(y, np.roll(x, -1))
        with self.assertRaisesRegex(SimError, "no barrier between"):
            self._run(through.format(barrier=""))

    def test_a_read_outside_the_buffer(self):
        with self.assertRaisesRegex(SimError, "outside every buffer"):
            self._run("\tld.global.f32\t%f1, [%rd0+4096];\n")

    def test_a_register_read_before_it_is_written(self):
        with self.assertRaisesRegex(SimError, "read before it is written"):
            self._run("\tst.global.f32\t[%rd1], %f3;\n")


if __name__ == "__main__":
    unittest.main()
