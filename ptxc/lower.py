"""Statement lowering: walk the Kernel IR body and emit PTX for every statement.

There is one `visit_<Statement>` method per IR statement kind. The walk tracks IR names in
`Scopes`: an integer name (an axis, a loop counter, an integer Let) maps to a `Lin`, an f32 name
maps to its operand, a register such as %f3 or an immediate such as 0f3F800000. The shape each
loop takes (loops.py) and the tensor-core statements (tensorcore.py) are mixins of the same class.
"""

from __future__ import annotations

import dataclasses
import math
from collections import Counter

from emmy.compiler.ir.expr import Literal
from emmy.compiler.ir.kernel.ir import Smem
from emmy.compiler.ir.stmt.leaves import Accum, Assign, Load, Select

from . import dtypes as dt
from . import options
from .cse import eliminate_common_subexpressions
from .errors import CompileError
from .facts import Fact
from .fmath import ONE
from .index import ZERO, IndexCompiler, Lin
from .irtree import defines, names_used, statements, string_leaves, walk
from .kernel import Kernel
from .jam import jammed
from .lanes import Lanes, cell_strides, padded_strides
from .loops import Loops
from .ptx import PtxBuilder, address, is_register, register_class, render_module, vector
from .scope import Scopes
from .tensorcore import TensorCores
from .vectorize import vectorize_loads

_STATIC_SMEM_LIMIT = 48 * 1024  # larger shared memory must be the launch's dynamic allocation
_SMEM_POOL = "sh_pool"
# The most blocks a launch may have for .minnctapersm 1 (ptx.render_module). A GPU runs up to
# 100 or 200 blocks one to a multiprocessor, but the hint was only a gain for the launches of a
# few blocks, which wait on each block's own chain of loads: over the problems of more than
# 4 us that share no lanes, on an L40S, 0.94x the time with 1 block, 0.91x with 2 to 4, 0.98x
# with 5 to 16, and 1.00x to 1.03x with 17 to 128.
_ONE_WAVE = 16
# Where lanes share work the hint decides how the loops load (lanes._ahead), and there it was a
# gain up to the largest launch measured, 128 blocks: fewer than an RTX 5090 (170) or an L40S
# (142) has multiprocessors, so no two blocks need one.
_ONE_WAVE_SHARED = 128
# The most values, partials times states, of a halving tree that every thread folds in registers
# (_tree_in_registers).
_TREE_IN_REGISTERS = 12


def one_wave(kernel: Kernel, shared: bool) -> bool:
    """Does `kernel` get .minnctapersm 1? `shared`: its lanes share work (then only with f32
    data throughout: lanes._ahead)."""
    if not options.on("hint") or kernel.grid is None:
        return False
    if not shared:
        return kernel.grid <= _ONE_WAVE
    return kernel.grid <= _ONE_WAVE_SHARED and all(dt.dtype(b.dtype) is dt.F32 for b in kernel.buffers.values())
_GLOBAL_ALIGN = 16  # buffer base alignment; the IR's own v4 accesses rely on at least this


@dataclasses.dataclass(frozen=True)
class SharedArray:
    """One Smem array: its own static symbol, or a byte offset into the dynamic pool."""

    symbol: str
    offset: int
    extents: tuple[int, ...]
    align: int
    dtype: dt.DType = dt.F32

    @property
    def nbytes(self) -> int:
        return math.prod(self.extents) * self.dtype.nbytes


class KernelLowering(Loops, Lanes, TensorCores):
    def __init__(self, kernel: Kernel, unroll_scale: float = 1.0, lane_slot: int | None = None) -> None:
        # (two cells a thread where that applies: jam.py; the loops that compute both are
        # twice the size and unroll as they did)
        kernel, self._jammed = jammed(kernel)
        self.kernel = kernel
        # The unrolling budgets below are multiplied by this; compile_file lowers it when the
        # PTX would not fit the runner (0: only what the IR asks for or fragments need).
        self.unroll_scale = unroll_scale
        self.b = PtxBuilder()
        self.scopes = Scopes()
        self.idx = IndexCompiler(self.b, self.scopes)
        self.shared: dict[str, SharedArray] = {}
        self.globals: dict[str, str] = {}  # buffer name -> register with its global address
        self.exit_label: str | None = None
        # Whether a loop may be unrolled without the IR asking; False inside a loop whose body
        # would grow past _ENCLOSING_UNROLL_BUDGET that way.
        self._unroll_room = True
        # Inside the body of a loop emitted as a real loop. f64 reads there use the f64 unit and
        # the integer ALUs both (dtypes._read_f64).
        self._in_loop = False
        self._trips: list[tuple[str, int]] = []  # (variable, trip) of the unrolled copies being emitted
        # Load site -> registers that already hold its values (see _prefetch_plan).
        self._prefetched: dict[tuple, tuple[list[str], dt.DType]] | None = None
        # Accumulators computed once for the copies that always equal them
        # (_equal_accumulators): loop body -> {copy: the accumulator it equals}; and, while a
        # trip is emitted, its copies and the accumulators they follow.
        self._merged: dict[int, dict[str, str]] = {}
        self._copies: dict[str, str] = {}
        self._followed: set[str] = set()
        self._types: dict[str, dt.DType] = {}  # value name -> its dtype (f32 when not listed)
        # Lane sharing (lanes.py): the statements directly in the Tile, where every lane of a
        # group is at the same place; name -> the lane group that holds one value of it; and
        # the shared array it declares, after _plan_shared's.
        self._tile_top: set[int] = set()
        self._lane_group: dict[str, int] = {}
        self._late_shared: list[str] = []
        # f32 values in a thread's slot (None: as many as there is room for), and how many the
        # kernel's loops used.
        self.lane_slot = lane_slot
        self.lane_need = 0
        self._has_cell: str | None = None  # the predicate of a lane with a cell, where not all have one
        self._dealt: dict[int, int] = {}   # loop body -> the neighbours a trip of it takes (loops._deal)
        self._chains: dict[int, dict[str, list[str]]] = {}  # dealt loop body -> accumulator -> its other partials
        self._spread = 1                   # lanes a cell has, when the launch has threads to spare
        self._kept: dict | None = None     # in unrolled blocks: the loads every block has alike (lanes._shared_part)
        self._within = ""                  # the lane's number within its row or cell, where rows have lanes of their own
        self._tile_body: list = []
        self._tile_extents: dict[str, int] = {}
        self._cold: list[str] = []  # the labels the gates branch to (lanes._gate)
        self._held = 0  # values the loads of the shared loop being emitted may hold ahead (lanes.Plan)
        self._frags: dict[str, list[list[str]]] = {}  # fragment array -> registers of each fragment
        # How often each name appears anywhere in the kernel, definitions included.
        self._name_counts = Counter(leaf for node in walk(kernel.body)
                                    for leaf in string_leaves(node))

    def run(self) -> str:
        """The complete PTX module for the kernel."""
        shared_decls = self._plan_shared()
        for name in self.kernel.params:
            generic, glob = self.b.reg("b64"), self.b.reg("b64")
            self.b.emit("ld.param.u64", generic, f"[{_param_symbol(name)}]")
            self.b.emit("cvta.to.global.u64", glob, generic)
            self.idx.assume(glob, Fact(div=_GLOBAL_ALIGN))
            self.idx.depth[glob] = 0  # defined in the prologue, ahead of every scope
            self.globals[name] = glob
        self._stmts(self.kernel.body)
        if self.exit_label:
            self.b.place(self.exit_label)
        self.b.emit("ret")
        self.b.lines = vectorize_loads(eliminate_common_subexpressions(self.b.flat()), self._alignment)
        if self._cold:
            self.b.lines = self._cold_blocks(self.b.lines)
        return render_module(
            self.kernel.entry,
            [_param_symbol(name) for name in self.kernel.params],
            shared_decls + self._late_shared,
            self.b,
            max_threads=self.kernel.block,
            one_wave=one_wave(self.kernel, bool(self.lane_need)),
        )

    def _plan_shared(self) -> list[str]:
        """Lay out every Smem array of the kernel up front and return the module declarations.

        Up to 48 KiB, each array is its own static .shared symbol. Beyond that, static shared
        memory is not allowed: the arrays are packed, in declaration order, into the dynamic
        pool the launch allocates (meta.json's smem_bytes).
        """
        smems: dict[str, object] = {}
        for node in walk(self.kernel.body):
            if isinstance(node, Smem):
                smems.setdefault(node.name, node)
        layout, end = [], 0
        for smem in smems.values():
            esize = dt.dtype(smem.dtype).nbytes
            align = max(smem.align, esize)
            offset = -(-end // align) * align
            layout.append((smem, offset, align))
            end = offset + math.prod(smem.extents) * esize

        if end <= _STATIC_SMEM_LIMIT:
            for smem, _, align in layout:
                self.shared[smem.name] = SharedArray(f"sh_{smem.name}", 0, tuple(smem.extents), align,
                                                     dt.dtype(smem.dtype))
                self.idx.assume(f"sh_{smem.name}", Fact(div=align))
            return [f".shared .align {a.align} .b8 {a.symbol}[{a.nbytes}];" for a in self.shared.values()]

        available = self.kernel.dynamic_smem_bytes
        if available is not None and available < end:
            raise CompileError(f"shared arrays need {end} bytes, the launch provides {available}")
        pool_align = max(align for _, _, align in layout)
        self.idx.assume(_SMEM_POOL, Fact(div=pool_align))
        for smem, offset, align in layout:
            self.shared[smem.name] = SharedArray(_SMEM_POOL, offset, tuple(smem.extents), align,
                                                 dt.dtype(smem.dtype))
        return [f".extern .shared .align {pool_align} .b8 {_SMEM_POOL}[];  // {end} bytes, dynamic"]

    def _alignment(self, operand: str) -> int:
        """The largest power of two an address operand is known to be a multiple of."""
        div = self.idx.facts.get(operand, Fact()).div
        return 1 << 30 if div == 0 else div & -div

    def _stmts(self, body, *, annotate: bool = True) -> None:
        stmts = list(body)
        guarded = self._guarded_selects(stmts)
        paired = self._exp_pairs(stmts)
        i = 0
        while i < len(stmts):
            stmt, after = stmts[i], stmts[i + 1] if i + 1 < len(stmts) else None
            if annotate:
                self.b.comment(stmt.pretty()[0].strip())
            if id(stmt) in guarded:
                if guarded[id(stmt)] is not None:
                    self._select_load(stmt, guarded[id(stmt)])
                i += 1
                continue
            if id(stmt) in paired:
                if paired[id(stmt)] is not None:
                    self._exp_pair(*paired[id(stmt)])
                i += 1
                continue
            if self._is_fma_pair(stmt, after):
                if annotate:
                    self.b.comment(after.pretty()[0].strip())
                self._fma(stmt, after)
                i += 2
                continue
            visit = getattr(self, f"visit_{type(stmt).__name__}", None)
            if visit is None:
                raise CompileError(f"unsupported IR statement {type(stmt).__name__}")
            visit(stmt)
            i += 1

    def _exp_pairs(self, stmts: list) -> dict[int, tuple | None]:
        """The pairs of exponentials among `stmts` of which one is exp(0), each under its
        first exp (the second exp, and a difference not yet computed there, with None):

            g = maximum(a, b);  da = a - g;  ea = exp(da);  db = b - g;  eb = exp(db)

        which is online softmax's step and the merge of two of its states. g is a or b, so
        one of the differences is x - x and its exp is 1; _exp_pair takes one exp."""
        if not options.on("oneexp"):
            return {}
        found: dict[int, tuple | None] = {}
        plain = [s for s in stmts if isinstance(s, Assign)]
        at = {id(s): k for k, s in enumerate(stmts)}
        for top in plain:
            if top.op.name != "maximum" or len(top.args) != 2 or top.args[0] == top.args[1]:
                continue
            diffs, exps = [], []
            for x in top.args:
                diff = [s for s in plain if s.op.name == "subtract" and tuple(s.args) == (x, top.name)]
                exp = [s for s in plain if diff and s.op.name == "exp" and tuple(s.args) == (diff[0].name,)]
                if len(diff) != 1 or len(exp) != 1:
                    break
                diffs.append(diff[0])
                exps.append(exp[0])
            else:
                group = [top, *diffs, *exps]
                first = min(exps, key=lambda s: at[id(s)])
                typed = top.dtype is not None or all(self._types.get(x) is dt.F32 for x in top.args)
                if not typed or any(s.dtype is not None and dt.dtype(s.dtype) is not dt.F32 for s in group) \
                        or any(id(s) in found for s in group) \
                        or at[id(top)] > min(at[id(s)] for s in diffs) or any(at[id(d)] > at[id(e)] for d, e in zip(diffs, exps)):
                    continue
                late = [d for d in diffs if at[id(d)] > at[id(first)]]
                if any(self._reads_between(stmts, at[id(first)], at[id(d)], d) for d in late):
                    continue
                found[id(first)] = (top, diffs, exps, late)
                found.update((id(s), None) for s in exps if s is not first)
                found.update((id(d), None) for d in late)
        return found

    def _reads_between(self, stmts: list, lo: int, hi: int, stmt) -> bool:
        """Whether a statement of stmts[lo:hi] defines what `stmt` reads: then `stmt` cannot move up to lo."""
        needs = set(stmt.args)
        return any(needs & defines(between) for between in stmts[lo:hi])

    def _exp_pair(self, top, diffs, exps, late) -> None:
        """ea, eb = exp(a - g), exp(b - g) for g = max(a, b), with one exp taken (_exp_pairs).

        Where a >= b, g is a: da is a - a, and ea is exp(0) = 1, or NaN when a is not finite;
        that is 1 + da. eb is exp(db). Where a < b it is the other way round, and with a NaN
        among them max keeps the other operand, the comparison fails, and the same holds. So
        the one exp is of whichever difference is not x - x, and the results are the bits two
        exps give, as long as exp(0) is exactly 1 (it is in fmath._exp: 2^0 times 1 + 0)."""
        for diff in late:  # not computed yet: its turn comes after the first exp
            self.visit_Assign(diff)
        a, b = (self._value(name, dt.F32) for name in top.args)
        da, db = (self._value(diff.name, dt.F32) for diff in diffs)
        first, other, e, one_a, one_b = self.b.reg("pred"), self.b.reg("f32"), self.b.reg("f32"), self.b.reg("f32"), self.b.reg("f32")
        self.b.emit("setp.ge.f32", first, a, b)
        self.b.emit("selp.f32", other, db, da, first)
        dt.emit(self.b, "exp", e, [other], dt.F32)
        self.b.emit("add.f32", one_a, da, ONE)
        self.b.emit("add.f32", one_b, db, ONE)
        for stmt, (yes, no) in zip(exps, ((one_a, e), (e, one_b))):
            self._types[stmt.name] = dt.F32
            self.b.emit("selp.f32", self._register(stmt.name, dt.F32), yes, no, first)

    def _is_fma_pair(self, stmt, after) -> bool:
        """`p = multiply(a, b)` directly followed by `acc <- add(base, p)` (base is acc itself
        when the IR names none), with p used nowhere else: one fma, a single rounding, as nvcc
        contracts the reference's `acc += a * b` and online softmax's `acc * alpha + v * beta`.
        f64 held in f32 (the default) counts as f32: Emmy's CUDA multiplies it as a float."""
        return (isinstance(stmt, Assign) and stmt.op.name == "multiply"
                and isinstance(after, Accum) and after.op.name == "add" and after.value == stmt.name
                and dt.is_f32_float(dt.dtype(stmt.dtype)) and dt.is_f32_float(dt.dtype(after.dtype))
                and all(dt.is_f32_float(self._type(a)) for a in stmt.args)
                and self._name_counts[stmt.name] == 2)  # its definition and this one use

    def _fma(self, product, acc) -> None:
        a, c = (self._operand(name) for name in product.args)
        target = self._accumulator(acc)
        if target is None:
            return
        dst, base = target
        if ONE in (a, c):  # softmax's `one * beta`: exactly an add
            self.b.emit("add.rn.f32", dst, base, c if a == ONE else a)
        else:
            self.b.emit("fma.rn.f32", dst, a, c, base)

    # ---- launch geometry -------------------------------------------------------------------

    def visit_Tile(self, tile) -> None:
        """One thread per cell: decode the cell's axis coordinates from the global thread id."""
        if tile.aux_threads:
            raise CompileError("tiles with a warp-specialized aux band are not supported")
        extents = [axis.extent.as_static() for axis in tile.axes]
        cells = math.prod(extents)
        if self.kernel.block is not None:
            self.idx.assume("%tid.x", Fact(0, self.kernel.block - 1))
            self.idx.assume("%ntid.x", Fact.const(self.kernel.block))
            self.idx.assume("%ctaid.x", Fact(0, self.kernel.grid - 1))
        derive = self.idx.derive
        tid = derive("b32", "mov.u32", "%tid.x")
        gid = derive("b32", "mad.lo.s32", derive("b32", "mov.u32", "%ctaid.x"),
                     derive("b32", "mov.u32", "%ntid.x"), tid)
        self._tile_top = {id(stmt) for stmt in tile.body}
        self._tile_body = list(tile.body)
        self._tile_extents = {axis.name: extent for axis, extent in zip(tile.axes, extents)}
        raster, order, pad = self._placement(tile, extents, _raster_pair(tile, extents))
        self._spread = 1
        if raster is None and order is None and pad is None:
            self._spread = self._spread_lanes(tile, extents)
            if self._spread > 1:  # a row of one cell on that many lanes: the others store nothing
                pad = (0, [(0, self._spread, 0, 1)])
        parts = [None] if pad is None else [(pad[0], *part) for part in pad[1]]
        rows = 0
        if pad is not None:  # a row has lanes of its own, not all of them with a cell (lanes._placement)
            rows = cells // math.prod(extents[i] for i in padded_strides(extents, order, pad[0], 1)[1])
            cells = rows * sum(part[2] for part in parts)
        launched = self.kernel.launched_threads
        if launched is None or launched > cells:
            # The guard is not in the IR: the launch may carry more threads than cells.
            self.b.emit("bra", self._exit(), guard=derive("pred", "setp.ge.s32", gid, cells))
        self.idx.assume(gid, Fact(0, cells - 1))  # past the guard, or no thread beyond the cells

        def body(part, local: str | None = None) -> None:
            self._lane_group = self._tile_lane_groups(tile, extents, raster, order, part and (part[0], part[2], part[3]))
            self._has_cell = None
            with self.scopes.nested():
                coords = self._decode_cell(extents, gid, raster, order, part, rows, local)
                for axis, extent, coord in zip(tile.axes, extents, coords):
                    if coord.reg is not None and coord.const == 0:
                        self.idx.assume(coord.reg, Fact(0, extent - 1))
                    self.scopes.define(axis.name, coord)
                used = names_used(tile.body)
                if "lane" in used:
                    self.scopes.define("lane", Lin(derive("b32", "and.b32", tid, 31)))
                if "warp" in used:
                    self.scopes.define("warp", Lin(derive("b32", "shr.u32", tid, 5)))
                self._stmts(tile.body)

        if len(parts) == 1:
            body(parts[0])
            return
        # The body once for each part of a row: a thread runs the one its number falls in.
        # Where they can, the parts take turns through the launch, a few rows' first parts and
        # then the same rows' second parts, whole warps of each: a part with fewer lanes has
        # more work a lane, and all of one part in one block made that block the kernel's time
        # (v_a_32x64: 5.6 us with the 8-lane parts in a block of their own).
        turn = math.lcm(*(32 // math.gcd(32, part[2]) for part in parts))  # rows whose parts fill warps
        if options.on("mix") and rows % turn == 0:
            every = turn * sum(part[2] for part in parts)  # threads of one turn
            number = self.idx.reg(self._udiv(Lin(gid), every))
            place = self.idx.reg(self._urem(Lin(gid), every))
            before, first = self.b.mark(), 0
            for k, part in enumerate(parts):
                span = turn * part[2]
                local = self.idx.reg(self.idx.add(self.idx.mul(Lin(number), Lin(None, span)), Lin(place, -first)))
                self.idx.assume(local, Fact(0, rows * part[2] - 1))
                if k < len(parts) - 1:
                    (after,) = self.b.labels("cells")
                    self.b.emit("bra", after, guard=derive("pred", "setp.ge.s32", place, first + span))
                with self.scopes.nested(hoist=before):
                    body(part, local)
                if k < len(parts) - 1:
                    self.b.emit("bra", self._exit())
                    self.b.place(after)
                first += span
            return
        before = self.b.mark()
        for part in parts[:-1]:
            (after,) = self.b.labels("cells")
            self.b.emit("bra", after, guard=derive("pred", "setp.ge.s32", gid, part[1] + rows * part[2]))
            with self.scopes.nested(hoist=before):
                body(part)
            self.b.emit("bra", self._exit())
            self.b.place(after)
        with self.scopes.nested(hoist=before):
            body(parts[-1])

    def _decode_cell(self, extents: list[int], gid: str, raster: tuple[int, int, int] | None,
                     order=None, pad=None, rows: int = 0, local: str | None = None) -> list[Lin]:
        """Every axis coordinate of this thread's cell. The cells are numbered row-major (the
        last axis fastest, or `order`'s: lanes._placement), except for a rasterized (m, n)
        block pair (_raster_pair): there consecutive CTAs walk `raster_group` tiles of the
        grouped axis first, so they reuse operand slabs from L2."""
        idx = self.idx
        if pad is not None:
            # Rows with lanes of their own (lanes._placement): `rows` rows of `lanes` lanes from
            # thread `start` on, which hold `cells` cells of a row from cell `offset` on. The
            # lane within its row picks the cell, and the lanes past the last of them take
            # that cell's place without being it.
            count, start, lanes, offset, cells = pad
            strides, fast = padded_strides(extents, order, count, lanes)
            if local is None:  # else the thread's number among the lanes of this part (visit_Tile)
                local = idx.derive("b32", "sub.s32", gid, start)
                idx.assume(local, Fact(0, rows * lanes - 1))
            within = idx.derive("b32", "and.b32", local, lanes - 1)
            idx.assume(within, Fact(0, lanes - 1))
            self._within = within
            cell = within
            if cells < lanes:
                self._has_cell = idx.derive("pred", "setp.lt.s32", within, cells)
                cell = idx.derive("b32", "min.s32", within, cells - 1)
                idx.assume(cell, Fact(0, cells - 1))
            listed = list(order) if order is not None else list(range(len(extents)))
            first = {listed[0], *fast[:1]}  # the slowest axis of the rows, and of a row: no wrap
            padded = []
            for i, (stride, extent) in enumerate(zip(strides, extents)):
                coord = self._udiv(Lin(cell, offset) if i in fast else Lin(local), stride)
                padded.append(coord if i in first else self._urem(coord, extent))
            return padded
        strides = cell_strides(extents, order)
        slowest = order[0] if order is not None else 0
        coords: dict[int, Lin] = {}

        if raster is not None:
            grouped, other, group = raster
            lo, hi = sorted((grouped, other))
            span = group * extents[other]  # cells of one group of grouped-axis tiles
            sub = self._udiv(Lin(gid), strides[hi])
            if lo != 0:
                sub = self._urem(sub, extents[grouped] * extents[other])
            within = self._urem(sub, span)
            first = idx.mul(self._udiv(sub, span), Lin(None, group))
            if extents[grouped] % group == 0:
                size = Lin(None, group)
            else:  # the last group is ragged
                rest = idx.reg(idx.add(Lin(None, extents[grouped]), idx.neg(first)))
                size = Lin(idx.derive("b32", "min.s32", rest, group))
            coords[grouped] = idx.add(first, idx.arith("%", within, size))
            coords[other] = idx.arith("/", within, size)

        for i, (stride, extent) in enumerate(zip(strides, extents)):
            if i in coords:
                continue
            coord = self._udiv(Lin(gid), stride)
            coords[i] = coord if i == slowest else self._urem(coord, extent)  # gid < cells: no wrap
        return [coords[i] for i in range(len(extents))]

    def _udiv(self, v: Lin, k: int) -> Lin:
        """v / k for a non-negative v (its facts let IndexCompiler avoid a divide)."""
        return self.idx.arith("/", v, Lin(None, k))

    def _urem(self, v: Lin, k: int) -> Lin:
        return self.idx.arith("%", v, Lin(None, k))

    def _exit(self) -> str:
        if self.exit_label is None:
            (self.exit_label,) = self.b.labels("exit")
        return self.exit_label

    # ---- control flow ----------------------------------------------------------------------

    def visit_StridedLoop(self, loop) -> None:
        if loop.end is not None:
            end = self.idx.value(loop.end)
        else:
            end = Lin(None, loop.axis.extent.as_static())
        start, step = self.idx.value(loop.start), self.idx.value(loop.step)
        run = self._deal(loop, self._tile_body)
        chains: dict[str, list[str]] = {}
        if run > 1:  # a trip takes `run` neighbours, from run * start on (loops._deal)
            self._dealt[id(loop.body)] = run
            start, step = self.idx.mul(start, Lin(None, run)), Lin(None, step.const * run)
            if options.on("chains"):
                # Each neighbour folds into a partial of its own: `run` short chains of folds
                # where there was one long one, joined after the loop.
                for acc in (s for s in loop.body if isinstance(s, Accum)):
                    d = dt.dtype(acc.dtype)
                    chains[acc.name] = [self.b.reg(d.reg) for _ in range(run - 1)]
                    for reg in chains[acc.name]:
                        dt.move(self.b, reg, dt.immediate(acc.op.identity, d), d)
                self._chains[id(loop.body)] = chains
        self._loop(loop.axis.name, start, end, step, loop.body, loop.seed, loop.unroll)
        for acc in (s for s in loop.body if isinstance(s, Accum) and s.name in chains):
            d = dt.dtype(acc.dtype)
            parts = [self.scopes.lookup(acc.name)] + chains[acc.name]
            while len(parts) > 1:  # pairwise
                for a, b in zip(parts[::2], parts[1::2]):
                    dt.emit(self.b, acc.op.name, a, [a, b], d)
                parts = parts[::2]

    def visit_Loop(self, loop) -> None:
        if self._share_loop(loop):  # its repeated work is shared across lanes (lanes.py)
            return
        if self._spread > 1 and id(loop) in self._tile_top:
            # The cell's lanes take the trips in turn, lane p the trips p, p + lanes, ...: side by
            # side, they read neighbours. Then they add up (loops._spread_lanes).
            self._loop(loop.axis.name, Lin(self._within), Lin(None, loop.axis.extent.as_static()),
                       Lin(None, self._spread), loop.body, loop.seed, loop.unroll)
            self.b.comment(f"{loop.axis.name}: the sums of the cell's {self._spread} lanes added up")
            sums = [s.name for s in loop.body if isinstance(s, Accum)]
            for reg in dict.fromkeys(self.scopes.lookup(name) for name in sums):
                total, distance = reg, self._spread // 2
                while distance:
                    other, both = self._shuffle(total, distance, "0xffffffff", dt.F32), self.b.reg("f32")
                    self.b.emit("add.f32", both, total, other)
                    total, distance = both, distance // 2
                self.b.emit("mov.f32", reg, total)
            return
        self._loop(loop.axis.name, ZERO, Lin(None, loop.axis.extent.as_static()), Lin(None, 1),
                   loop.body, loop.seed, loop.unroll)

    def visit_Cond(self, cond) -> None:
        p = self.idx.pred(cond.cond)
        if isinstance(p, bool):
            with self.scopes.nested():
                self._stmts(cond.body if p else cond.else_body)
            return
        before = self.b.mark()  # index arithmetic of either branch can be computed up here
        else_label, end_label = self.b.labels("else", "endif")
        self.b.emit("bra", else_label if cond.else_body else end_label, guard="!" + p)
        with self.scopes.nested(hoist=before):
            self._stmts(cond.body)
        if cond.else_body:
            self.b.emit("bra", end_label)
            self.b.place(else_label)
            with self.scopes.nested(hoist=before):
                self._stmts(cond.else_body)
        self.b.place(end_label)

    # ---- scalar compute --------------------------------------------------------------------

    def visit_Let(self, let) -> None:
        d = dt.dtype(let.dtype) if let.dtype is not None else None
        if d is not None and not d.is_int and isinstance(let.value, Literal):
            self._types[let.name] = d
            self.scopes.define(let.name, dt.immediate(float(let.value.value), d))
        else:  # an integer: an index value, which data arithmetic reads as i32
            self.scopes.define(let.name, self.idx.value(let.value))

    def visit_Init(self, init) -> None:
        d = dt.dtype(init.dtype)
        self._types[init.name] = d
        dt.move(self.b, self._register(init.name, d), dt.immediate(float(init.identity), d), d)

    def visit_Assign(self, assign) -> None:
        """name = op(args) in the statement's dtype, each argument converted to it first (a
        comparison compares in the type its arguments meet in). A bool lives in an f32 register
        as 1.0 / 0.0, the representation the comparison and logic ops produce and `where` tests."""
        d = dt.dtype(assign.dtype)
        if assign.dtype is None and self._type(assign.name).reg != "f32":
            d = self._type(assign.name)  # an untyped update (a combine step) keeps the name's dtype
        op = assign.op.name
        self._types[assign.name] = d
        if op in dt.COMPARISONS:
            meet = dt.common([self._type(a) for a in assign.args])
            args = [self._value(a, meet) for a in assign.args]
            dt.compare(self.b, op, self._register(assign.name, d), *args, meet)
        elif op == "where" and d.reg != "f32":
            cond, a, c = assign.args
            dt.select(self.b, self._register(assign.name, d), self._value(cond, dt.BOOL),
                      self._value(a, d), self._value(c, d), d)
        else:
            want = [dt.BOOL] + [d] * (len(assign.args) - 1) if op == "where" else [d] * len(assign.args)
            args = [self._value(a, w) for a, w in zip(assign.args, want)]
            self._set(assign.name, d, lambda dst: dt.emit(self.b, op, dst, args, d))

    def _set(self, name: str, d: dt.DType, emit) -> None:
        """name = what emit(register) computes, rounded to d when d is a 16-bit float."""
        if not d.is_half:
            emit(self._register(name, d))
            return
        raw = self.b.reg("f32")
        emit(raw)
        value = dt.round_to(self.b, raw, d)
        if self.scopes.find(name) is None:
            self.scopes.define(name, value)
        else:
            self.b.emit("mov.f32", self._register(name, d), value)

    def visit_Select(self, select) -> None:
        """name = the value of the first branch whose predicate holds; the last branch is the
        default. A predicate the facts settle drops out, so a known choice costs nothing."""
        d = dt.common([self._type(b.value) for b in select.branches])
        self._types[select.name] = d
        kind = "b" + str(d.bits) if d.is_int else ("f64" if d.reg == "f64" else "f32")
        choice = self._value(select.branches[-1].value, d)
        for branch in reversed(select.branches[:-1]):
            holds = self.idx.pred(branch.select)
            if holds is True:
                choice = self._value(branch.value, d)
            elif holds is not False:
                reg = self.b.reg(d.reg)
                self.b.emit(f"selp.{kind}", reg, self._value(branch.value, d), choice, holds)
                choice = reg
        if self.scopes.find(select.name) is None:
            self.scopes.define(select.name, choice)
        else:
            dt.move(self.b, self._register(select.name, d), choice, d)

    def _guarded_selects(self, stmts: list) -> dict[int, list | None]:
        """The Selects of `stmts` whose every candidate is loaded for it alone, each with its
        loads (and each such load with None): _select_load reads the chosen element only.

        The IR loads all candidates and selects after, and a candidate that is not chosen may
        lie outside its buffer: `roll(x, 7)` reads x[i - 7] and x[i + n - 7], one of them out
        of range for every i. Emmy's CUDA reads both. Choosing the index first reads only what
        is used, with one load. Not inside a loop that lanes share: its loads are planned as
        they stand (lanes.py)."""
        if not options.on("guard") or self.lane_need:
            return {}
        found: dict[int, list | None] = {}
        loads: dict[str, tuple[int, Load]] = {}
        for at, stmt in enumerate(stmts):
            if isinstance(stmt, Load) and len(stmt.names) == 1:
                loads[stmt.names[0]] = (at, stmt)
            elif isinstance(stmt, Select) and len(stmt.branches) > 1:
                picked = [loads.get(branch.value) for branch in stmt.branches]
                names = {branch.value for branch in stmt.branches}
                if None in picked or len(names) != len(picked):
                    continue
                ours = [load for _, load in picked]
                buffer = ours[0].input
                if (any(load.input != buffer for load in ours) or not self._readonly(buffer)
                        or buffer in self.kernel.constants or not self._read_only_by(names, stmt)):
                    continue
                index = set().union(*(names_used(load.index) for load in ours))
                if any(index & defines(between) for between in stmts[min(at for at, _ in picked):at]):
                    continue  # an index would be read after it changed
                found[id(stmt)] = ours
                found.update((id(load), None) for load in ours)
        return found

    def _read_only_by(self, names: set[str], select) -> bool:
        """No statement of the kernel but `select`, and the loads that define them, mentions
        any of `names`."""
        for stmt in statements(self.kernel.body):
            if stmt is select or (isinstance(stmt, Load) and set(stmt.names) <= names):
                continue
            if hasattr(stmt, "body"):  # its own bounds and condition; its statements come next
                parts = [getattr(stmt, field, None) for field in ("cond", "start", "step", "end")]
                used = set().union(*(names_used(part) for part in parts if part is not None))
            else:
                used = names_used(stmt) | {leaf for node in walk(stmt) for leaf in string_leaves(node)}
            if used & names:
                return False
        return True

    def _select_load(self, select, loads: list) -> None:
        """name = buffer[the index of the first branch whose predicate holds], for a Select among
        `loads` of one buffer (_guarded_selects)."""
        buffer = loads[0].input
        d = self._buffer_dtype(buffer)
        self._types[select.name] = d
        choice = self._flat(buffer, loads[-1].index)
        for branch, load in zip(reversed(select.branches[:-1]), reversed(loads[:-1])):
            holds = self.idx.pred(branch.select)
            flat = self._flat(buffer, load.index)
            if holds is True:
                choice = flat
            elif holds is not False:
                reg = self.b.reg("b32")
                self.b.emit("selp.b32", reg, self.idx.operand(flat), self.idx.operand(choice), holds)
                a, b = self.idx.fact(flat), self.idx.fact(choice)
                if None not in (a.lo, a.hi, b.lo, b.hi):
                    self.idx.assume(reg, Fact(min(a.lo, b.lo), max(a.hi, b.hi)))
                choice = Lin(reg)
        space, addr = self._address(buffer, choice)
        (value,) = self._load(f"ld.{space}.nc.{d.mem}", addr, 1, d)
        if self.scopes.find(select.name) is None:
            self.scopes.define(select.name, value)
        else:
            dt.move(self.b, self._register(select.name, d), value, d)

    def visit_Accum(self, acc) -> None:
        """acc = op(base, value), where base defaults to the accumulator itself; in the
        accumulator's dtype, as C converts `acc += x` (a 16-bit one rounds each fold)."""
        d = dt.dtype(acc.dtype)
        value = self._value(acc.value, d)
        target = self._accumulator(acc)
        if target is None:
            return
        dst, base = target
        held = self._type(acc.name)
        # An accumulator held in another dtype (an f64 max that an f32 statement merges) folds
        # in the statement's dtype, and the result goes back converted.
        if register_class(dst) != d.reg:
            if register_class(dst) != held.reg:
                raise CompileError(f"accumulator {acc.name!r} is held in an unknown dtype")
            if not acc.base:
                base = dt.convert(self.b, base, held, d)
            raw = self.b.reg(d.reg)
            dt.emit(self.b, acc.op.name, raw, [base, value], d)
            if d.is_half:
                raw = dt.round_to(self.b, raw, d)
            dt.move(self.b, dst, dt.convert(self.b, raw, d, held), held)
            return
        if not d.is_half:
            dt.emit(self.b, acc.op.name, dst, [base, value], d)
            return
        raw = self.b.reg("f32")
        dt.emit(self.b, acc.op.name, raw, [base, value], d)
        self.b.emit("mov.f32", dst, dt.round_to(self.b, raw, d))

    def _accumulator(self, acc) -> tuple[str, str] | None:
        """(the register acc's new value goes to, the base it folds into), or None for a copy
        merged into an accumulator the trip has already updated: then acc's name now stands
        for that one's new value. An accumulator copies follow takes a fresh register, since
        they read its old value until their own update (_copy moves the new one back)."""
        same = self._copies.get(acc.name)
        if same is not None:
            self.scopes.define(acc.name, self._operand(same))
            return None
        dst = self.scopes.find(acc.name)
        if dst is None:
            raise CompileError(f"accumulator {acc.name!r} is folded before it is seeded")
        d = dt.dtype(acc.dtype)
        base = self._value(acc.base, d) if acc.base else dst
        if acc.name in self._followed:  # a fresh register of the accumulator's own class
            dst = self.b.reg(register_class(dst) or d.reg)
            self.scopes.define(acc.name, dst)
        return dst, base

    def visit_Load(self, load) -> None:
        d = self._buffer_dtype(load.input)
        for name in load.names:
            self._types[name] = d
        value = self.kernel.constants.get(load.input)
        if value is not None:  # a constant of the graph: an immediate, like a Let
            for name in load.names:
                bound = self.scopes.find(name)
                if isinstance(bound, str) and is_register(bound):  # a name written in place
                    dt.move(self.b, bound, dt.immediate(value, d), d)
                else:
                    self.scopes.define(name, dt.immediate(value, d))
            return
        if self._prefetched is not None and all(self.scopes.find(n) is None for n in load.names):
            hit = self._prefetched.get((id(load), tuple(self._trips)))
            if hit is not None:  # loaded by the trip before
                for name, reg in zip(load.names, hit[0]):
                    self.scopes.define(name, reg)
                return
        flat = self._flat(load.input, load.index)
        # Inputs are never written by the kernel: read them through the non-coherent cache and
        # reuse a value already loaded from the same address.
        readonly = load.input not in self.shared and not self.kernel.buffers[load.input].is_output
        pos = 0
        for width in dt.vector_widths(len(load.names), d):
            names = load.names[pos:pos + width]
            space, addr = self._address(load.input, Lin(flat.reg, flat.const + pos))
            opcode = f"ld.{space}{'.nc' if readonly else ''}{dt.vec_suffix(width)}.{d.mem}"
            if readonly and all(self.scopes.find(n) is None for n in names):
                regs = self.scopes.memo((opcode, addr), lambda: self._load(opcode, addr, width, d))
                for name, reg in zip(names, regs):
                    self.scopes.define(name, reg)
            elif d == dt.F32:
                self.b.emit(opcode, vector([self._register(n) for n in names]), addr)
            else:
                for name, reg in zip(names, self._load(opcode, addr, width, d)):
                    dt.move(self.b, self._register(name, d), reg, d)
            pos += width

    def _load(self, opcode: str, addr: str, width: int, d: dt.DType = dt.F32) -> list[str]:
        regs = [self.b.reg(d.mem_reg) for _ in range(width)]
        self.b.emit(opcode, vector(regs), addr)
        return dt.from_memory(self.b, regs, d, integer=self._in_loop)

    def visit_Write(self, write) -> None:
        """buf[i] = (v0, v1, ...) as vector stores, or one red.add per value when atomic; each
        value converted to the buffer's dtype."""
        if str(write.swizzle) != "NONE":
            raise CompileError(f"swizzled writes ({write.swizzle}) are not supported")
        d = self._buffer_dtype(write.output)
        values = [dt.to_memory(self.b, self._value(name, dt.store_type(d)), d) for name in write.values]
        flat = self._flat(write.output, write.index)
        widths = [1] * len(values) if write.atomic else dt.vector_widths(len(values), d)
        pos = 0
        for width in widths:
            space, addr = self._address(write.output, Lin(flat.reg, flat.const + pos))
            # A lane without a cell of its own (padded rows, _decode_cell) stores nothing.
            if write.atomic:
                self.b.emit(f"red.{space}.{dt.atomic_add(d)}", addr, values[pos], guard=self._has_cell)
            else:
                self.b.emit(f"st.{space}{dt.vec_suffix(width)}.{d.mem}", addr, vector(values[pos:pos + width]),
                            guard=self._has_cell)
            pos += width

    # ---- shared memory, barriers, cross-thread combines ------------------------------------

    def visit_Smem(self, smem) -> None:
        pass  # laid out up front by _plan_shared

    def visit_CpAsyncCopy(self, copy) -> None:
        """One asynchronous global -> shared copy of 4, 8 or 16 bytes (16: .cg, bypassing L1),
        to the swizzled place of its first element when the array is swizzled (tensorcore.py)."""
        if str(copy.swizzle) != "NONE" and self.shared[copy.smem].dtype.nbytes != 2:
            raise CompileError(f"swizzled cp.async ({copy.swizzle}) into a non-16-bit array")
        if copy.nbytes not in (4, 8, 16):
            raise CompileError(f"cp.async of {copy.nbytes} bytes")
        flat = self._flat(copy.smem, copy.smem_index)
        if copy.lane_index is not None:  # smem_index is a stripe base; add the lane's (row, col)
            row, col = (self.idx.value(e) for e in copy.lane_index)
            cols = Lin(None, self.shared[copy.smem].extents[-1])
            flat = self.idx.add(flat, self.idx.add(self.idx.mul(row, cols), col))
        _, dst = self._address(copy.smem, self._swizzle(flat, copy.swizzle))
        _, src = self._address(copy.src, self._flat(copy.src, copy.src_index))
        self.b.emit(f"cp.async.{'cg' if copy.nbytes == 16 else 'ca'}.shared.global", dst, src, copy.nbytes)

    def visit_CpAsyncCommit(self, _) -> None:
        self.b.emit("cp.async.commit_group")

    def visit_CpAsyncWait(self, wait) -> None:
        self.b.emit("cp.async.wait_group", wait.group)

    def visit_Sync(self, sync) -> None:
        if sync.warp:
            self.b.emit("bar.warp.sync", "0xffffffff")
        else:
            self._barrier(sync.barrier_id, sync.count)

    def _barrier(self, barrier_id: int, count: int | None) -> None:
        if count is None:
            self.b.emit("bar.sync", barrier_id)
        else:
            self.b.emit("bar.sync", barrier_id, count)

    def visit_WarpShuffle(self, ws) -> None:
        """XOR butterfly: at distance length/2, ..., 2, 1 every lane fetches its partner's
        states (named state_b) and folds them into its own with the combine program."""
        mask = self.b.reg("b32")
        self.b.emit("activemask.b32", mask)
        distance = ws.length // 2
        while distance >= 1:
            self.b.comment(f"butterfly distance {distance}")
            with self.scopes.nested():
                for state, partner in zip(ws.state, ws.state_b):
                    d = self._type(state)
                    self._types[partner] = d
                    self.scopes.define(partner, self._shuffle(self._in_register(state, d), distance, mask, d))
                self._stmts(ws.combine_states, annotate=False)
            distance //= 2

    def _shuffle(self, value: str, distance: int, mask: str, d: dt.DType) -> str:
        """`value` of the lane `distance` away (xor): one shfl for a 32-bit register, one per
        half for a 64-bit one (f64, i64)."""
        if d.reg in ("f32", "b32"):
            out = self.b.reg(d.reg)
            self.b.emit("shfl.sync.bfly.b32", out, value, distance, "0x1f", mask)
            return out
        halves = [self.b.reg("b32") for _ in range(4)]
        self.b.emit("mov.b64", "{" + f"{halves[0]}, {halves[1]}" + "}", value)
        for got, half in zip(halves[2:], halves[:2]):
            self.b.emit("shfl.sync.bfly.b32", got, half, distance, "0x1f", mask)
        out = self.b.reg(d.reg)
        self.b.emit("mov.b64", out, "{" + f"{halves[2]}, {halves[3]}" + "}")
        return out

    def visit_TreeHalve(self, tree) -> None:
        """Fold `length` partials kept in shared memory (one per warp): at stride s = length/2,
        ..., 1 entry i < s combines entry i + s into itself; then every thread reads entry 0."""
        if tree.inner is not None:
            raise CompileError("TreeHalve with an inner tree is not supported")
        tid = self.scopes.lookup(tree.tid_var)
        arrays = [self.shared[buf] for buf in tree.bufs]
        if self._tree_in_registers(tree):
            # Every thread reads all the partials and folds them itself, pairing them as the
            # tree does: the same result on every thread, with no store and no barrier.
            self.b.comment(f"the tree's {tree.length} partials folded in registers, in its order")
            types = [self._type(state) for state in tree.state]
            held = [[self._from_shared(array, Lin(None, i), 0, d) for i in range(tree.length)]
                    for array, d in zip(arrays, types)]
            stride = tree.length // 2
            while stride >= 1:
                for i in range(stride):
                    with self.scopes.nested():
                        for values, state, partner, d in zip(held, tree.state, tree.state_b, types):
                            self._types[partner] = d
                            self.scopes.define(state, values[i])
                            self.scopes.define(partner, values[i + stride])
                        self._stmts(tree.combine_states, annotate=False)
                        for values, state, d in zip(held, tree.state, types):
                            values[i] = self._in_register(state, d)
                stride //= 2
            for values, state, d in zip(held, tree.state, types):
                dt.move(self.b, self._register(state, d), values[0], d)
            return
        stride = tree.length // 2
        while stride >= 1:
            self.b.comment(f"tree stride {stride}")
            active = self.idx.compare("lt", tid, Lin(None, stride))
            before = self.b.mark()
            (skip,) = self.b.labels("tree_skip")
            self.b.emit("bra", skip, guard="!" + active)
            with self.scopes.nested(hoist=before):
                for array, state, partner in zip(arrays, tree.state, tree.state_b):
                    d = self._type(state)
                    self._types[partner] = d
                    self.scopes.define(state, self._from_shared(array, tid, 0, d))
                    self.scopes.define(partner, self._from_shared(array, tid, stride, d))
                self._stmts(tree.combine_states, annotate=False)
                for array, state in zip(arrays, tree.state):
                    a = array.dtype
                    value = dt.to_memory(self.b, self._in_register(state, dt.store_type(a)), a)
                    self.b.emit(f"st.shared.{a.mem}", self.idx.shared_address(array.symbol, tid, a.nbytes), value)
            self.b.place(skip)
            self._barrier(tree.barrier_id, tree.barrier_count)
            stride //= 2
        for array, state in zip(arrays, tree.state):
            d = self._type(state)
            if array.dtype == d and d.mem_reg == d.reg:  # straight into the state's register
                self.b.emit(f"ld.shared.{d.mem}", self._register(state, d), address(array.symbol))
            else:
                dt.move(self.b, self._register(state, d), self._from_shared(array, Lin(None, 0), 0, d), d)

    def _tree_in_registers(self, tree) -> bool:
        """Whether a TreeHalve's partials are folded by every thread in registers, not in
        shared memory level by level with a barrier after each: when it is one of the Tile's
        own statements (it runs once), has few partials, and nothing after it reads what it
        would have left in its arrays. The partials pair up as in the tree, so the result has
        the same bits. Few: every thread now reads them all, where in the tree most threads
        skipped; with 3 states of 16 partials each that was 6% slower than the tree, with up
        to 3 of 4 it was faster or the same on all 116 kernels that have one."""
        if not options.on("tree") or id(tree) not in self._tile_top \
                or tree.length > 4 or tree.length * len(tree.state) > _TREE_IN_REGISTERS:
            return False
        after = self._tile_body[next(k for k, s in enumerate(self._tile_body) if s is tree) + 1:]
        return not any(leaf in tree.bufs for stmt in after for node in walk(stmt) for leaf in string_leaves(node))

    def _from_shared(self, array, index: Lin, offset: int, d: dt.DType) -> str:
        """Entry index + offset of a shared array, as dtype d."""
        a = array.dtype
        addr = self.idx.shared_address(array.symbol, Lin(index.reg, index.const + offset), a.nbytes)
        (value,) = self._load(f"ld.shared.{a.mem}", addr, 1, a)
        return dt.convert(self.b, value, a, d)

    # ---- names and memory ------------------------------------------------------------------

    def _operand(self, name: str) -> str:
        value = self.scopes.lookup(name)
        if isinstance(value, Lin):
            raise CompileError(f"integer {name!r} used as an f32 value")
        return value

    def _type(self, name: str) -> dt.DType:
        """The dtype of a value name; an index (a Lin) reads as i32."""
        if name in self._types:
            return self._types[name]
        return dt.I32 if isinstance(self.scopes.find(name), Lin) else dt.F32

    def _value(self, name: str, want: dt.DType) -> str:
        """The value of `name` as dtype `want`, converted if it has another."""
        value = self.scopes.lookup(name)
        if isinstance(value, Lin):
            return dt.convert(self.b, self.idx.operand(value), dt.I32, want)
        return dt.convert(self.b, value, self._type(name), want)

    def _register(self, name: str, d: dt.DType = dt.F32) -> str:
        """The f32 register `name` is written to. Assigning a name that already exists (an
        accumulator, a reduction state) updates it in place, as in C; a new name gets a fresh
        register in the current scope."""
        value = self.scopes.find(name)
        if value is None:
            return self._define_new(name, d)
        if not (isinstance(value, str) and is_register(value)):
            raise CompileError(f"cannot assign to {name!r}")
        if register_class(value) != d.reg:
            raise CompileError(f"{name!r} holds a {self._type(name).name} value; writing it as {d.name} is not supported")
        return value

    def _define_new(self, name: str, d: dt.DType = dt.F32) -> str:
        """A fresh register for `name`, shadowing any outer definition until the scope ends."""
        reg = self.b.reg(d.reg)
        self.scopes.define(name, reg)
        return reg

    def _in_register(self, name: str, d: dt.DType = dt.F32) -> str:
        operand = self._value(name, d)
        if is_register(operand):
            return operand
        reg = self.b.reg(d.reg)
        dt.move(self.b, reg, operand, d)
        return reg

    def _flat(self, buffer: str, index) -> Lin:
        if buffer in self.shared:
            shape = self.shared[buffer].extents
        elif buffer in self.kernel.buffers:
            shape = self.kernel.buffers[buffer].shape
        else:
            raise CompileError(f"unknown buffer {buffer!r}")
        return self.idx.flat(tuple(index), shape)

    def _address(self, buffer: str, flat: Lin) -> tuple[str, str]:
        """(state space, memory operand) of element `flat` of a buffer or shared array."""
        if buffer in self.shared:
            array = self.shared[buffer]
            esize = array.dtype.nbytes
            in_pool = Lin(flat.reg, flat.const + array.offset // esize)
            return "shared", self.idx.shared_address(array.symbol, in_pool, esize)
        if buffer not in self.globals:
            raise CompileError(f"buffer {buffer!r} is not a kernel parameter")
        return "global", self.idx.global_address(self.globals[buffer], flat, self._buffer_dtype(buffer).nbytes)

    def _buffer_dtype(self, buffer: str) -> dt.DType:
        if buffer in self.shared:
            return self.shared[buffer].dtype
        return dt.dtype(self.kernel.buffers[buffer].dtype)


# ---- helpers ---------------------------------------------------------------------------------

def _param_symbol(name: str) -> str:
    return f"param_{name}"


def _raster_pair(tile, extents: list[int]) -> tuple[int, int, int] | None:
    """(grouped axis, other axis, group size) when the tile rasterizes its CTA order. That needs
    a group of at least 2 and the (m, n) block axes adjacent, m first."""
    if not (tile.raster_group and tile.raster_axes):
        return None
    names = [axis.name for axis in tile.axes]
    m_axis, n_axis = tile.raster_axes
    if m_axis not in names or n_axis not in names:
        return None
    m, n = names.index(m_axis), names.index(n_axis)
    if n != m + 1:
        return None
    grouped, other = (m, n) if tile.raster_orient == "m" else (n, m)
    group = min(tile.raster_group, extents[grouped])
    if extents[grouped] <= 1 or group <= 1:
        return None
    return grouped, other, group

