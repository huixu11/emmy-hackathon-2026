"""Work that the lanes of a warp repeat, done once and shared.

Emmy gives a thread a few output columns of a few query rows. The threads that hold the same
rows are neighbours, 16 or 32 lanes of one warp, and under `for key` each of them computes
those rows' scores: the same dot products, lane after lane, a warp's worth of arithmetic for one
lane's worth of results.

    for key:                                    in blocks of G keys:
        s = q[row] . k[key]      (every lane)       lane r: s = q[row] . k[key0 + r]; store s
        softmax update with s                       for each key of the block:
        out[col] += w * v[key, col]                     s = lane (key - key0)'s; the same update

A loop's body splits into a *shared* part, whose values are the same on all G lanes of an
aligned group and depend on nothing the loop carries from trip to trip, and the rest. In a
block of G trips each lane computes the shared part of one trip, and stores what the rest reads
of it in a slot of its own in shared memory. After a warp barrier every lane runs the rest of
each trip in turn, reading that trip's values from the slot of the lane that computed them.
Every value is computed by the same instructions as before and folded in the same order, so
the results are the same bit for bit; a lane just computes a sixteenth of the dot products.

Which values the lanes of a group agree on comes from the Tile: lane l holds cell
`ctaid * block + l`, and an axis whose stride is a multiple of G has one coordinate throughout
each aligned group of G lanes (`lane_groups`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from emmy.compiler.ir.stmt.blocks import Cond, Loop, StridedLoop
from emmy.compiler.ir.stmt.leaves import Accum, Assign, Init, Let, Load, Select, Write

from . import dtypes as dt
from . import options
from .facts import Fact
from .index import Lin
from .irtree import defines, names_used, reads, statements, straight_line, string_leaves, walk
from .ptx import vector

_MIN_LANES = 4          # a group smaller than this is not worth a store, a barrier and a load
_MIN_SHARED_WORK = 16   # nor is a shared part of fewer statements a trip, inner loops unrolled
_SLOT = 16              # f32 values in a lane's slot: the most it may pass on per trip
_MAX_BYTES = 48 * 1024  # of static shared memory, all a block may declare
_LANES = "__lanes"      # the name, among the shared arrays, of the slots


def lane_groups(body, axis_groups: dict[str, int], readonly) -> dict[str, int]:
    """name -> the size of the aligned groups of lanes that all hold one value of it (32: the
    whole warp), for every name the Tile body defines. `axis_groups` gives it for the Tile's
    axes; `readonly(buffer)` says whether a buffer is an input the kernel never writes. A name
    this does not follow is left out: it may differ from lane to lane."""
    groups = dict(axis_groups)
    groups["warp"] = 32

    def of(names, inside: int) -> int:
        return min([groups.get(n, 1) for n in names] + [inside])

    def walk(stmts, inside: int) -> None:
        for stmt in stmts:
            if isinstance(stmt, Assign):
                groups[stmt.name] = of(stmt.args, inside)
            elif isinstance(stmt, Let):
                groups[stmt.name] = of(names_used(stmt.value), inside)
            elif isinstance(stmt, Init):
                groups[stmt.name] = inside
            elif isinstance(stmt, Load):
                g = of(names_used(stmt.index), inside) if readonly(stmt.input) else 1
                for name in stmt.names:
                    groups[name] = g
            elif isinstance(stmt, Select):
                groups[stmt.name] = of(names_used(stmt) | {b.value for b in stmt.branches}, inside)
            elif isinstance(stmt, Accum):
                used = [stmt.value] + ([stmt.base] if stmt.base else [])
                groups[stmt.name] = min(of(used, inside), groups.get(stmt.name, 32))
            elif isinstance(stmt, Loop):
                groups[stmt.axis.name] = inside
                walk(stmt.body, inside)
            elif isinstance(stmt, StridedLoop):
                bounds = names_used(stmt.start) | names_used(stmt.step) | (names_used(stmt.end) if stmt.end is not None else set())
                groups[stmt.axis.name] = of(bounds, inside)
                walk(stmt.body, groups[stmt.axis.name])
            elif isinstance(stmt, Cond):
                below = of(names_used(stmt.cond), inside)
                walk(stmt.body, below)
                walk(stmt.else_body or (), below)
            else:  # a statement across threads, a store: what it defines or changes is unknown
                for name in defines(stmt) | {leaf for leaf in _strings(stmt) if leaf in groups and leaf not in axis_groups}:
                    groups[name] = 1

    for _ in range(4):  # a value carried around a loop settles in a pass or two
        before = dict(groups)
        walk(body, 32)
        if groups == before:
            break
    return groups


def _strings(stmt) -> set[str]:
    """Every string a statement holds: the names it mentions, among others."""
    return {leaf for node in walk(stmt) for leaf in string_leaves(node)}


@dataclass
class Plan:
    lanes: int          # G: the lanes of a group, and the trips of a block
    shared: list        # the statements each lane runs for one trip of the block
    rest: list          # the statements every lane runs for every trip
    slots: list[list[str]]   # the names the rest reads from each slot of a lane's values
    trips: int


class Lanes:
    """Lane sharing: methods of KernelLowering."""

    def _lane_axis_groups(self, tile, extents: list[int], rasterized: set[int]) -> dict[str, int]:
        """For each Tile axis, the aligned lane group that holds one coordinate of it. A
        rasterized pair of axes is decoded together from the cell id over the later axis's
        stride (_decode_cell), so both are alike wherever that quotient is."""
        block = self.kernel.block
        if block is None or self.kernel.launched_threads is None:
            return {}
        strides = [math.prod(extents[i + 1:]) for i in range(len(extents))]
        groups = {}
        for i, axis in enumerate(tile.axes):
            stride = strides[max(rasterized)] if i in rasterized else strides[i]
            # An axis of one cell is 0 on every lane.
            groups[axis.name] = 32 if extents[i] == 1 else math.gcd(stride & -stride, block & -block, 32)
        return groups

    def _tile_lane_groups(self, tile, extents: list[int], raster) -> dict[str, int]:
        return lane_groups(tile.body, self._lane_axis_groups(tile, extents, set(raster[:2]) if raster else set()),
                           self._readonly)

    def _readonly(self, buffer: str) -> bool:
        """An input the kernel never writes."""
        return buffer not in self.shared and buffer in self.kernel.buffers and not self.kernel.buffers[buffer].is_output

    def _row_major_shares(self, tile, extents: list[int]) -> bool:
        """Whether numbering a rasterized Tile's cells row by row gives the lanes work to share
        that they do not have as it is. The cells must not meet: only plain statements, and no
        thread's own lane or warp number."""
        if not options.on("share") or not options.on("place") or set(self.shared) - {_LANES}:
            return False
        plain = (Assign, Accum, Let, Init, Select, Load, Write, Loop, StridedLoop, Cond)
        if any(not isinstance(stmt, plain) for stmt in statements(tile.body)) or {"lane", "warp"} & names_used(tile.body):
            return False
        rows = self._tile_lane_groups(tile, extents, None)

        def groups_of(groups: dict[str, int]) -> list[int]:
            found = []
            for top in tile.body:
                if not isinstance(top, Loop):
                    continue
                for inner in top.body:
                    needs = reads(inner) if isinstance(inner, Loop) and inner.seed else None
                    if needs is not None:
                        found.append(min([groups.get(n, 1) for n in needs - {top.axis.name}] + [32]))
            return found
        now, then = groups_of(self._lane_group), groups_of(rows)
        return bool(then) and min(then) >= _MIN_LANES and (not now or min(now) < min(then))

    def _share_plan(self, loop) -> Plan | None:
        """How to share `loop`'s repeated work across lanes, or None when there is none to share
        (or the loop is not one this handles)."""
        if not options.on("share") or id(loop) not in self._tile_top or set(self.shared) - {_LANES}:
            return None
        body, var = list(loop.body), loop.axis.name
        trips = loop.axis.extent.as_static()
        groups = self._lane_group
        carried = {s.name for s in straight_line(body) if isinstance(s, Accum)}
        carried |= {name for stmt in body for name in defines(stmt) if self.scopes.find(name) is not None}

        readonly = self._readonly

        def pure(stmt) -> bool:
            for inner in statements((stmt,)):
                if isinstance(inner, Load):
                    if not readonly(inner.input):
                        return False
                elif isinstance(inner, Accum):
                    if inner.op.identity is None or inner.name in carried:
                        return False
                elif isinstance(inner, Loop):
                    if not inner.seed:
                        return False
                elif not isinstance(inner, (Assign, Let, Select)):
                    return False
            return True

        # A statement can be shared when it is pure, reads nothing the loop carries or the
        # rest defines, and all it reads from outside is alike on a group of lanes.
        local: dict[str, int] = {}      # name defined by a shareable statement -> its lane group
        shareable: dict[int, int] = {}  # statement -> its lane group
        for stmt in body:
            needs = reads(stmt)
            if needs is None or not pure(stmt) or isinstance(stmt, Accum):
                continue
            g = 32
            for name in needs - {var}:
                if name in local:
                    g = min(g, local[name])
                elif name in carried or self.scopes.find(name) is None:
                    g = 0  # the loop's own state, or a value of the rest
                else:
                    g = min(g, groups.get(name, 1))
            if g >= _MIN_LANES:
                shareable[id(stmt)] = g
                for name in defines(stmt):
                    local[name] = g
        anchors = [s for s in body if id(s) in shareable and isinstance(s, Loop)]
        if not anchors:
            return None
        lanes = min(shareable[id(s)] for s in anchors)
        # The shared part: the loops, what follows from them, and what they need.
        chosen: set[int] = {id(s) for s in anchors}
        derived = {name for s in anchors for name in defines(s)}
        for stmt in body:
            if id(stmt) in shareable and shareable[id(stmt)] >= lanes and reads(stmt) & derived:
                chosen.add(id(stmt))
                derived |= defines(stmt)
        needed = set().union(*[reads(s) for s in body if id(s) in chosen])
        feeds: set[int] = set()
        for stmt in reversed(body):
            if id(stmt) in shareable and id(stmt) not in chosen and defines(stmt) & needed:
                if shareable[id(stmt)] < lanes:
                    return None
                feeds.add(id(stmt))
                needed |= reads(stmt)
        shared = [s for s in body if id(s) in chosen or id(s) in feeds]
        rest = [s for s in body if id(s) not in chosen]
        used = set().union(*[reads(s) or set() for s in rest]) if rest else set()
        passed = [name for s in body if id(s) in chosen for name in sorted(defines(s)) if name in used]
        if not passed or any(not self._passes_as_f32(name, body) for name in passed):
            return None
        work = sum(_weight(s) for s in shared)
        if work < _MIN_SHARED_WORK or trips < 2:
            return None
        # Names that hold one value (two columns' copies of a row's score) take one slot.
        tokens = _tokens(shared)
        slots: dict[tuple, list[str]] = {}
        for name in passed:
            slots.setdefault(tokens.get(name, ("name", name)), []).append(name)
        if len(slots) > _SLOT or self.kernel.block * _SLOT * 4 > _MAX_BYTES:
            return None
        return Plan(lanes, shared, rest, list(slots.values()), trips)

    def _passes_as_f32(self, name: str, body) -> bool:
        """Whether `name` is held in an f32 register (f32, or a narrower or wider float held as
        one), so that a slot of four bytes passes it on exactly."""
        for stmt in statements(body):
            if isinstance(stmt, (Assign, Accum)) and stmt.name == name:
                return dt.dtype(stmt.dtype).reg == "f32"
        return False

    def _share_loop(self, loop) -> bool:
        """Emit `loop` with its shared part computed once per group of lanes; False when
        _share_plan finds nothing to share, and nothing is emitted."""
        plan = self._share_plan(loop)
        if plan is None:
            return False
        body, var, G = loop.body, loop.axis.name, plan.lanes
        if loop.seed:
            self._merged[id(body)] = self._seed_accumulators(body, self._equal_accumulators(body))
        width = 1 << (len(plan.slots) - 1).bit_length()  # f32 values a lane stores, a power of two
        self._lane_slots()
        derive = self.idx.derive
        tid = derive("b32", "mov.u32", "%tid.x")
        lane = derive("b32", "and.b32", tid, G - 1)                    # this lane's place in its group
        first = derive("b32", "and.b32", tid, (~(G - 1)) & 0x7FFFFFFF)  # the group's first lane
        self.idx.assume(lane, Fact(0, G - 1))
        self.idx.assume(first, Fact(0, self.kernel.block - G, G))
        own = self.idx.mul(Lin(tid), Lin(None, _SLOT))
        group = self.idx.mul(Lin(first), Lin(None, _SLOT))
        self.b.comment(f"{var}: {plan.trips} trips in blocks of {G}; each lane computes one trip's shared part")

        full, left = divmod(plan.trips, G)
        saved = self._in_loop, self._unroll_room
        try:
            if full > 1:
                counter = self.b.reg("b32")
                self.b.emit("mov.s32", counter, 0)
                self.idx.assume(counter, Fact(0, (full - 1) * G, G))
                preheader = self.b.mark()
                head, = self.b.labels("block")
                self.b.place(head)
                self._in_loop = True
                with self.scopes.nested(hoist=preheader):
                    self.idx.depth[counter] = self.scopes.current.depth
                    self._shared_block(plan, body, var, Lin(counter), G, lane, own, group, width, plan.trips - 1)
                again = self.b.reg("pred")
                self.b.emit("add.s32", counter, counter, G)
                self.b.emit("setp.lt.s32", again, counter, full * G)
                self.b.emit("bra", head, guard=again)
                self._in_loop = saved[0]
            elif full == 1:
                with self.scopes.nested(hoist=self.b.mark()):
                    self._shared_block(plan, body, var, Lin(None, 0), G, lane, own, group, width, plan.trips - 1)
            if left:
                with self.scopes.nested(hoist=self.b.mark()):
                    self._shared_block(plan, body, var, Lin(None, full * G), left, lane, own, group, width, plan.trips - 1)
        finally:
            self._in_loop, self._unroll_room = saved
        return True

    def _lane_slots(self) -> None:
        """Declare the slots: _SLOT f32 values for every thread of the block. Every shared loop
        of the kernel uses them, and a thread's slot is at one place for all of them: warps run
        at their own pace, so one warp may be storing a later loop's values while another still
        reads an earlier loop's, and no two threads may ever have the same bytes."""
        if _LANES in self.shared:
            return
        from .lower import SharedArray
        self.shared[_LANES] = SharedArray("sh_lanes", 0, (self.kernel.block, _SLOT), 16, dt.F32)
        self.idx.assume("sh_lanes", Fact(div=16))
        self._late_shared.append(f".shared .align 16 .b8 sh_lanes[{self.kernel.block * _SLOT * 4}];")

    def _shared_block(self, plan: Plan, body, var: str, start: Lin, keys: int, lane: str, own: Lin, group: Lin,
                      width: int, last: int) -> None:
        """One block: trips start .. start + keys - 1 of the loop over `var`."""
        b = self.b
        b.emit("bar.warp.sync", "0xffffffff")  # the block before has been read
        # The shared part of trip start + lane (held at the last trip in a short final block).
        trip = self.idx.add(start, Lin(lane))
        if keys < plan.lanes:
            held = b.reg("b32")
            b.emit("min.s32", held, self.idx.reg(trip), last)
            self.idx.assume(held, Fact(self.idx.fact(start).lo, last))
            trip = Lin(held)
        else:
            reg = self.idx.reg(trip)
            self.idx.assume(reg, Fact(self.idx.fact(start).lo, last))
            trip = Lin(reg)
        room = self._unroll_room
        self._unroll_room = True
        with self.scopes.nested(hoist=b.mark()):
            self.scopes.define(var, trip)
            self._stmts(plan.shared)
            values = [self._in_register(names[0], self._type(names[0])) for names in plan.slots]
        self._unroll_room = room
        values += [values[-1]] * (width - len(values))
        for at in range(0, width, 4):
            chunk = values[at:at + 4]
            _, addr = self._address(_LANES, Lin(own.reg, own.const + at))
            b.emit(f"st.shared{dt.vec_suffix(len(chunk))}.f32", addr, vector(chunk))
        b.emit("bar.warp.sync", "0xffffffff")  # every lane's values are in their slots
        # The rest of each trip in turn, with that trip's values.
        for j in range(keys):
            b.comment(f"{var}: trip {j} of this block")
            regs = []
            for at in range(0, width, 4):
                chunk = [b.reg("f32") for _ in range(min(4, width - at))]
                _, addr = self._address(_LANES, Lin(group.reg, group.const + j * _SLOT + at))
                b.emit(f"ld.shared{dt.vec_suffix(len(chunk))}.f32", vector(chunk), addr)
                regs += chunk

            def passed(regs=regs) -> None:
                for names, reg in zip(plan.slots, regs):
                    for name in names:
                        self.scopes.define(name, reg)
            self._trips.append((var, j))
            try:
                self._copy(var, Lin(start.reg, start.const + j), body, annotate=j == 0, stmts=plan.rest, before=passed)
            finally:
                self._trips.pop()


def _weight(stmt) -> int:
    """Statements a trip runs for `stmt`, loops with constant trips counted in full."""
    if isinstance(stmt, Loop):
        return stmt.axis.extent.as_static() * sum(_weight(s) for s in stmt.body)
    return 1


def _tokens(stmts) -> dict[str, tuple]:
    """A token for each name the statements define: names with equal tokens hold equal values."""
    tokens: dict[str, tuple] = {}

    def of(name: str) -> tuple:
        return tokens.get(name, ("outside", name))

    for stmt in stmts:
        if isinstance(stmt, Assign):
            tokens[stmt.name] = (stmt.op.name, dt.dtype(stmt.dtype).name, *map(of, stmt.args))
        elif isinstance(stmt, Let):
            tokens[stmt.name] = ("let", repr(stmt.value), *map(of, sorted(names_used(stmt.value))))
        elif isinstance(stmt, Load):
            where = ("load", stmt.input, repr(stmt.index), *map(of, sorted(names_used(stmt.index))))
            for k, name in enumerate(stmt.names):
                tokens[name] = (*where, k)
        else:
            for name in defines(stmt):
                tokens[name] = ("own", name)
    return tokens
