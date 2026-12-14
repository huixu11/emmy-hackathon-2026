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

The rest can give up more. Online softmax keeps a running max m of the scores, and each key
takes two exponentials of it, `exp(m - max(m, s))` and `exp(s - max(m, s))`: the same two on
every lane of the group, since m is folded from shared values only. Such a fold is cheap to
*replay*: once the scores of a block are in their slots, each lane folds them in order, and
lane r keeps a copy of m as it was before trip r. With that copy it works out what its own
trip derives from m (the exponentials), and stores it in a second part of its slot:

    lane r: s = ...; store s                  (the shared part, as above)
    for each key j of the block:              (the replay)
        lane j: mine = m
        m = max(m, lane j's s)
    lane r: alpha, beta from mine and s; store them          (r's own trip)
    for each key of the block:                (what is left: two multiplies and an fma a value)
        alpha, beta = that lane's; l = l * alpha + beta; out[col] = out[col] * alpha + v * beta

Lane r's copy went through the folds of trips 0 .. r-1 in the loop's own order, so it is the
value the trip would have read, and again every result is the same bit for bit (`_scan_split`).
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import re
from collections import Counter
from dataclasses import dataclass

from emmy.compiler.ir.stmt.blocks import Cond, Loop, StridedLoop
from emmy.compiler.ir.stmt.leaves import Accum, Assign, Init, Let, Load, Select, Write

from . import dtypes as dt
from . import options
from .facts import Fact
from .index import Lin
from .irtree import defines, names_defined, names_used, reads, statements, straight_line, string_leaves, walk
from .ptx import Instr, address, register_class, vector

_MIN_LANES = 4          # a group smaller than this is not worth a store, a barrier and a load
_MAX_ORDERED = 5        # Tile axes at most whose orders are all tried (_placement)
_MIN_SHARED_WORK = 16   # nor is a shared part of fewer statements a trip, inner loops unrolled
_MAX_SLOT = 64          # f32 values in a lane's slot at most: what it may pass on per trip
_MAX_BYTES = 48 * 1024  # of static shared memory, all a block may declare
_REGISTER = re.compile(r"%[a-z]+\d+")
_LANES = "__lanes"      # the name, among the shared arrays, of the slots
_ROOM = 136             # registers for a shared loop's accumulators and the values its loads hold ahead
_MAX_UNROLLED = 64      # blocks of a shared loop at most that are emitted one after the other (_blocks_unrolled)
_SPARE = 32             # registers a block needs besides what the loop holds throughout (_blocks_unrolled)
_UNROLLED_SIZE = 16000  # statements at most in all the unrolled blocks of a loop: about 1 MB of PTX
_ROW_BYTES = 64         # of a row-stored operand that one lane reads, when lanes share a trip (_split)
_MAX_SPLIT_SLOTS = 8    # values of a trip's shared part at most, for lanes to share the trip (_split)
_MIN_SPLIT_TRIPS = 4    # trips of a block at least, when lanes share a trip (_split)
_MIN_PART = 8           # lanes at least in each part of a row that is in two parts (_placement)
# Ops of an instruction or two: a lane's own trip must hold more than these to be worth a replay.
_CHEAP = {"add", "subtract", "multiply", "maximum", "minimum", "negative", "abs", "relu", "square", "where",
          "bitwise_and", "bitwise_or", "bitwise_not"} | dt.COMPARISONS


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


def cell_strides(extents: list[int], order=None) -> list[int]:
    """How far apart in the cell numbering the neighbours along each axis are, when the cells
    are numbered with the axes in `order` from slowest to fastest (None: as they stand)."""
    strides, step = [0] * len(extents), 1
    for i in reversed(order if order is not None else range(len(extents))):
        strides[i] = step
        step *= extents[i]
    return strides


def padded_strides(extents: list[int], order, count: int, lanes: int) -> tuple[list[int], list[int]]:
    """(strides, fast): cell_strides for a numbering that gives each row `lanes` lanes, a power
    of two, where a row is the cells of the `count` fastest axes of `order`, `fast`. The
    strides of those axes are within the row, and the others' count whole rows of lanes."""
    order = list(order) if order is not None else list(range(len(extents)))
    fast, slow = (order[-count:], order[:-count]) if count else ([], order)
    strides, step = [0] * len(extents), 1
    for i in reversed(fast):
        strides[i] = step
        step *= extents[i]
    step = lanes
    for i in reversed(slow):
        strides[i] = step
        step *= extents[i]
    return strides, fast


def _strings(stmt) -> set[str]:
    """Every string a statement holds: the names it mentions, among others."""
    return {leaf for node in walk(stmt) for leaf in string_leaves(node)}


@dataclass
class Scan:
    """The rest of a trip, split again (_scan_split)."""
    folds: list[str]    # accumulators folded from shared values alone: every lane replays them
    replay: list        # their folds
    own: list           # what a lane runs for its own trip, on its copy of them as the trip finds them
    final: list         # what is left for every lane to run for every trip
    slots: list[list[str]]   # the names `final` reads from each value a lane stores of its own trip
    base: int           # where in a lane's slot those values start, in f32
    first: list[int]    # the slots of the shared part's values that `final` still reads
    fits: bool = True   # whether a lane's slot has room for all that


@dataclass
class Merge:
    """A scan that is online softmax, updated once for a block of trips (_merge_plan)."""
    tops: dict[str, str]     # the name of each max(m, s) a trip takes -> the fold m it is of
    own: list                # what a lane runs for its own trip, with the block's max under those names
    scale: list              # A <- A * alpha, once a block, for each sum A
    trip: list               # what is left of every trip: its loads, and A <- A + x * beta
    slots: list[list[str]]   # the names `trip` reads from each value a lane stores of its own trip: the betas
    mine: list               # A <- A + x * beta of a lane's own trip, for the sums it keeps a part of
    parts: list[str]         # those sums: the lanes' parts are added up after the loop
    base: int                # where in a lane's slot the betas start, in f32


@dataclass
class Plan:
    lanes: int          # G: the lanes of a group, and the trips of a block
    shared: list        # the statements each lane runs for one trip of the block
    rest: list          # the statements every lane runs for every trip
    slots: list[list[str]]   # the names the rest reads from each slot of a lane's values
    trips: int
    scan: Scan | None = None
    merge: Merge | None = None
    held: int = 0       # values the loads of a stage may hold in registers ahead of their use
    split: int = 1      # S: the lanes that take one trip's shared part together (_split); G / S trips a block


def _width(n: int) -> int:
    """f32 values stored for n: a power of two, so that they go in whole vectors."""
    return 1 << (n - 1).bit_length()


def _fma_pairs(stmts) -> set[tuple[int, int]]:
    """(product, fold) for each multiply a list of statements has directly before the add that
    folds it: the two that lower.py contracts into one fma (_is_fma_pair), by shape alone."""
    return {(id(a), id(c)) for a, c in zip(stmts, stmts[1:])
            if isinstance(a, Assign) and a.op.name == "multiply" and isinstance(c, Accum) and c.op.name == "add"
            and c.value == a.name}


def _keeps_pairs(body, *parts) -> bool:
    """Whether splitting `body` into `parts` leaves every contraction as it was: a product and
    its fold in one part, and no product next to a fold it was not next to before."""
    before = _fma_pairs(body)
    where = {id(s): k for k, part in enumerate(parts) for s in part if not isinstance(s, Let)}
    return (all(_fma_pairs(part) <= before for part in parts)
            and all(where.get(a) == where.get(c) for a, c in before))


class Lanes:
    """Lane sharing: methods of KernelLowering."""

    def _lane_axis_groups(self, tile, extents: list[int], rasterized: set[int], order=None, pad=None) -> dict[str, int]:
        """For each Tile axis, the aligned lane group that holds one coordinate of it, with the
        cells numbered in `order` (cell_strides) and rows padded as `pad` says (padded_strides).
        A rasterized pair of axes is decoded together from the cell id over the later axis's
        stride (_decode_cell), so both are alike wherever that quotient is.

        In a padded row the lanes past its last cell hold that cell's coordinates again. The
        row's cells are a multiple of every stride within it, so no aligned group of lanes
        within a stride has both a lane before the row's end and one past it: the groups hold.
        `pad` is (the axes of a row, the lanes it has here, the row's first cell here): of a
        row in two parts (_placement) the second starts at a cell of its own, and an aligned
        group of lanes holds one coordinate only if that cell is a multiple of the group too."""
        block = self.kernel.block
        if block is None or self.kernel.launched_threads is None:
            return {}
        strides, fast = (cell_strides(extents, order), []) if pad is None else padded_strides(extents, order, *pad[:2])
        groups = {}
        for i, axis in enumerate(tile.axes):
            stride = strides[max(rasterized)] if i in rasterized else strides[i]
            within = math.gcd(pad[1], pad[2] & -pad[2] if pad[2] else 32) if i in fast else 32
            # An axis of one cell is 0 on every lane.
            groups[axis.name] = 32 if extents[i] == 1 else math.gcd(stride & -stride, block & -block, within)
        return groups

    def _tile_lane_groups(self, tile, extents: list[int], raster, order=None, pad=None) -> dict[str, int]:
        return lane_groups(tile.body,
                           self._lane_axis_groups(tile, extents, set(raster[:2]) if raster else set(), order, pad),
                           self._readonly)

    def _readonly(self, buffer: str) -> bool:
        """An input the kernel never writes."""
        return buffer not in self.shared and buffer in self.kernel.buffers and not self.kernel.buffers[buffer].is_output

    def _placement(self, tile, extents: list[int], raster):
        """(raster, order, pad): how to number the Tile's cells so that lanes have the most
        work to share. `raster` is the numbering the Tile would have otherwise (_raster_pair,
        or None for row by row, the last axis fastest); `order` is None for that, or the axes
        from slowest to fastest; `pad` is None, or (the fastest axes that make a row, the
        parts of a row), a part being (the thread its lanes start at, the lanes a row has in
        it, the row's first cell there, its cells there). Which thread runs which cell is free
        while the cells do not meet: only plain statements, and no thread's own lane or warp
        number.

        A row of 22 cells fills no aligned group of lanes, whatever the order. Given 32 lanes
        it does, and the 10 left over have no cell: they do a lane's part of the shared work
        and store nothing (lower.visit_Write). That takes a launch with the threads for it,
        which Emmy's often has: 352 cells in two blocks of 256 threads leave 160 idle.

        With fewer idle threads a row goes in two parts: 22 cells as 16 on a group of 16 lanes
        and 6 on a group of 8, all the rows' first parts and then all their second parts. The
        Tile's body is then lowered once for each part (lower.visit_Tile), with the groups of
        that part: 24 lanes a row where 32 would not fit.

        Rasterized, a row's cells sit on lanes a group apart; row by row they are neighbours.
        And with the axes a shared loop reads slowest, the lanes that have its work alike are
        the most there can be: attention's Tile is (row block, column block, row, column), a
        row's 32 columns lie in two blocks, and only numbered (row block, row, column block,
        column) do they fill a warp."""
        if not options.on("share") or not options.on("place") or set(self.shared) - {_LANES}:
            return raster, None, None
        plain = (Assign, Accum, Let, Init, Select, Load, Write, Loop, StridedLoop, Cond)
        if any(not isinstance(stmt, plain) for stmt in statements(tile.body)) or {"lane", "warp"} & names_used(tile.body):
            return raster, None, None

        def shared(raster, order, pad=None) -> int:
            """The smallest lane group among the loops there are to share; 0 with none."""
            if pad is not None and len(pad) == 2:  # the least over the parts of a row
                return min(shared(raster, order, (pad[0], lanes, offset)) for _, lanes, offset, _ in pad[1])
            groups = self._tile_lane_groups(tile, extents, raster, order, pad)
            found = []
            for top in tile.body:
                if not isinstance(top, Loop):
                    continue
                for inner in top.body:
                    needs = reads(inner) if isinstance(inner, Loop) and inner.seed else None
                    if needs is not None:
                        found.append(min([groups.get(n, 1) for n in needs - {top.axis.name}] + [32]))
            return min(found, default=0)
        best, score = (raster, None, None), shared(raster, None)
        axes = range(len(extents))
        orders = [None] if raster is not None else []
        if score < 32 and len(extents) <= _MAX_ORDERED:
            orders += [o for o in itertools.permutations(axes) if o != tuple(axes)]
        for order in orders:
            now = shared(None, order)
            if now >= _MIN_LANES and now > score:
                best, score = (None, order, None), now
        block, launched = self.kernel.block, self.kernel.launched_threads
        if score < 32 and options.on("pad") and block is not None and launched is not None \
                and len(extents) <= _MAX_ORDERED:
            for order in [None] + [o for o in itertools.permutations(axes) if o != tuple(axes)]:
                listed = list(order) if order is not None else list(axes)
                for count in range(1, len(extents)):
                    row = math.prod(extents[i] for i in listed[-count:])
                    rows = math.prod(extents[i] for i in listed[:-count])
                    lanes = 1 << (row - 1).bit_length()
                    if lanes == row or lanes > 32:
                        continue
                    # A row on one group of lanes; else its first cells on a full group and
                    # the others on a second, whole warps of each.
                    one, most = [(0, lanes, 0, row)], lanes // 2
                    rest = 1 << (row - most - 1).bit_length()
                    two = [(0, most, 0, most), (rows * most, rest, most, row - most)]
                    for parts in (one, two):
                        # (a part of 4 lanes pays only where the parts take turns through
                        # the launch, lower.visit_Tile: x_a_cross 27.5 -> 20.1 us, and 26.5
                        # with all the 4-lane parts in one block)
                        turns = options.on("mix") and rows % math.lcm(*(32 // math.gcd(32, part[1]) for part in parts)) == 0
                        least = _MIN_LANES if turns else _MIN_PART
                        if any(block % part[1] or part[0] % 32 or part[1] < least for part in parts) \
                                or rows * sum(part[1] for part in parts) > launched:
                            continue
                        now = shared(None, order, (count, parts))
                        if now >= _MIN_LANES and now > score:
                            best, score = (None, order, (count, parts)), now
        return best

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
        if len(slots) > self._slot() or not _keeps_pairs(body, shared, rest):
            return None
        plan = Plan(lanes, shared, rest, list(slots.values()), trips)
        scan = self._scan_split(body, var, plan, carried, bool(loop.seed)) if options.on("scan") else None
        if scan is not None:
            plan.merge = self._merge_plan(plan, scan, bool(loop.seed))
            if plan.merge is not None or scan.fits:
                plan.scan = scan
        # Every lane keeps the loop's accumulators in registers, and its copy of those it
        # replays.
        if plan.merge is not None:
            plan.split = self._split(plan, var)
        copies = len(plan.scan.folds) if plan.scan and not plan.merge else 0
        plan.held = max(0, _ROOM - len(carried) - copies)
        return plan

    def _scan_split(self, body, var: str, plan: Plan, carried: set[str], seeded: bool) -> Scan | None:
        """Split the rest of a trip into the folds every lane replays, what a lane then works
        out for its own trip, and what is left; None when no such split pays.

        A fold `a <- op(a, x)` can be replayed when x is alike on the lanes of the group (a
        value of the shared part, or one from outside the loop), which keeps a alike too. What
        a trip derives from such accumulators and such values alone is alike as well: the lane
        that computed the trip's shared part computes that too, on a copy of the accumulators
        as they were before the trip, and the others read it. No statement left for every
        lane may read a replayed accumulator, which by then holds its value after the block.
        """
        groups, rest, lanes = self._lane_group, plan.rest, plan.lanes
        if any(reads(s) is None for s in rest):
            return None
        given = {name for names in plan.slots for name in names}
        written = Counter(name for s in statements(body) for name in names_defined(s))
        products = {a for a, _ in _fma_pairs(rest)}

        def outside(name: str) -> bool:
            return name not in carried and self.scopes.find(name) is not None and groups.get(name, 1) >= lanes

        folds = {s.name: s for s in rest
                 if isinstance(s, Accum) and not s.base and written[s.name] == 1 and s.op.identity is not None
                 and dt.dtype(s.dtype).reg == "f32" and groups.get(s.name, 1) >= lanes
                 and (s.value in given or outside(s.value))}
        while folds:
            alike = given | set(folds) | {var}
            own: list = []
            for s in rest:
                if isinstance(s, (Assign, Select, Let)) and id(s) not in products and written[s.name] == 1 \
                        and all(n in alike or outside(n) for n in reads(s)):
                    own.append(s)
                    alike.add(s.name)
            chosen = {id(s) for s in own if not isinstance(s, Let)}
            stale = {n for s in rest if id(s) not in chosen and not (isinstance(s, Accum) and s.name in folds)
                     for n in reads(s) if n in folds}
            if not stale:
                break
            for name in stale:
                del folds[name]
        if not folds or not any(isinstance(s, Assign) and s.op.name not in _CHEAP for s in own):
            return None
        replay = list(folds.values())
        taken = {id(s) for s in own} | {id(s) for s in replay}
        mine = [s for s in rest if id(s) in taken]
        final = [s for s in rest if id(s) not in chosen and not (isinstance(s, Accum) and s.name in folds)]
        if not _keeps_pairs(rest, replay, final) or not _keeps_pairs(rest, mine, final):
            return None
        used = set().union(*[reads(s) for s in final]) if final else set()
        passed = [s.name for s in own if not isinstance(s, Let) and s.name in used]
        if not passed or any(not self._passes_as_f32(name, body) for name in passed):
            return None
        # Equal values take one slot: with the accumulators that are equal (two columns' copies
        # of a row's max) and the shared part's equal values numbered alike.
        same = self._equal_accumulators(body) if seeded else {}
        start = {name: ("slot", k) for k, names in enumerate(plan.slots) for name in names}
        start.update({s.name: ("carried", same.get(s.name, s.name)) for s in straight_line(body) if isinstance(s, Accum)})
        tokens = _tokens(mine, start)
        slots: dict[tuple, list[str]] = {}
        for name in passed:
            slots.setdefault(tokens[name], []).append(name)
        base = _width(len(plan.slots))
        base += -base % min(_width(len(slots)), 4)
        first = [k for k, names in enumerate(plan.slots) if used & set(names)]
        return Scan(list(folds), replay, mine, final, list(slots.values()), base, first,
                    base + _width(len(slots)) <= self._slot())

    def _split(self, plan: Plan, var: str) -> int:
        """How many lanes take one trip's shared part together, each with a part of its sums; 1
        when a lane has a trip to itself.

        A lane reads its trip's operand, in attention a key. Keys stored column by column
        (`kt[d, key]`) put the lanes' elements side by side: a load across the warp reads two
        cache lines. Keys stored row by row (`k[key, d]`) put them a row apart, a line for
        every lane, and the load takes that much longer. So there S lanes share a key: each
        reads 64 bytes of its row, a line between them, and sums that part of the dot product;
        a butterfly over the S lanes adds the parts up (_shared_part). A block is then G / S
        keys. The sums are regrouped, so this goes with the softmax by block (_merge_plan),
        and like it with a kernel that loads as it runs (_ahead).
        """
        if not options.on("split") or self._ahead() or not self._batches(plan.shared) or len(plan.slots) > _MAX_SPLIT_SLOTS:
            return 1
        fused = self._fused(plan.shared)
        if fused is None:
            return 1
        loops = fused[1]
        steps = loops[0].axis.extent.as_static()
        rows = False
        for loop in loops:
            for s in loop.body:
                if isinstance(s, Accum) and (s.op.name != "add" or s.base):
                    return 1  # a part of a sum is a sum; of another fold it may not be
                if isinstance(s, Load) and var in names_used(s.index):
                    last = s.index[-1]
                    if type(last).__name__ != "Var" or last.name != loop.axis.name or var not in names_used(s.index[:-1]):
                        return 1  # the trips' elements are not rows of consecutive steps
                    rows = True
        if not rows or self._buffer_dtype(next(s.input for s in loops[0].body if isinstance(s, Load))).nbytes != 4:
            return 1
        lanes = 1
        while lanes * 2 <= steps * 4 // _ROW_BYTES and plan.lanes // (lanes * 2) >= _MIN_SPLIT_TRIPS and steps % (lanes * 8) == 0:
            lanes *= 2
        return lanes

    def _merge_plan(self, plan: Plan, scan: Scan, seeded: bool) -> Merge | None:
        """Online softmax over a block of trips at once, when that is what `scan` is; else None.

        Online softmax keeps a running max m and sums A, and a trip with score s and value x does

            g = max(m, s);  alpha = exp(m - g);  beta = exp(s - g);  A = A * alpha + x * beta;  m = g

        so that A * exp(m) is the plain sum of x * exp(s). Hence over a block of trips, with M
        the max of m and the block's scores,

            A = A * exp(m - M) + sum of x_j * exp(s_j - M);  m = M

        which is the same sum, rounded elsewhere: every sum is rescaled once a block and not
        once a trip, and a trip is left with one fma a sum. The lanes hold the block's scores,
        one each, so M is a butterfly of shuffles away, and lane j weighs its own trip:
        beta_j = exp(s_j - M).

        A sum whose x is a constant (softmax's normaliser: x = 1) is the same on every lane of
        the group, and no lane needs it before the loop ends. So each lane keeps a part of it,
        to which it adds its own trip's term alone, and the parts are added up after the loop,
        by butterfly again: a trip then costs nothing for that sum. That takes a loop whose
        sums start at zero (a seeding loop).

        The scan is matched statement by statement, and anything else in it leaves the replay
        as it is (the same bits as the loop unshared). A butterfly stays inside an aligned
        group of lanes, all of which have cells: the cells of a Tile with such groups are a
        multiple of the group, and the threads past them have left (lower.visit_Tile).

        The block's scores go from lane to lane in registers, so unless a trip reads more of
        the shared part, a lane's slot holds its weights alone.
        """
        if not options.on("block"):
            return None
        given = {name for names in plan.slots for name in names}
        folds = {s.name: s for s in scan.replay}
        if any(s.op.name != "maximum" or s.base or s.value not in given for s in folds.values()):
            return None
        tops: dict[str, str] = {}               # g -> m
        diffs: dict[str, tuple[bool, str]] = {}  # m - g, s - g -> (is it m's, m)
        alpha: dict[str, str] = {}
        beta: dict[str, str] = {}
        own: list = []
        for s in scan.own:
            if isinstance(s, Accum):
                continue  # the folds
            if isinstance(s, Assign):
                args = tuple(s.args)
                derived = set(folds) | set(tops) | set(diffs) | set(alpha) | set(beta)
                m = next((m for m, fold in folds.items() if sorted(args) == sorted((m, fold.value))), None)
                if s.op.name == "maximum" and m is not None:
                    tops[s.name] = m
                    continue
                if s.op.name == "subtract" and len(args) == 2 and args[1] in tops \
                        and args[0] in (tops[args[1]], folds[tops[args[1]]].value):
                    diffs[s.name] = (args[0] == tops[args[1]], tops[args[1]])
                elif s.op.name == "exp" and args[0] in diffs:
                    (alpha if diffs[args[0]][0] else beta)[s.name] = diffs[args[0]][1]
                elif set(args) & derived:
                    return None
            elif isinstance(s, Select):
                if reads(s) & (set(folds) | set(tops) | set(diffs) | set(alpha) | set(beta)):
                    return None
            elif not isinstance(s, Let):
                return None
            own.append(s)
        if not alpha or not beta:
            return None
        special = set(folds) | set(tops) | set(diffs) | set(alpha) | set(beta)
        sums = {s.name for s in scan.final if isinstance(s, Accum)}
        # (a fold counts as reading its own accumulator, which is not a use here)
        uses = Counter(name for s in scan.final for name in reads(s) - ({s.name} if isinstance(s, Accum) else set()))
        scaled: dict[str, tuple[str, str, object]] = {}  # A * alpha -> (A, alpha, the multiply)
        weighed: dict[str, str] = {}                     # x * beta -> beta
        scale: list = []
        trip: list = []
        mine: list = []
        parts: list[str] = []
        constant = {s.name for s in scan.final if isinstance(s, Let) and not names_used(s.value)}
        products = {s.name: s for s in scan.final if isinstance(s, Assign)}
        for s in scan.final:
            if isinstance(s, Assign) and s.op.name == "multiply" and len(s.args) == 2 and set(s.args) & set(alpha):
                acc, by = sorted(s.args, key=lambda name: name in alpha)
                if by not in alpha or acc not in sums or uses[s.name] != 1:
                    return None
                scaled[s.name] = (acc, by, s.op)
            elif isinstance(s, Assign) and s.op.name == "multiply" and len(s.args) == 2 and set(s.args) & set(beta):
                x, by = sorted(s.args, key=lambda name: name in beta)
                if by not in beta or x in special or x in sums or x in scaled or x in weighed or uses[s.name] != 1:
                    return None
                weighed[s.name] = by
                trip.append(s)
            elif isinstance(s, Accum):
                if s.op.name != "add" or s.base not in scaled or s.value not in weighed:
                    return None
                acc, by, times = scaled.pop(s.base)
                if acc != s.name or alpha[by] != beta[weighed.pop(s.value)] or uses[acc] != 1:
                    return None
                scale.append(Accum(name=acc, value=by, op=times, dtype=s.dtype))
                fold, product = dataclasses.replace(s, base=None), products[s.value]
                if seeded and all(x in constant for x in product.args if x not in beta) and trip[-1] is product:
                    trip.pop()
                    mine += [product, fold]
                    parts.append(acc)
                else:
                    trip.append(fold)
            elif reads(s) & (special | sums | set(scaled) | set(weighed)):
                return None
            else:
                trip.append(s)
        if scaled or weighed or not scale:
            return None
        if any(name not in alpha and name not in beta for names in scan.slots for name in names):
            return None
        # The weights the trips still read from the lanes that worked them out.
        read = set().union(*[reads(s) for s in trip]) if trip else set()
        slots = [names for names in scan.slots if names[0] in beta and read & set(names)]
        if any(name not in beta for names in slots for name in names):
            return None
        mine = [s for s in scan.final if isinstance(s, Let) and s.name in constant
                and not any(s is other for other in own)] + mine if mine else []
        base = scan.base if scan.first else 0
        if base + _width(len(slots)) > self._slot():
            return None
        return Merge(tops, own, scale, trip, slots, mine, parts, base)

    def _merged_block(self, plan: Plan, scan: Scan, merge: Merge, body, var: str, start: Lin, keys: int, lane: str,
                      own: Lin, group: Lin, trip: Lin, values: list[str]) -> None:
        """The rest of a block whose online softmax is updated once for the block (_merge_plan)."""
        b = self.b
        at = {name: k for k, names in enumerate(plan.slots) for name in names}
        folds = {s.name: s for s in scan.replay}
        held = {name: self.scopes.lookup(name) for name in folds}
        # The max of each fold and the block's scores. A lane of a short final block that has
        # no trip of its own holds the last trip's score again, which changes no max. Where
        # the lanes keep parts of a sum, such a lane's score is -inf instead: a weight of 0.
        S = plan.split
        leads = None  # where lanes share a trip: the first of them
        if S > 1:
            low, leads = b.reg("b32"), b.reg("pred")
            b.emit("and.b32", low, lane, S - 1)
            b.emit("setp.eq.s32", leads, low, 0)
        if merge.parts and (keys < plan.lanes // S or S > 1):
            # (and so is the score of all but the first of the lanes that share a trip)
            has = b.reg("pred")
            b.emit("setp.lt.s32", has, lane, keys * S)
            if S > 1:
                b.emit("and.pred", has, has, leads)
            values = list(values)
            for k in sorted({at[fold.value] for fold in folds.values()}):
                none = b.reg("f32")
                b.emit("selp.f32", none, values[k], dt.immediate(-math.inf, dt.F32), has)
                values[k] = none
        b.comment(f"{var}: the max of this block's scores, lane to lane")
        tops: dict[str, str] = {}
        for name, reg in held.items():
            if reg in tops:
                continue
            top = values[at[folds[name].value]]
            distance = plan.lanes // 2
            while distance:
                other, both = self._shuffle(top, distance, "0xffffffff", dt.F32), b.reg("f32")
                dt.emit(b, "maximum", both, [top, other], dt.F32)
                top, distance = both, distance // 2
            tops[reg] = b.reg("f32")
            dt.emit(b, "maximum", tops[reg], [top, reg], dt.F32)

        # This lane's own trip weighed against that max, and the sums rescaled to it.
        b.comment(f"{var}: this lane's own trip, and the sums rescaled")

        def given() -> None:
            self._name(plan.slots, values)
            for name, fold in merge.tops.items():
                self._types[name] = dt.dtype(folds[fold].dtype)
                self.scopes.define(name, tops[held[fold]])

        # A trip's weights go in the slot of the trip's number in the group, not of the lane:
        # the trips' weights then lie side by side, and where a slot is no wider than they are
        # (_share_loop) one vector load reads several trips' (128 scalar loads of a kernel
        # with one row a thread became 32, which was the 3% to 11% such kernels were behind).
        wide = _width(len(merge.slots)) if merge.slots else 0
        tight = options.on("tight") and wide and merge.base == 0 and not scan.first
        there = own
        if tight and S > 1:
            place = self.idx.derive("b32", "shr.u32", lane, S.bit_length() - 1)
            there = self.idx.add(group, self.idx.mul(Lin(place), Lin(None, self._slot())))
        run_of = 4 // wide if tight and wide < 4 and self._slot() == wide else 1  # trips a vector load reads
        vectors: dict[int, list] = {}

        def store() -> None:
            if merge.slots:
                self._to_slot(there, merge.base,
                              [self._in_register(names[0], self._type(names[0])) for names in merge.slots],
                              guard=leads if tight and S > 1 else None)
        self._copy(var, trip, body, annotate=False, stmts=merge.own + merge.scale + merge.mine, before=given,
                   after=store)
        for reg, top in tops.items():
            b.emit("mov.f32", reg, top)
        b.emit("bar.warp.sync", "0xffffffff")  # every lane's weights are in its slot

        # What is left of each trip in turn: one fma a sum.
        def weights(j: int) -> list:
            if not merge.slots:
                return []
            if run_of > 1:
                if j // run_of not in vectors:
                    vectors[j // run_of] = self._from_slot(group, j - j % run_of, merge.base, 4)
                return vectors[j // run_of][j % run_of * wide:][:wide]
            return self._from_slot(group, j if tight else j * S, merge.base, len(merge.slots))

        def load(j: int) -> tuple:
            return (weights(j),
                    self._from_slot(group, j * S, 0, len(plan.slots), scan.first) if scan.first else None,
                    self._trip_loads(var, start, j, merge.trip))

        def run(j: int, got: tuple) -> None:
            b.comment(f"{var}: trip {j} of this block")

            def passed() -> None:
                self._name(merge.slots, got[0])
                if got[1] is not None:
                    self._name(plan.slots, got[1])
            self._one_trip(var, start, j, body, merge.trip, passed, got[2])
        self._batched(range(keys), len(merge.slots) + len(scan.first) + _loaded(merge.trip), load, run)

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
        self._lane_slots()
        derive = self.idx.derive
        tid = derive("b32", "mov.u32", "%tid.x")
        lane = derive("b32", "and.b32", tid, G - 1)                    # this lane's place in its group
        first = derive("b32", "and.b32", tid, (~(G - 1)) & 0x7FFFFFFF)  # the group's first lane
        self.idx.assume(lane, Fact(0, G - 1))
        self.idx.assume(first, Fact(0, self.kernel.block - G, G))
        own = self.idx.mul(Lin(tid), Lin(None, self._slot()))
        group = self.idx.mul(Lin(first), Lin(None, self._slot()))
        least = 4  # a slot is a vector at least, unless the lanes' values are to lie side by side
        if plan.merge is not None:
            used = plan.merge.base + len(plan.merge.slots)
            if options.on("tight") and plan.merge.base == 0 and not plan.scan.first and plan.merge.slots:
                least = 1
        else:
            used = plan.scan.base + _width(len(plan.scan.slots)) if plan.scan else len(plan.slots)
        self.lane_need = max(self.lane_need, least, _width(used))
        K = G // plan.split  # the trips of a block
        self.b.comment(f"{var}: {plan.trips} trips in blocks of {K}; " + (
            "each lane computes one trip's shared part" if plan.split == 1
            else f"{plan.split} lanes compute one trip's shared part together"))

        full, left = divmod(plan.trips, K)
        saved = self._in_loop, self._unroll_room, self._held
        self._held = plan.held
        try:
            if full > 1 and self._blocks_unrolled(plan, body, var, full):
                # What the shared part loads alike in every block is loaded by the first: the
                # blocks follow one another, so its registers still hold it (_shared_part).
                self._kept = {} if options.on("keep") else None
                for k in range(full):
                    with self.scopes.nested(hoist=self.b.mark()):
                        self._shared_block(plan, body, var, Lin(None, k * K), K, lane, own, group, plan.trips - 1)
            elif full > 1:
                counter = self.b.reg("b32")
                self.b.emit("mov.s32", counter, 0)
                self.idx.assume(counter, Fact(0, (full - 1) * K, K))
                preheader = self.b.mark()
                head, = self.b.labels("block")
                self.b.place(head)
                self._in_loop = True
                with self.scopes.nested(hoist=preheader):
                    self.idx.depth[counter] = self.scopes.current.depth
                    self._shared_block(plan, body, var, Lin(counter), K, lane, own, group, plan.trips - 1)
                again = self.b.reg("pred")
                self.b.emit("add.s32", counter, counter, K)
                self.b.emit("setp.lt.s32", again, counter, full * K)
                self.b.emit("bra", head, guard=again)
                self._in_loop = saved[0]
            elif full == 1:
                with self.scopes.nested(hoist=self.b.mark()):
                    self._shared_block(plan, body, var, Lin(None, 0), K, lane, own, group, plan.trips - 1)
            if left:
                with self.scopes.nested(hoist=self.b.mark()):
                    self._shared_block(plan, body, var, Lin(None, full * K), left, lane, own, group, plan.trips - 1)
        finally:
            self._in_loop, self._unroll_room, self._held = saved
            self._kept = None
        if plan.merge is not None and plan.merge.parts:
            # Each lane has a part of these sums: all of a group's parts make the sum.
            self.b.comment(f"{var}: the lanes' parts of {', '.join(plan.merge.parts)} added up")
            for reg in dict.fromkeys(self.scopes.lookup(name) for name in plan.merge.parts):
                total, distance = reg, G // 2
                while distance:
                    other, both = self._shuffle(total, distance, "0xffffffff", dt.F32), self.b.reg("f32")
                    self.b.emit("add.f32", both, total, other)
                    total, distance = both, distance // 2
                self.b.emit("mov.f32", reg, total)
        return True

    def _ahead(self) -> bool:
        """Does this kernel issue the loads of its shared loops itself, in batches ahead of their
        use (_batched)? Not with .minnctapersm 1: ptxas may then use every register, and issues
        loads early itself; the gates only stood in its way (measured: 17 attention kernels
        0.85x the time without them, and 1.39x without them and without the hint). A kernel
        with data other than f32 loads as before: its loops were never in batches, and what the
        hint and its followers (_blocks_unrolled, _split) do there was a gain on some and a
        loss on others."""
        from .lower import one_wave
        return options.on("batch") and not one_wave(self.kernel, True)

    def _blocks_unrolled(self, plan: Plan, body, var: str, blocks: int) -> bool:
        """Are the `blocks` blocks of a shared loop emitted one after the other, not as a loop?
        Straight-line, ptxas starts a block's loads during the block before, and it was the
        faster on 12 of 13 kernels (0.85x on those). The thirteenth held four query rows of 64 values,
        more than a thread has registers: in a loop each block reloads them, unrolled ptxas
        tried to keep them and spilled (2x the time). So: only with every register at hand
        (.minnctapersm 1), and when the values the shared part reads alike on every trip, and
        the loop's accumulators, leave registers over."""
        if not options.on("unroll") or self._ahead() or blocks > _MAX_UNROLLED:
            return False
        # (and while the module stays small: 64 blocks of y_s_1x1x256x64 are 0.9 MB of PTX,
        # a second to compile, and 0.70x the time of the loop)
        trips = plan.lanes // plan.split
        size = sum(_weight(s) for s in plan.shared) // plan.split \
            + trips * sum(_weight(s) for s in (plan.merge.trip if plan.merge else plan.rest))
        if blocks * size > _UNROLLED_SIZE * self.unroll_scale:
            return False
        kept = sum(inner.axis.extent.as_static() * sum(len(s.names) for s in inner.body
                                                       if isinstance(s, Load) and var not in names_used(s.index))
                   for inner in plan.shared if isinstance(inner, Loop) and inner.axis.extent.as_static() is not None)
        kept //= plan.split  # a lane reads its part of them
        carried = sum(isinstance(s, Accum) for s in straight_line(body))
        return kept + carried <= min(255, 65536 // self.kernel.block) - _SPARE

    def _slot(self) -> int:
        """f32 values in a thread's slot: the size this lowering was told to use (lane_slot), or
        else the most the block's static shared memory gives every thread. compile_file lowers
        a kernel with that first, and again with the size its loops turned out to use."""
        if self.lane_slot is not None:
            return self.lane_slot
        room = _MAX_BYTES // (4 * self.kernel.block)
        return min(_MAX_SLOT, 1 << (room.bit_length() - 1)) if room else 0

    def _lane_slots(self) -> None:
        """Declare the slots: _slot() f32 values for every thread of the block. Every shared loop
        of the kernel uses them, and a thread's slot is at one place for all of them: warps run
        at their own pace, so one warp may be storing a later loop's values while another still
        reads an earlier loop's, and no two threads may ever have the same bytes."""
        if _LANES in self.shared:
            return
        from .lower import SharedArray
        self.shared[_LANES] = SharedArray("sh_lanes", 0, (self.kernel.block, self._slot()), 16, dt.F32)
        self.idx.assume("sh_lanes", Fact(div=16))
        self._late_shared.append(f".shared .align 16 .b8 sh_lanes[{self.kernel.block * self._slot() * 4}];")

    def _shared_block(self, plan: Plan, body, var: str, start: Lin, keys: int, lane: str, own: Lin, group: Lin,
                      last: int) -> None:
        """One block: trips start .. start + keys - 1 of the loop over `var`."""
        b = self.b
        b.emit("bar.warp.sync", "0xffffffff")  # the block before has been read
        # The shared part of trip start + lane (held at the last trip in a short final block);
        # start + lane / S where S lanes take a trip together.
        place = lane
        if plan.split > 1:
            place = self.idx.derive("b32", "shr.u32", lane, plan.split.bit_length() - 1)
            self.idx.assume(place, Fact(0, plan.lanes // plan.split - 1))
        trip = self.idx.add(start, Lin(place))
        if keys < plan.lanes // plan.split:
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
            self._shared_part(plan.shared, var, plan.split, lane)
            values = [self._in_register(names[0], self._type(names[0])) for names in plan.slots]
        self._unroll_room = room
        if plan.merge is not None and not plan.scan.first:
            # The scores go from lane to lane in registers (_merged_block): nothing to store.
            self._merged_block(plan, plan.scan, plan.merge, body, var, start, keys, lane, own, group, trip, values)
            return
        self._to_slot(own, 0, values)
        b.emit("bar.warp.sync", "0xffffffff")  # every lane's values are in their slots
        if plan.scan is None:
            # The rest of each trip in turn, with that trip's values. Not in batches: what is
            # left of a trip here is long (softmax's exponentials for every row), the wait for
            # a load is little beside it, and loads held in registers as well would leave the
            # arithmetic too few.
            for j in range(keys):
                b.comment(f"{var}: trip {j} of this block")
                got = self._from_slot(group, j, 0, len(plan.slots))
                self._one_trip(var, start, j, body, plan.rest, lambda got=got: self._name(plan.slots, got), {})
            return
        if plan.merge is not None:
            self._merged_block(plan, plan.scan, plan.merge, body, var, start, keys, lane, own, group, trip, values)
        else:
            self._scanned_block(plan, plan.scan, body, var, start, keys, lane, own, group, trip, values)

    def _scanned_block(self, plan: Plan, scan: Scan, body, var: str, start: Lin, keys: int, lane: str, own: Lin,
                       group: Lin, trip: Lin, values: list[str]) -> None:
        """The rest of a block whose trips are split again (_scan_split)."""
        b = self.b
        # The replay: every lane folds the block's shared values in order, and lane j keeps the
        # accumulators as they are before trip j.
        held = {name: self.scopes.lookup(name) for name in scan.folds}
        mine = {reg: b.reg("f32") for reg in dict.fromkeys(held.values())}
        for reg, copy in mine.items():
            b.emit("mov.f32", copy, reg)
        wanted = sorted({k for k, names in enumerate(plan.slots) if any(s.value in names for s in scan.replay)})

        def replay(j: int, regs: list) -> None:
            b.comment(f"{var}: trip {j} of this block, replayed")

            def before() -> None:
                self._name(plan.slots, regs)
                if j:
                    at = b.reg("pred")
                    b.emit("setp.eq.s32", at, lane, j)
                    for reg, copy in mine.items():
                        b.emit("mov.f32", copy, reg, guard=at)
            self._copy(var, Lin(start.reg, start.const + j), body, annotate=j == 0, stmts=scan.replay, before=before)
        self._batched(range(keys), len(wanted), lambda j: self._from_slot(group, j, 0, len(plan.slots), wanted), replay)

        # This lane's own trip, on its copy of the accumulators.
        b.comment(f"{var}: this lane's own trip")

        def copies() -> None:
            self._name(plan.slots, values)
            for name, reg in held.items():
                self.scopes.define(name, mine[reg])

        def store() -> None:
            self._to_slot(own, scan.base, [self._in_register(names[0], self._type(names[0])) for names in scan.slots])
        self._copy(var, trip, body, annotate=True, stmts=scan.own, before=copies, after=store)
        b.emit("bar.warp.sync", "0xffffffff")  # every lane's own trip is in its slot

        # What is left of each trip in turn.
        def load(j: int) -> tuple:
            return (self._from_slot(group, j, scan.base, len(scan.slots)),
                    self._from_slot(group, j, 0, len(plan.slots), scan.first) if scan.first else None,
                    self._trip_loads(var, start, j, scan.final))

        def run(j: int, got: tuple) -> None:
            b.comment(f"{var}: trip {j} of this block")

            def passed() -> None:
                self._name(scan.slots, got[0])
                if got[1] is not None:
                    self._name(plan.slots, got[1])
            self._one_trip(var, start, j, body, scan.final, passed, got[2])
        self._batched(range(keys), len(scan.slots) + len(scan.first) + _loaded(scan.final),
                      load, run)

    def _one_trip(self, var: str, start: Lin, j: int, body, stmts, before, loaded: dict) -> None:
        """Statements of trip start + j of the loop, for every lane; `loaded` holds the values
        its loads were issued for ahead of it (_trip_loads)."""
        saved = self._prefetched
        self._prefetched = {**(saved or {}), **loaded}
        self._trips.append((var, j))
        try:
            self._copy(var, Lin(start.reg, start.const + j), body, annotate=j == 0, stmts=stmts, before=before)
        finally:
            self._trips.pop()
            self._prefetched = saved

    def _trip_loads(self, var: str, start: Lin, j: int, stmts) -> dict:
        """Issue the loads from inputs that trip start + j has directly among `stmts`: site ->
        registers, as _prefetch_loads gives them. Nothing without batches (_batched)."""
        sites: dict = {}
        if not self._batches(stmts):
            return sites
        self._trips.append((var, j))
        try:
            with self.scopes.nested(hoist=self.b.mark()):
                self.scopes.define(var, Lin(start.reg, start.const + j))
                self._prefetch_walk([s for s in stmts if isinstance(s, Load)], var, sites, {}, None, every=True)
        finally:
            self._trips.pop()
        return sites

    # ---- loads in batches ---------------------------------------------------------------------

    def _batches(self, stmts) -> bool:
        """Are the loads from inputs among `stmts` issued in batches (options)? Only when all
        of them read f32: a value of another type takes more than one register while it is
        held, or instructions to convert, and what was measured is f32."""
        return options.on("batch") and all(self._buffer_dtype(s.input) is dt.F32 for s in walk(stmts)
                                           if isinstance(s, Load) and self._input(s))

    def _gate(self) -> None:
        """End the basic block here, with a branch that is never taken, and keep the loads
        placed since the branch or label before ahead of it. ptxas orders the instructions of
        a basic block itself, and keeps few loads under way: often it puts a load right before
        the first use of its value. The warp then waits out the load's latency, about 30 ns on
        an L40S, the time of some forty multiplies, and in a block of a few warps nothing else
        runs meanwhile. A load issued while another is under way costs no such wait.

        ptxas moves nothing up across a branch, but it does move a load down across one when
        only one side uses the value. So the branch goes to a block of its own that uses every
        value loaded (_cold_blocks): both sides need them, and the loads stay where they are,
        issued together.

        The branch is taken if the low half of the first buffer's address, a multiple of 16,
        equals an odd number, a different one at every gate: tests that settle one another
        ptxas folds into one."""
        never = self.b.reg("pred")
        (cold,) = self.b.labels("cold")
        self._cold.append(cold)
        low = self.idx.derive("b32", "cvt.u32.u64", next(iter(self.globals.values())))
        self.b.emit("setp.eq.u32", never, low, 2 * len(self._cold) - 1)
        self.b.emit("bra", cold, guard=never)

    def _cold_blocks(self, lines: list) -> list:
        """`lines`, the kernel's finished stream, followed by the block of every gate (_gate):
        it adds up one value of each load between the gate and the branch or label before it,
        stores the sum in the lanes' slots and returns. No thread ever runs it. A gate with no
        load to keep is dropped."""
        gates = set(self._cold)
        out: list = []
        blocks: list = []
        loads: list[str] = []
        for line in lines:
            if not isinstance(line, Instr):
                if not line.lstrip().startswith("//"):  # a label
                    loads = []
            elif line.opcode.startswith("ld.") and not line.opcode.startswith("ld.param"):
                loads.append(_REGISTER.search(line.operands[0])[0])
            elif line.opcode == "bra":
                kept, loads = loads, []
                if line.guard is not None and line.operands[0] in gates:
                    if not kept:
                        test = out.pop()
                        assert isinstance(test, Instr) and test.operands[0] == line.guard
                        continue
                    blocks += self._cold_block(line.operands[0], kept)
            out.append(line)
        return out + blocks

    def _cold_block(self, label: str, loaded: list[str]) -> list:
        """The block at `label`, which uses the registers `loaded`."""
        block: list = [f"{label}:"]
        by_class: dict[str, list[str]] = {}
        for reg in loaded:
            by_class.setdefault(register_class(reg), []).append(reg)
        for cls, regs in by_class.items():
            total = regs[0]
            if len(regs) > 1:
                total = self.b.reg(cls)
                fold = f"add.{cls}" if cls in ("f32", "f64") else f"xor.{cls}"
                block.append(Instr(fold, [total, regs[0], regs[1]]))
                block += [Instr(fold, [total, total, reg]) for reg in regs[2:]]
            block.append(Instr(f"st.shared.{cls}", [address(self.shared[_LANES].symbol), total]))
        block.append(Instr("ret", []))
        return block

    def _batched(self, units, values: int, load, run) -> None:
        """For each unit in turn, run(unit, load(unit)), where a unit loads `values` values. The
        loads are issued ahead, those of n units:

            loads of units 0 .. n-1 | unit 0, loads of unit n | unit 1, loads of unit n+1 | ...

        (| is a gate.) So a load has the time of n - 1 units to arrive, and the values that
        wait in registers are no more than the loop has room for (Plan.held): ptxas keeps
        there as well what it loads once for all trips (a query row), and spills when they
        run out. Without batches (options), or when not even two units' loads fit, every unit
        loads as it runs."""
        units = list(units)
        ahead = min(len(units), self._held // max(values, 1))
        if not self._ahead() or ahead < min(len(units), 2):
            for unit in units:
                run(unit, load(unit))
            return
        got = [load(unit) for unit in units[:ahead]]
        self._gate()
        for i, unit in enumerate(units):
            run(unit, got[i])
            if i + ahead < len(units):
                got.append(load(units[i + ahead]))
                self._gate()

    def _shared_part(self, stmts, var: str, lanes: int = 1, lane: str | None = None) -> None:
        """Emit the shared part of one trip. Its inner loops (a row's dot product each) walk
        the same range, one after the other in the IR. Here they advance together, a batch of
        steps at a time, behind the loads of the next batch (_batched): each folds its own
        accumulator in its own order as before.

        With `lanes` > 1 that many lanes take the trip together (_split): lane `lane` of the
        group walks the part of the range that `lane` mod `lanes` picks, and after the loops a
        butterfly over those lanes adds their sums up."""
        split = self._fused(stmts) if self._batches(stmts) else None
        if split is None:
            self._stmts(stmts)
            return
        head, loops, tail = split
        self._stmts(head)
        for loop in loops:
            self.b.comment(loop.pretty()[0].strip())
            self._merged[id(loop.body)] = self._seed_accumulators(loop.body, self._equal_accumulators(loop.body))
        steps = loops[0].axis.extent.as_static() // lanes
        first = Lin(None, 0)  # the first step of this lane's part of the range
        if lanes > 1:
            part = self.idx.derive("b32", "and.b32", lane, lanes - 1)
            self.idx.assume(part, Fact(0, lanes - 1))
            first = self.idx.mul(Lin(part), Lin(None, steps))
            if first.reg is not None:
                self.idx.assume(first.reg, Fact(0, (lanes - 1) * steps, steps))
        a_step = len({(s.input, repr(s.index), k) for loop in loops for s in loop.body if isinstance(s, Load)
                      for k in range(len(s.names))})  # the rows' loops read some addresses alike

        def load(chunk: range) -> dict:
            sites: dict = {}
            loaded: dict = dict(self._kept or {})
            for loop in loops:
                for k in chunk:
                    self._trips.append((loop.axis.name, k))
                    try:
                        with self.scopes.nested(hoist=self.b.mark()):
                            self.scopes.define(loop.axis.name, Lin(first.reg, first.const + k))
                            self._prefetch_walk(loop.body, var, sites, loaded, None, every=True)
                    finally:
                        self._trips.pop()
            if self._kept is not None:  # the loads whose address has nothing of this trip
                self._kept.update({same: got for same, got in loaded.items() if all(name != var for name, _ in same[2])})
            return sites

        def run(chunk: range, sites: dict) -> None:
            saved = self._prefetched
            self._prefetched = {**(saved or {}), **sites}
            try:
                for loop in loops:
                    for k in chunk:
                        self._trips.append((loop.axis.name, k))
                        try:
                            self._copy(loop.axis.name, Lin(first.reg, first.const + k), loop.body, annotate=k == 0)
                        finally:
                            self._trips.pop()
            finally:
                self._prefetched = saved
        # A unit is a whole vector of every row: four steps of a row are one load.
        self._batched([range(i, min(i + 4, steps)) for i in range(0, steps, 4)], 4 * a_step, load, run)
        if lanes > 1:
            self.b.comment(f"the sums of the {lanes} lanes that share this trip, added up")
            sums = [s.name for loop in loops for s in loop.body if isinstance(s, Accum)]
            for reg in dict.fromkeys(self.scopes.lookup(name) for name in sums):
                total, distance = reg, lanes // 2
                while distance:
                    other, both = self._shuffle(total, distance, "0xffffffff", dt.F32), self.b.reg("f32")
                    self.b.emit("add.f32", both, total, other)
                    total, distance = both, distance // 2
                self.b.emit("mov.f32", reg, total)
        self._stmts(tail)

    def _fused(self, stmts) -> tuple[list, list, list] | None:
        """(what comes first, the loops to advance together, what comes after them), or None
        when the statements have no such loops. The loops are seeded, of one constant trip
        count, unrolled anyway, load only from inputs and read nothing of each other; a
        statement between two of them is put off until after them, which needs it to read
        nothing they define: all of these are pure, so only their order among themselves and
        towards what they read matters."""
        head, loops, tail = [], [], []
        defined: set[str] = set()   # by the loops so far, and by what is put off
        waiting: set[str] = set()   # read by what is put off
        for stmt in stmts:
            needs = reads(stmt)
            if needs is None:
                return None
            fits = (isinstance(stmt, Loop) and stmt.seed and stmt.axis.extent.as_static() is not None
                    and all(isinstance(s, (Load, Assign, Accum, Let)) for s in stmt.body)
                    and all(self._input(s) for s in stmt.body if isinstance(s, Load))
                    and (not loops or stmt.axis.extent.as_static() == loops[0].axis.extent.as_static())
                    and self._unrolls(stmt.axis.extent.as_static(), len(stmt.body), False, stmt.unroll)
                    and not needs & defined and not defines(stmt) & waiting)
            if fits:
                loops.append(stmt)
                defined |= defines(stmt)
            elif not loops:
                head.append(stmt)
            else:
                tail.append(stmt)
                defined |= defines(stmt)
                waiting |= needs
        if not loops or not _keeps_pairs(stmts, head, loops, tail):
            return None
        return head, loops, tail

    def _name(self, slots: list[list[str]], regs: list) -> None:
        """Define the names of each slot as the register that holds its value, where there is one."""
        for names, reg in zip(slots, regs):
            if reg is not None:
                for name in names:
                    self.scopes.define(name, reg)

    def _to_slot(self, own: Lin, base: int, values: list[str], guard: str | None = None) -> None:
        """Store values in this lane's slot from f32 `base` on, in whole vectors."""
        values = values + [values[-1]] * (_width(len(values)) - len(values))
        for at in range(0, len(values), 4):
            chunk = values[at:at + 4]
            _, addr = self._address(_LANES, Lin(own.reg, own.const + base + at))
            self.b.emit(f"st.shared{dt.vec_suffix(len(chunk))}.f32", addr, vector(chunk), guard=guard)

    def _from_slot(self, group: Lin, j: int, base: int, n: int, wanted=None) -> list:
        """The n values lane j of the group stored from f32 `base` on, each in a register; with
        `wanted`, only the vectors that hold one of those values, and None for the others."""
        width = _width(n)
        regs: list = []
        for at in range(0, width, 4):
            size = min(4, width - at)
            if wanted is not None and not any(at <= k < at + size for k in wanted):
                regs += [None] * size
                continue
            chunk = [self.b.reg("f32") for _ in range(size)]
            _, addr = self._address(_LANES, Lin(group.reg, group.const + j * self._slot() + base + at))
            self.b.emit(f"ld.shared{dt.vec_suffix(size)}.f32", vector(chunk), addr)
            regs += chunk
        return regs


def _loaded(stmts) -> int:
    """Values the Load statements directly among `stmts` bring in."""
    return sum(len(s.names) for s in stmts if isinstance(s, Load))


def _weight(stmt) -> int:
    """Statements a trip runs for `stmt`, loops with constant trips counted in full."""
    if isinstance(stmt, Loop):
        return stmt.axis.extent.as_static() * sum(_weight(s) for s in stmt.body)
    return 1


def _tokens(stmts, start: dict[str, tuple] | None = None) -> dict[str, tuple]:
    """A token for each name the statements define: names with equal tokens hold equal values,
    given that the names of `start` with equal tokens do when the statements begin."""
    tokens: dict[str, tuple] = dict(start or {})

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
        elif isinstance(stmt, Accum) and stmt.name in tokens:
            tokens[stmt.name] = ("fold", stmt.op.name, dt.dtype(stmt.dtype).name, of(stmt.base or stmt.name), of(stmt.value))
        else:
            for name in defines(stmt):
                tokens[name] = ("own", name)
    return tokens
