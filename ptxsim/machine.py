"""A SIMT machine in numpy: every thread of the launch runs the module's instructions, one
array element per thread.

    registers     name -> array over the launch's threads, in the register's own class
    global memory one heap holding every buffer, with unmapped gaps between them
    shared memory one window per block
    control       a program counter per thread; the threads furthest behind run first, so a
                  warp arrives together at a shuffle and a block at a barrier

It also checks what a GPU leaves undefined and a run on one cannot show: accesses outside a
buffer or misaligned, `ld.global.nc` of memory the kernel wrote, shared memory read before any
thread wrote it or before the `cp.async` that fills it was waited for, a shared read or write
that no barrier orders after another thread's write, a shuffle that reads a lane which is not
executing it, and barriers that can never be released.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

from .parse import Instr, Module, SimError, parse

GLOBAL_BASE = 1 << 36   # where the heap of buffers starts, so a truncated address is caught
_GAP = 256              # unmapped bytes between two buffers

DTYPES = {
    "f32": np.float32, "f64": np.float64, "pred": np.bool_,
    "b8": np.uint8, "u8": np.uint8, "s8": np.int8,
    "b16": np.uint16, "u16": np.uint16, "s16": np.int16,
    "b32": np.uint32, "u32": np.uint32, "s32": np.int32,
    "b64": np.uint64, "u64": np.uint64, "s64": np.int64,
}
_CLASS = {**DTYPES, "s8": np.uint8, "s16": np.uint16, "s32": np.uint32, "s64": np.uint64, "f16": np.uint16}
_POISON = {4: 0x7FC0DEAD, 8: 0x7FF80000DEADBEEF}  # a NaN in either width, for values no GPU defines

PLAIN, BRANCH, RETURN, BARRIER, WARP_BARRIER = range(5)
_REGISTER = re.compile(r"%[\w$]+")


def _dtype(name: str) -> np.dtype:
    try:
        return np.dtype(DTYPES[name])
    except KeyError:
        raise SimError(f"unknown type .{name}") from None


class Machine:
    def __init__(self, module: Module | str, grid: int, block: int, buffers: dict[str, np.ndarray],
                 smem_bytes: int = 0, sanitize: bool = True, max_threads: int = 1 << 14) -> None:
        self.m = parse(module) if isinstance(module, str) else module
        self.grid, self.block = grid, block
        self.sanitize = sanitize
        self.stats: Counter = Counter()
        self.warnings: Counter = Counter()
        # Blocks meet only in global memory, so the launch runs a slice of its blocks at a time:
        # any order of blocks is one a GPU may take, and a slice bounds the memory.
        self.slice = max(1, min(grid, max_threads // block))
        self.cls = {name: np.dtype(_CLASS[t]) for name, t in self.m.registers.items()}
        self._map_globals(buffers)
        self._map_shared(smem_bytes)
        self._enter(0, self.slice)
        self.program = [self._compile(ins) for ins in self.m.instrs]
        self._dead_after = self._lifetimes()

    def _enter(self, first: int, blocks: int) -> None:
        """Fresh threads for blocks first .. first + blocks - 1."""
        self.N = blocks * self.block
        local = np.arange(self.N, dtype=np.int64)
        self.blk = local // self.block                  # the block's place in this slice
        self.tid = (local % self.block).astype(np.uint32)
        self.ctaid = (first + self.blk).astype(np.uint32)
        self.lane = (local % self.block) % 32
        self.warp = self.blk * (-(-self.block // 32)) + (local % self.block) // 32   # a number per warp
        self.R: dict[str, np.ndarray] = {}
        self.block_epoch = np.zeros(self.N, np.int32)   # barriers each thread has passed
        self.warp_epoch = np.zeros(self.N, np.int32)
        self.commits = np.zeros(self.N, np.int32)       # cp.async groups each thread has committed
        self.landed = np.zeros(self.N, np.int32)        # ... and how many of them it has waited for
        self.S[:] = 0
        if self.sanitize:
            self.s_writer[:] = -1                       # the thread that last wrote each shared byte
            self.s_block_epoch[:] = 0                   # ... and its epochs when it did
            self.s_warp_epoch[:] = 0
            self.s_group[:] = -1                        # the cp.async group in flight to it

    def run(self) -> None:
        for first in range(0, self.grid, self.slice):
            if first:
                self._enter(first, min(self.slice, self.grid - first))
            self._run_slice()

    def _lifetimes(self) -> list[tuple[int, str]]:
        """(last instruction that can use it, register), sorted: a register is dropped once
        every thread is past that instruction, which keeps a fully unrolled kernel of 100,000
        registers in memory. An interval that meets a loop is stretched over the whole loop."""
        index = {name: i for i, name in enumerate(self.cls)}
        first = np.full(len(index), len(self.m.instrs), np.int64)
        last = np.full(len(index), -1, np.int64)
        loops = []
        for pos, ins in enumerate(self.m.instrs):
            names = set(_REGISTER.findall(" ".join(ins.args)))
            if ins.guard:
                names.add(ins.guard[0])
            for name in names:
                i = index.get(name)
                if i is not None:
                    first[i] = min(first[i], pos)
                    last[i] = pos
            if ins.op == "bra" and self.m.labels.get(ins.args[0], pos + 1) <= pos:
                loops.append((self.m.labels[ins.args[0]], pos))
        changed = True
        while changed:
            changed = False
            for top, bottom in loops:
                inside = (first <= bottom) & (last >= top) & ((first > top) | (last < bottom))
                if inside.any():
                    first[inside] = np.minimum(first[inside], top)
                    last[inside] = np.maximum(last[inside], bottom)
                    changed = True
        names = list(index)
        return sorted((int(last[i]), names[i]) for i in range(len(names)) if last[i] >= 0)

    # ---- memory ----------------------------------------------------------------------------

    def _map_globals(self, buffers: dict[str, np.ndarray]) -> None:
        if len(buffers) != len(self.m.params):
            raise SimError(f"the entry takes {len(self.m.params)} parameters, the launch passes {len(buffers)}")
        self.buffers = buffers
        self.base: dict[str, int] = {}
        offset = _GAP
        for name, array in buffers.items():
            self.base[name] = offset
            offset += -(-array.nbytes // _GAP) * _GAP + _GAP
        self.G = np.zeros(offset, np.uint8)
        self.gvalid = np.zeros(offset, np.bool_)
        self.gdirty = np.zeros(offset, np.bool_)
        for name, array in buffers.items():
            start = self.base[name]
            self.G[start:start + array.nbytes] = np.ascontiguousarray(array).view(np.uint8).ravel()
            self.gvalid[start:start + array.nbytes] = True
        self.Gv = {size: self.G.view(f"u{size}") for size in (1, 2, 4, 8)}

    def read_back(self) -> None:
        """Copy the heap back into the buffers the caller passed."""
        for name, array in self.buffers.items():
            start = self.base[name]
            array.reshape(-1).view(np.uint8)[:] = self.G[start:start + array.nbytes]

    def _map_shared(self, smem_bytes: int) -> None:
        self.symbols: dict[str, int] = {}
        offset = 0
        for name, align, size in self.m.shared:
            offset = -(-offset // align) * align
            self.symbols[name] = offset
            offset += smem_bytes if size is None else size
        self.S_bytes = -(-offset // 16) * 16
        total = max(self.slice * self.S_bytes, 16)
        self.S = np.zeros(total, np.uint8)
        self.Sv = {size: self.S.view(f"u{size}") for size in (1, 2, 4, 8)}
        if self.sanitize:
            self.s_writer = np.zeros(total, np.int32)
            self.s_block_epoch = np.zeros(total, np.int32)
            self.s_warp_epoch = np.zeros(total, np.int32)
            self.s_group = np.zeros(total, np.int32)

    def _global_offsets(self, addr: np.ndarray, size: int, ins: Instr) -> np.ndarray:
        off = np.asarray(addr, np.int64) - GLOBAL_BASE
        inside = (off >= 0) & (off + size <= self.G.size)
        if inside.all():
            inside = self.gvalid[off] & self.gvalid[off + size - 1]
        if not inside.all():
            raise SimError(f"line {ins.line}: {ins.op} outside every buffer ({self._where(off, ~inside)})")
        if size > 1 and (off & (size - 1)).any():
            raise SimError(f"line {ins.line}: {ins.op} at an address that is not a multiple of {size}")
        return off

    def _where(self, off: np.ndarray, bad: np.ndarray) -> str:
        first = int(np.atleast_1d(off)[np.flatnonzero(np.atleast_1d(bad))[0]])
        before = [n for n in self.base if self.base[n] <= first]
        if not before:
            return f"before the first buffer, {next(iter(self.base))!r}"
        name = before[-1]
        return f"{first - self.base[name] - self.buffers[name].nbytes} bytes past the end of {name!r}"

    def _shared_offsets(self, addr: np.ndarray, size: int, sel, ins: Instr) -> np.ndarray:
        a = np.asarray(addr).astype(np.int64)
        if ((a < 0) | (a + size > self.S_bytes)).any():
            raise SimError(f"line {ins.line}: {ins.op} outside the block's {self.S_bytes} bytes of shared memory")
        if size > 1 and (a & (size - 1)).any():
            raise SimError(f"line {ins.line}: {ins.op} at a shared address that is not a multiple of {size}")
        return (self.blk if sel is None else self.blk[sel]) * self.S_bytes + a

    def _threads(self, sel) -> np.ndarray:
        return np.arange(self.N) if sel is None else sel

    def _shared_bytes(self, flat: np.ndarray, size: int) -> np.ndarray:
        return (flat[:, None] + np.arange(size)).ravel()

    def _ordered(self, cells: np.ndarray, threads: np.ndarray) -> np.ndarray:
        """Whether each access by `threads` comes after the last write to `cells`: by the same
        thread, or with a barrier both threads passed in between."""
        writer = self.s_writer[cells]
        same = writer == threads
        after_block = self.block_epoch[threads] > self.s_block_epoch[cells]
        after_warp = (self.warp[np.maximum(writer, 0)] == self.warp[threads]) & (self.warp_epoch[threads] > self.s_warp_epoch[cells])
        return same | after_block | after_warp

    def _check_shared_read(self, flat: np.ndarray, size: int, sel, ins: Instr) -> None:
        if not self.sanitize:
            return
        cells = self._shared_bytes(flat, size)
        threads = np.repeat(self._threads(sel), size)
        writer = self.s_writer[cells]
        if (writer < 0).any():
            raise SimError(f"line {ins.line}: {ins.op} reads shared memory that no thread has written")
        group = self.s_group[cells]
        if (group >= self.landed[writer]).any():
            raise SimError(f"line {ins.line}: {ins.op} reads shared memory a cp.async is still filling "
                           "(no cp.async.wait_group covers it)")
        if not self._ordered(cells, threads).all():
            raise SimError(f"line {ins.line}: {ins.op} reads shared memory another thread wrote, with no barrier between")

    def _note_shared_write(self, flat: np.ndarray, size: int, sel, ins: Instr, group: np.ndarray | None = None) -> None:
        if not self.sanitize:
            return
        cells = self._shared_bytes(flat, size)
        threads = np.repeat(self._threads(sel), size)
        if not ((self.s_writer[cells] < 0) | self._ordered(cells, threads)).all():
            raise SimError(f"line {ins.line}: {ins.op} writes shared memory another thread wrote, with no barrier between")
        self.s_writer[cells] = threads
        if (self.s_writer[cells] != threads).any():  # the caller checks that they store one value
            self.warnings["several threads stored one value to the same shared bytes at once"] += 1
        self.s_block_epoch[cells] = self.block_epoch[threads]
        self.s_warp_epoch[cells] = self.warp_epoch[threads]
        self.s_group[cells] = -1 if group is None else np.repeat(group, size)

    # ---- operands --------------------------------------------------------------------------

    def _fit(self, val: np.ndarray, cls: np.dtype, name: str) -> np.ndarray:
        if val.dtype.itemsize == cls.itemsize and cls != np.bool_ and val.dtype != np.bool_:
            return val.view(cls) if val.ndim else np.array(val).view(cls)[()]
        if val.dtype.kind in "iub" and cls.kind in "iu":
            return val.astype(cls)
        raise SimError(f"a {val.dtype} value does not fit register {name} ({cls})")

    def _put(self, name: str, sel, val, mask=None) -> None:
        try:
            cls = self.cls[name]
        except KeyError:
            raise SimError(f"{name} is not a declared register") from None
        val = np.asarray(val)
        if val.dtype != cls:
            val = self._fit(val, cls, name)
        if sel is None and mask is None:
            if val.ndim == 0:
                val = np.full(self.N, val, cls)
            elif not val.flags.owndata or not val.flags.writeable:
                val = val.copy()
            self.R[name] = val
            return
        arr = self.R.get(name)
        if arr is None:
            arr = self.R[name] = np.zeros(self.N, cls)
        if sel is None:
            np.copyto(arr, val, where=mask)
        elif mask is None:
            arr[sel] = val
        else:
            arr[sel[mask]] = val[mask] if val.ndim else val

    def _get(self, operand: str, dt: np.dtype):
        """A function of the selected threads giving the operand's value as dtype `dt`."""
        dt = np.dtype(dt)
        if operand in self.cls:
            cls = self.cls[operand]

            def register(sel, name=operand):
                arr = self.R.get(name)
                if arr is None:
                    raise SimError(f"{name} is read before it is written")
                if cls != dt:
                    if cls.itemsize == dt.itemsize and np.bool_ not in (cls, dt):
                        arr = arr.view(dt)
                    elif cls.kind in "iu" and dt.kind in "iu":
                        arr = arr.astype(dt)
                    else:
                        raise SimError(f"{name} ({cls}) is used as {dt}")
                return arr if sel is None else arr[sel]
            return register
        if operand in ("%tid.x", "%ctaid.x"):
            which = "tid" if operand == "%tid.x" else "ctaid"

            def special(sel):
                values = getattr(self, which)
                return (values if sel is None else values[sel]).astype(dt)
            return special
        const = self._constant(operand, dt)
        return lambda sel: const

    def _constant(self, operand: str, dt: np.dtype):
        fixed = {"%ntid.x": self.block, "%nctaid.x": self.grid, "%tid.y": 0, "%tid.z": 0, "%ctaid.y": 0,
                 "%ctaid.z": 0, "%ntid.y": 1, "%ntid.z": 1, "%nctaid.y": 1, "%nctaid.z": 1}
        if operand in fixed:
            value = fixed[operand]
        elif operand in self.symbols:
            value = self.symbols[operand]
        elif operand.startswith(("0f", "0F")) and len(operand) == 10:
            value = np.array(int(operand[2:], 16), np.uint32).view(np.float32)[()]
        elif operand.startswith(("0d", "0D")) and len(operand) == 18:
            value = np.array(int(operand[2:], 16), np.uint64).view(np.float64)[()]
        else:
            try:
                value = int(operand, 0)
            except ValueError:
                try:
                    value = float(operand)
                except ValueError:
                    raise SimError(f"unknown operand {operand!r}") from None
        if dt.kind == "f":
            return dt.type(value)
        if dt == np.bool_:
            return np.bool_(value)
        if isinstance(value, (float, np.floating)):
            raise SimError(f"float literal {operand} where a .{dt} is expected")
        return np.array(int(value) & ((1 << (8 * dt.itemsize)) - 1), f"u{dt.itemsize}").astype(dt)[()]

    def _address(self, operand: str):
        """A function giving the int64 address of a memory operand: [reg], [reg+k], [symbol+k]."""
        inner = operand.strip()[1:-1].strip()
        base, sign, offset = inner.partition("+")
        k = int(offset, 0) if sign else 0
        base = base.strip()
        if base in self.cls:
            reg = self._get(base, self.cls[base])
            return lambda sel: reg(sel).astype(np.int64) + k
        if base in self.symbols:
            const = np.int64(self.symbols[base] + k)
            return lambda sel: np.full(self.N if sel is None else len(sel), const)
        raise SimError(f"unknown address base in {operand}")

    @staticmethod
    def _vector(operand: str) -> list[str]:
        operand = operand.strip()
        return [x.strip() for x in operand[1:-1].split(",")] if operand.startswith("{") else [operand]

    # ---- instructions ----------------------------------------------------------------------

    def _compile(self, ins: Instr):
        from . import ops
        kind, body, target = ops.build(self, ins)
        guard = None
        if ins.guard is not None:
            pred = self._get(ins.guard[0], np.bool_)
            guard = (lambda sel: ~pred(sel)) if ins.guard[1] else pred
        if target is not None and target not in self.m.labels:
            raise SimError(f"line {ins.line}: unknown label {target}")
        return kind, body, guard, self.m.labels.get(target), ins

    def _run_slice(self, max_steps: int = 200_000_000) -> None:
        N, program, end = self.N, self.program, len(self.program)
        pc = np.zeros(N, np.int64)
        live = np.ones(N, np.bool_)
        at_block = np.zeros(N, np.bool_)   # waiting at bar.sync
        at_warp = np.zeros(N, np.bool_)    # waiting at bar.warp.sync
        together, cur, sel = True, 0, None  # every live thread at instruction `cur` (sel: who is live)
        steps = 0
        dead, dropped = self._dead_after, 0
        with np.errstate(all="ignore"):
            while True:
                steps += 1
                if steps > max_steps:
                    raise SimError("the kernel did not finish")
                if together:
                    if cur >= end:
                        return
                    while dropped < len(dead) and dead[dropped][0] < cur:
                        self.R.pop(dead[dropped][1], None)
                        dropped += 1
                    kind, body, guard, target, ins = program[cur]
                    count = N if sel is None else len(sel)
                    self.stats[ins.op] += count
                    if kind == PLAIN:
                        body(sel, None if guard is None else guard(sel))
                        cur += 1
                    elif kind == BARRIER:
                        self.block_epoch += 1
                        cur += 1
                    elif kind == WARP_BARRIER:
                        self.warp_epoch += 1
                        cur += 1
                    elif guard is None:
                        if kind == RETURN:
                            return
                        cur = target
                    else:
                        taken = guard(sel)
                        if taken.all():
                            if kind == RETURN:
                                return
                            cur = target
                        elif not taken.any():
                            cur += 1
                        else:  # the threads part ways
                            threads = np.arange(N) if sel is None else sel
                            pc[threads] = cur + 1
                            if kind == RETURN:
                                live[threads[taken]] = False
                            else:
                                pc[threads[taken]] = target
                            together = False
                    continue

                runnable = live & ~at_block & ~at_warp
                if not runnable.any():
                    if not live.any():
                        return
                    self._release(pc, live, at_block, at_warp)
                    continue
                cur = int(pc[runnable].min())
                if cur >= end:
                    live[runnable & (pc >= end)] = False
                    continue
                idx = np.flatnonzero(runnable & (pc == cur))
                kind, body, guard, target, ins = program[cur]
                self.stats[ins.op] += len(idx)
                if kind == PLAIN:
                    body(idx, None if guard is None else guard(idx))
                    pc[idx] = cur + 1
                elif kind == BARRIER:
                    at_block[idx] = True
                elif kind == WARP_BARRIER:
                    at_warp[idx] = True
                else:
                    taken = np.ones(len(idx), np.bool_) if guard is None else guard(idx)
                    pc[idx] = cur + 1
                    if kind == RETURN:
                        live[idx[taken]] = False
                    else:
                        pc[idx[taken]] = target
                if not (at_block.any() or at_warp.any()):
                    where = pc[live]
                    if where.size == 0:
                        return
                    if where.min() == where.max():  # they have met again
                        together, cur = True, int(where[0])
                        sel = None if live.all() else np.flatnonzero(live)

    def _release(self, pc, live, at_block, at_warp) -> None:
        """No thread can run: let through the warps, else the blocks, whose live threads all wait."""
        if at_warp.any():
            waiting = np.bincount(self.warp[at_warp], minlength=int(self.warp[-1]) + 1)
            alive = np.bincount(self.warp[live], minlength=int(self.warp[-1]) + 1)
            go = at_warp & (waiting == alive)[self.warp]
            if go.any():
                pc[go] += 1
                self.warp_epoch[go] += 1
                at_warp[go] = False
                return
        if at_block.any():
            waiting = np.bincount(self.blk[at_block], minlength=self.grid)
            alive = np.bincount(self.blk[live], minlength=self.grid)
            go = at_block & (waiting == alive)[self.blk]
            if go.any():
                pc[go] += 1
                self.block_epoch[go] += 1
                at_block[go] = False
                return
        raise SimError("deadlock: threads wait at a barrier that the rest of their block or warp never reaches")


def run(ptx: str, grid: int, block: int, buffers: dict[str, np.ndarray], smem_bytes: int = 0,
        sanitize: bool = True) -> Machine:
    """Run one kernel module on `buffers` (name -> array, changed in place). Like a launch, the
    buffers are positional: the entry's first parameter is the first buffer."""
    machine = Machine(ptx, grid, block, buffers, smem_bytes, sanitize)
    machine.run()
    machine.read_back()
    return machine
