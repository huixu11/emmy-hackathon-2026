"""What each PTX instruction does to the machine: `build` turns one instruction into a function
of (the threads executing it, the guard's mask over them)."""

from __future__ import annotations

import numpy as np

from .machine import BARRIER, BRANCH, GLOBAL_BASE, PLAIN, RETURN, WARP_BARRIER, _POISON, _dtype
from .parse import Instr, SimError

_ROUNDING = {"rn", "rz", "rm", "rp", "rni", "rzi", "rmi", "rpi", "ftz", "sat", "approx", "NaN", "xorsign"}
_INT_BINARY = {"add", "sub", "mul", "and", "or", "xor", "min", "max", "div", "rem", "shl", "shr"}
_FLOAT_UNARY = {"neg", "abs", "sqrt", "rcp", "rsqrt", "ex2", "lg2", "sin", "cos"}


def _uint(dt: np.dtype) -> np.dtype:
    return np.dtype(f"u{dt.itemsize}")


def _bits(x, dt: np.dtype):
    """x reinterpreted as the unsigned integer of its width."""
    x = np.asarray(x, dt)
    return x.view(_uint(dt)) if x.ndim else np.array(x).view(_uint(dt))[()]


def fmax(a, b):
    """C's fmax, which is what PTX max computes: a NaN gives the other operand, -0 is below +0."""
    r = np.where((a > b) | np.isnan(b), a, b)
    return np.where((a == 0) & (b == 0), np.where(np.signbit(a), b, a), r)


def fmin(a, b):
    r = np.where((a < b) | np.isnan(b), a, b)
    return np.where((a == 0) & (b == 0), np.where(np.signbit(a), a, b), r)


def _shift(op: str, a, n, dt: np.dtype):
    width = 8 * dt.itemsize
    n = np.minimum(np.asarray(n).astype(np.uint64), width).astype(np.uint64)
    big = n >= width
    n = np.where(big, 0, n).astype(_uint(dt))
    if op == "shl":
        return np.where(big, 0, _bits(a, dt) << n).astype(_uint(dt))
    if dt.kind == "i":
        a = np.asarray(a, dt)
        return np.where(big, a >> (width - 1), a >> n.astype(dt)).astype(dt)
    return np.where(big, 0, _bits(a, dt) >> n).astype(_uint(dt))


def _int_binary(op: str, mode: str, a, b, dt: np.dtype):
    if op in ("shl", "shr"):
        return _shift(op, a, b, dt)
    a, b = np.asarray(a, dt), np.asarray(b, dt)
    if op == "add":
        return a + b
    if op == "sub":
        return a - b
    if op == "and":
        return a & b
    if op == "or":
        return a | b
    if op == "xor":
        return a ^ b
    if op == "min":
        return np.minimum(a, b)
    if op == "max":
        return np.maximum(a, b)
    wide = np.int64 if dt.kind == "i" or dt.itemsize < 8 else np.uint64
    if op == "mul":
        if mode == "lo":
            return a * b
        if mode == "hi" and dt.itemsize == 4:
            return ((a.astype(wide) * b.astype(wide)) >> 32).astype(dt)
        if mode == "wide" and dt.itemsize == 4:
            return (a.astype(np.int64) * b.astype(np.int64)).astype(np.int64 if dt.kind == "i" else np.uint64)
        raise SimError(f"mul.{mode} on .{dt} is not supported")
    # div and rem truncate toward zero; a zero divisor is undefined on a GPU and gives 0 here
    safe = np.where(b == 0, 1, b)
    if dt.kind == "i":
        q = (np.abs(a.astype(np.int64)) // np.abs(safe.astype(np.int64))) * np.sign(a.astype(np.int64)) * np.sign(safe.astype(np.int64))
        q = q.astype(dt)
    else:
        q = a // safe
    q = np.where(b == 0, 0, q).astype(dt)
    return q if op == "div" else (a - q * b).astype(dt)


def _float_unary(op: str, mods: set[str], x, dt: np.dtype):
    x = np.asarray(x, dt)
    if op == "neg":
        return -x
    if op == "abs":
        return np.abs(x)
    if op == "sqrt":
        return np.sqrt(x)
    if op == "rcp":
        return (dt.type(1) / x).astype(dt)
    wide = x.astype(np.float64)
    if "ftz" in mods:  # a subnormal input counts as zero
        wide = np.where(np.abs(wide) < np.finfo(dt).tiny, np.copysign(0.0, wide), wide)
    out = {"rsqrt": lambda v: 1.0 / np.sqrt(v), "ex2": np.exp2, "lg2": np.log2, "sin": np.sin, "cos": np.cos}[op](wide).astype(dt)
    if "ftz" in mods:
        out = np.where(np.abs(out) < np.finfo(dt).tiny, np.copysign(dt.type(0), out), out)
    return out


def _fma(a, b, c, dt: np.dtype):
    wide = np.float64 if dt == np.float32 else np.longdouble
    return (np.asarray(a, dt).astype(wide) * np.asarray(b, dt).astype(wide) + np.asarray(c, dt).astype(wide)).astype(dt)


def _compare(cmp: str, a, b, dt: np.dtype):
    if dt.kind == "f":
        unordered = np.isnan(a) | np.isnan(b)
        if cmp == "num":
            return ~unordered
        if cmp == "nan":
            return unordered
        if cmp in ("equ", "neu", "ltu", "leu", "gtu", "geu"):
            return unordered | _compare(cmp[:2], a, b, dt)
        if cmp == "ne":
            return ~unordered & (a != b)
    elif cmp in ("lo", "ls", "hi", "hs"):
        a, b, cmp = _bits(a, dt), _bits(b, dt), {"lo": "lt", "ls": "le", "hi": "gt", "hs": "ge"}[cmp]
    table = {"eq": np.equal, "ne": np.not_equal, "lt": np.less, "le": np.less_equal, "gt": np.greater, "ge": np.greater_equal}
    if cmp not in table:
        raise SimError(f"unknown comparison {cmp}")
    return table[cmp](a, b)


def _round_to_int(x, mode: str):
    return {"rni": np.rint, "rzi": np.trunc, "rmi": np.floor, "rpi": np.ceil}.get(mode, np.trunc)(x)


def bf16_bits(x) -> np.ndarray:
    """float32 -> bfloat16 bits, round to nearest even."""
    bits = _bits(x, np.dtype(np.float32)).astype(np.uint64)
    out = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    return np.where(np.isnan(x), ((bits >> 16) | 0x40).astype(np.uint16), out)


def _from_half(bits, kind: str):
    bits = np.asarray(bits, np.uint16)
    if kind == "bf16":
        return (bits.astype(np.uint32) << 16).view(np.float32)
    return bits.view(np.float16).astype(np.float32)


def _to_half(x, kind: str):
    x = np.asarray(x, np.float32)
    return bf16_bits(x) if kind == "bf16" else x.astype(np.float16).view(np.uint16)


def _convert(mods: list[str], dst: str, src: str, x):
    """cvt.<mods>.<dst>.<src>."""
    mode = next((m for m in mods if m in ("rni", "rzi", "rmi", "rpi")), None)
    if src in ("f16", "bf16"):
        x, src = _from_half(x, src), "f32"
    if dst in ("f16", "bf16"):
        if src not in ("f32", "f64"):
            raise SimError(f"cvt to {dst} from {src} is not supported")
        return _to_half(np.asarray(x).astype(np.float32), dst)
    sd, dd = _dtype(src), _dtype(dst)
    x = np.asarray(x, sd)
    if sd.kind == "f" and dd.kind == "f":
        return _round_to_int(x, mode).astype(dd) if mode else x.astype(dd)
    if sd.kind == "f":  # to an integer: saturating, NaN gives 0
        r = _round_to_int(x.astype(np.float64), mode)
        info = np.iinfo(dd)
        out = np.clip(r, float(info.min), float(info.max))
        out = np.where(np.isnan(r), 0, out)
        top = out >= float(2 ** (8 * dd.itemsize - (dd.kind == "i")))
        return np.where(top, info.max, np.where(top, 0, out).astype(dd)).astype(dd)
    return x.astype(dd)  # from an integer: C's conversion


def build(m, ins: Instr):
    """(kind, body, branch target) for one instruction on machine `m`."""
    parts = ins.op.split(".")
    op, a = parts[0], ins.args
    put, get = m._put, m._get

    def unsupported():
        return SimError(f"line {ins.line}: unsupported instruction {ins.op} {', '.join(ins.args)}")

    if parts[-1] == "pred" and op in ("and", "or", "xor", "not"):
        return PLAIN, _predicate_logic(m, ins, parts), None

    # ---- control -------------------------------------------------------------------------
    if op == "bra":
        return BRANCH, None, a[0]
    if op in ("ret", "exit"):
        return RETURN, None, None
    if op == "bar":
        if parts[1] == "warp":
            return WARP_BARRIER, None, None
        if len(a) > 1 and int(a[1], 0) != m.block:
            raise SimError(f"line {ins.line}: a barrier for part of the block is not supported")
        if ins.guard is not None:
            raise unsupported()
        return BARRIER, None, None
    if op in ("griddepcontrol", "membar", "prefetch", "prefetchu", "nop", "trap", "brkpt", "pmevent"):
        return PLAIN, lambda sel, mask: None, None

    # ---- moves, selects, compares --------------------------------------------------------
    if op == "mov":
        dt = _dtype(parts[1])
        dsts, srcs = m._vector(a[0]), m._vector(a[1])
        if len(dsts) == 1 and len(srcs) == 1:
            src = get(a[1], dt)
            return PLAIN, lambda sel, mask: put(a[0], sel, np.array(src(sel), dt), mask), None
        n = max(len(dsts), len(srcs))
        part = np.dtype(f"u{dt.itemsize // n}")
        if len(srcs) > 1:  # pack: the first source is the low part
            gets = [get(s, part) for s in srcs]

            def pack(sel, mask):
                whole = np.zeros(m.N if sel is None else len(sel), _uint(dt))
                for i, g in enumerate(gets):
                    whole |= g(sel).astype(_uint(dt)) << np.array(8 * part.itemsize * i, _uint(dt))
                put(a[0], sel, whole, mask)
            return PLAIN, pack, None
        src = get(a[1], _uint(dt))

        def unpack(sel, mask):
            whole = np.asarray(src(sel))
            for i, d in enumerate(dsts):
                put(d, sel, (whole >> np.array(8 * part.itemsize * i, whole.dtype)).astype(part), mask)
        return PLAIN, unpack, None
    if op == "selp":
        dt = _dtype(parts[1])
        x, y, p = get(a[1], dt), get(a[2], dt), get(a[3], np.bool_)
        return PLAIN, lambda sel, mask: put(a[0], sel, np.where(p(sel), x(sel), y(sel)).astype(dt), mask), None
    if op in ("setp", "set"):
        cmp = parts[1]
        combine = parts[2] if parts[2] in ("and", "or", "xor") else None
        types = parts[3:] if combine else parts[2:]
        dt = _dtype(types[-1])
        x, y = get(a[1], dt), get(a[2], dt)
        extra = get(a[3], np.bool_) if combine else None

        def compare(sel, mask):
            r = _compare(cmp, x(sel), y(sel), dt)
            if combine:
                r = {"and": np.logical_and, "or": np.logical_or, "xor": np.logical_xor}[combine](r, extra(sel))
            if op == "set":  # all ones in an integer, 1.0 in a float
                out = _dtype(types[0])
                r = np.where(r, out.type(1) if out.kind == "f" else out.type(-1 if out.kind == "i" else np.iinfo(out).max), out.type(0))
            put(a[0], sel, r, mask)
        return PLAIN, compare, None
    if op == "testp":
        dt = _dtype(parts[2])
        x = get(a[1], dt)
        tiny = np.finfo(dt).tiny
        test = {"finite": np.isfinite, "infinite": np.isinf, "number": lambda v: ~np.isnan(v), "notanumber": np.isnan,
                "normal": lambda v: np.isfinite(v) & (np.abs(v) >= tiny),
                "subnormal": lambda v: (v != 0) & (np.abs(v) < tiny)}[parts[1]]
        return PLAIN, lambda sel, mask: put(a[0], sel, test(x(sel)), mask), None

    # ---- conversions ---------------------------------------------------------------------
    if op == "cvta":
        src = get(a[1], np.uint64)
        return PLAIN, lambda sel, mask: put(a[0], sel, np.array(src(sel), np.uint64), mask), None
    if op == "cvt":
        mods = [p for p in parts[1:] if p in _ROUNDING]
        types = [p for p in parts[1:] if p not in _ROUNDING]
        dst, src = types
        if dst in ("f16x2", "bf16x2"):  # two f32 into one register: the first in the high half
            hi, lo = get(a[1], np.float32), get(a[2], np.float32)
            kind = dst[:-2]
            return PLAIN, lambda sel, mask: put(
                a[0], sel, (_to_half(hi(sel), kind).astype(np.uint32) << 16) | _to_half(lo(sel), kind), mask), None
        x = get(a[1], np.uint16 if src in ("f16", "bf16") else _dtype(src))
        return PLAIN, lambda sel, mask: put(a[0], sel, _convert(mods, dst, src, x(sel)), mask), None

    # ---- memory --------------------------------------------------------------------------
    if op == "ld" and parts[1] == "param":
        position = m.m.params.index(a[1].strip()[1:-1])
        base = np.uint64(GLOBAL_BASE + list(m.base.values())[position])
        return PLAIN, lambda sel, mask: put(a[0], sel, base, mask), None
    if op in ("ld", "st", "red", "atom"):
        return PLAIN, _memory(m, ins, parts), None
    if op == "cp":
        if parts[1] != "async":
            raise unsupported()
        if parts[2] == "commit_group":
            def commit(sel, mask):
                m.commits[m._threads(sel)] += 1
            return PLAIN, commit, None
        if parts[2] == "wait_group":
            keep = int(a[0], 0)

            def wait(sel, mask):
                t = m._threads(sel)
                m.landed[t] = np.maximum(m.landed[t], m.commits[t] - keep)
            return PLAIN, wait, None
        if parts[2] == "wait_all":
            def wait_all(sel, mask):
                t = m._threads(sel)
                m.landed[t] = m.commits[t] + 1
            return PLAIN, wait_all, None
        dst, src, size = m._address(a[0]), m._address(a[1]), int(a[2], 0)

        def copy(sel, mask):
            d, s = dst(sel), src(sel)
            t = m._threads(sel)
            if mask is not None:
                d, s, t = d[mask], s[mask], t[mask]
            if not t.size:
                return
            flat = m._shared_offsets(d, size, t, ins)
            off = m._global_offsets(s, size, ins)
            m._note_shared_write(flat, size, t, ins, group=m.commits[t])
            m.S[(flat[:, None] + np.arange(size))] = m.G[(off[:, None] + np.arange(size))]
            if (m.S[(flat[:, None] + np.arange(size))] != m.G[(off[:, None] + np.arange(size))]).any():
                raise SimError(f"line {ins.line}: {ins.op}: threads copy different values to the same shared bytes at once")
        return PLAIN, copy, None

    # ---- warps ---------------------------------------------------------------------------
    if op == "activemask":
        return PLAIN, lambda sel, mask: put(a[0], sel, _activemask(m, sel), mask), None
    if op == "shfl":
        return PLAIN, _shuffle(m, ins, parts), None
    if op in ("ldmatrix", "mma"):
        from . import tensor
        return PLAIN, (tensor.ldmatrix if op == "ldmatrix" else tensor.mma)(m, ins, parts), None

    # ---- arithmetic ----------------------------------------------------------------------
    mods = {p for p in parts[1:-1]}
    dt = _dtype(parts[-1])
    if dt.kind == "f":
        if op in ("add", "sub", "mul", "div", "min", "max", "copysign"):
            x, y = get(a[1], dt), get(a[2], dt)
            if op in ("min", "max"):
                pick = fmax if op == "max" else fmin
                if "NaN" in mods:
                    f = lambda u, v: np.where(np.isnan(u) | np.isnan(v), dt.type(np.nan), pick(u, v))  # noqa: E731
                else:
                    f = pick
            elif op == "copysign":  # the sign of the first operand on the value of the second
                f = lambda u, v: np.copysign(v, u)  # noqa: E731
            else:
                f = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide}[op]
            return PLAIN, lambda sel, mask: put(a[0], sel, np.asarray(f(x(sel), y(sel)), dt), mask), None
        if op in ("fma", "mad"):
            x, y, z = get(a[1], dt), get(a[2], dt), get(a[3], dt)
            return PLAIN, lambda sel, mask: put(a[0], sel, _fma(x(sel), y(sel), z(sel), dt), mask), None
        if op in _FLOAT_UNARY:
            x = get(a[1], dt)
            return PLAIN, lambda sel, mask: put(a[0], sel, _float_unary(op, mods, x(sel), dt), mask), None
        raise unsupported()
    if op in _INT_BINARY:
        mode = parts[1] if op == "mul" else ""
        x, y = get(a[1], dt), get(a[2], dt if op not in ("shl", "shr") else np.uint32)
        return PLAIN, lambda sel, mask: put(a[0], sel, _int_binary(op, mode, x(sel), y(sel), dt), mask), None
    if op == "mad" and parts[1] == "lo":
        x, y, z = get(a[1], dt), get(a[2], dt), get(a[3], dt)
        return PLAIN, lambda sel, mask: put(a[0], sel, np.asarray(x(sel) * y(sel) + z(sel), dt), mask), None
    if op in ("neg", "abs", "not"):
        x = get(a[1], dt)
        f = {"neg": np.negative, "abs": np.abs, "not": np.invert}[op]
        return PLAIN, lambda sel, mask: put(a[0], sel, np.asarray(f(x(sel)), dt), mask), None
    if op == "shf":  # funnel shift of the pair (b:a) by c
        x, y, c = get(a[1], np.uint32), get(a[2], np.uint32), get(a[3], np.uint32)
        left, clamp = parts[1] == "l", parts[2] == "clamp"

        def funnel(sel, mask):
            n = np.minimum(c(sel), 32) if clamp else c(sel) & 31
            pair = (np.asarray(y(sel)).astype(np.uint64) << np.uint64(32)) | np.asarray(x(sel)).astype(np.uint64)
            out = (pair << n.astype(np.uint64)) >> np.uint64(32) if left else pair >> n.astype(np.uint64)
            put(a[0], sel, out.astype(np.uint32), mask)
        return PLAIN, funnel, None
    if op == "lop3":
        x, y, z, lut = get(a[1], np.uint32), get(a[2], np.uint32), get(a[3], np.uint32), int(a[4], 0)

        def lop3(sel, mask):
            u, v, w = x(sel), y(sel), z(sel)
            out = np.zeros(np.broadcast(u, v, w).shape, np.uint32)
            for i in range(8):
                if lut >> i & 1:
                    out |= (u if i & 4 else ~u) & (v if i & 2 else ~v) & (w if i & 1 else ~w)
            put(a[0], sel, out, mask)
        return PLAIN, lop3, None
    if op == "bfe":
        x, pos, length = get(a[1], _uint(dt)), get(a[2], np.uint32), get(a[3], np.uint32)
        width = 8 * dt.itemsize

        def extract(sel, mask):
            p, n = np.asarray(pos(sel)) & 0xFF, np.asarray(length(sel)) & 0xFF
            field = _shift("shr", x(sel), p, _uint(dt))
            keep = np.where(n >= width, np.iinfo(_uint(dt)).max, (np.uint64(1) << np.minimum(n, width - 1).astype(np.uint64)) - np.uint64(1)).astype(_uint(dt))
            out = field & keep
            if dt.kind == "i":
                sign = (out >> np.maximum(n, 1).astype(_uint(dt)) - np.array(1, _uint(dt))) & np.array(1, _uint(dt))
                out = np.where((sign == 1) & (n < width), out | ~keep, out)
            put(a[0], sel, out, mask)
        return PLAIN, extract, None
    if op in ("popc", "clz"):
        x = get(a[1], _uint(dt))
        width = 8 * dt.itemsize

        def count(sel, mask):
            v = np.asarray(x(sel)).astype(np.uint64)
            ones = np.zeros(v.shape, np.uint32)
            lead = np.full(v.shape, width, np.uint32)
            for i in range(width):
                bit = (v >> np.uint64(i)) & np.uint64(1)
                ones += bit.astype(np.uint32)
                lead = np.where(bit == 1, width - 1 - i, lead)
            put(a[0], sel, ones if op == "popc" else lead, mask)
        return PLAIN, count, None
    raise unsupported()


def _predicate_logic(m, ins: Instr, parts):
    """and.pred / or.pred / xor.pred / not.pred."""
    a = ins.args
    x = m._get(a[1], np.bool_)
    if parts[0] == "not":
        return lambda sel, mask: m._put(a[0], sel, ~x(sel), mask)
    y = m._get(a[2], np.bool_)
    f = {"and": np.logical_and, "or": np.logical_or, "xor": np.logical_xor}[parts[0]]
    return lambda sel, mask: m._put(a[0], sel, f(x(sel), y(sel)), mask)


def _memory(m, ins: Instr, parts):
    """ld / st / red / atom on global or shared memory, scalars and .v2/.v4 vectors."""
    op, a = parts[0], ins.args
    space = "shared" if "shared" in parts else "global"
    if space == "global" and "global" not in parts:
        raise SimError(f"line {ins.line}: {ins.op}: only .global and .shared memory are supported")
    width = next((int(p[1:]) for p in parts if p in ("v2", "v4")), 1)
    kind = parts[-1]
    dt = np.dtype(np.uint16) if kind in ("f16", "bf16") else _dtype(kind)
    size = dt.itemsize
    readonly = "nc" in parts
    addr_op, value_op = (a[1], a[0]) if op == "ld" else (a[0], a[1])
    address = m._address(addr_op)
    names = m._vector(value_op)
    if len(names) != width:
        raise SimError(f"line {ins.line}: {ins.op} with {len(names)} values")
    view = (m.Gv if space == "global" else m.Sv)[size]
    shift = size.bit_length() - 1
    unsigned = _uint(dt)

    def offsets(sel, mask):
        addr = address(sel)
        t = m._threads(sel) if (mask is not None or space == "shared") else None
        if mask is not None:
            addr, t = addr[mask], t[mask]
        if space == "global":
            return m._global_offsets(addr, size * width, ins), t
        return m._shared_offsets(addr, size * width, t, ins), t

    if op == "ld":
        def load(sel, mask):
            off, t = offsets(sel, mask)
            if not off.size:
                return
            if space == "shared":
                m._check_shared_read(off, size * width, t, ins)
            elif readonly and m.gdirty[off].any():
                raise SimError(f"line {ins.line}: {ins.op} of memory this kernel has written")
            m.stats[f"bytes.{space}.load"] += off.size * size * width
            for i, name in enumerate(names):
                val = view[(off >> shift) + i].view(dt)
                if mask is None:
                    m._put(name, sel, val)
                else:  # only the threads the guard lets through load
                    m._put(name, t, val)
        return load

    values = [m._get(n, dt) for n in names]

    def store(sel, mask):
        off, t = offsets(sel, mask)
        if not off.size:
            return
        if space == "shared":
            m._note_shared_write(off, size * width, t, ins)
        else:
            m.gdirty[(off[:, None] + np.arange(size * width)).ravel()] = True
        for i, value in enumerate(values):
            val = np.asarray(value(sel))
            if val.ndim == 0:
                val = np.full(m.N if sel is None else len(sel), val)
            if mask is not None:
                val = val[mask]
            val = val.view(unsigned) if val.dtype != unsigned else val
            where = (off >> shift) + i
            if op == "st":
                view[where] = val
                if space == "shared" and (view[where] != val).any():
                    raise SimError(f"line {ins.line}: {ins.op}: threads store different values to the same shared bytes at once")
            elif parts[-2] == "add" or "add" in parts:  # red.add / atom.add: the old value is not returned
                if dt.kind == "f":
                    np.add.at(view.view(dt), where, val.view(dt))
                else:
                    np.add.at(view, where, val)
            else:
                raise SimError(f"line {ins.line}: unsupported atomic {ins.op}")
    if op == "atom":
        raise SimError(f"line {ins.line}: atom (which returns the old value) is not supported")
    return store


def _activemask(m, sel) -> np.ndarray:
    """The lanes of each thread's warp that are executing this instruction."""
    threads = m._threads(sel)
    bits = np.zeros(int(m.warp[-1]) + 1, np.uint64)
    np.bitwise_or.at(bits, m.warp[threads], np.uint64(1) << m.lane[threads].astype(np.uint64))
    return bits[m.warp[threads]].astype(np.uint32)


def _shuffle(m, ins: Instr, parts):
    mode, a = parts[2], ins.args
    dt = _dtype(parts[3])
    dsts = [d.strip() for d in a[0].split("|")]
    src, bval, cval = m._get(a[1], dt), m._get(a[2], np.uint32), m._get(a[3], np.uint32)

    def shuffle(sel, mask):
        threads = m._threads(sel)
        lane = m.lane[threads]
        b = np.asarray(bval(sel)).astype(np.int64) & 0x1F
        c = np.asarray(cval(sel)).astype(np.int64)
        segment = (c >> 8) & 0x1F
        top = (lane & segment) | (c & 0x1F & ~segment)
        low = lane & segment
        if mode == "up":
            j, ok = lane - b, lane - b >= top
        elif mode == "down":
            j, ok = lane + b, lane + b <= top
        elif mode == "bfly":
            j, ok = lane ^ b, (lane ^ b) <= top
        elif mode == "idx":
            j = low | (b & ~segment)
            ok = j <= top
        else:
            raise SimError(f"line {ins.line}: unknown shuffle {mode}")
        j = np.where(ok, j, lane)
        partner = threads - lane + j
        executing = np.zeros(m.N + 32, np.bool_)
        executing[threads] = True
        present = (partner < m.N) & executing[np.minimum(partner, m.N + 31)] & (m.blk[np.minimum(partner, m.N - 1)] == m.blk[threads])
        whole = m.R.get(a[1])
        if whole is None:
            raise SimError(f"{a[1]} is read before it is written")
        got = whole.view(dt)[np.where(present, partner, threads)] if whole.dtype != dt else whole[np.where(present, partner, threads)]
        if not present.all():  # a lane that is not there: no GPU defines what it returns
            m.warnings["a shuffle read a lane that was not executing it"] += int((~present).sum())
            poison = np.array(_POISON[dt.itemsize], f"u{dt.itemsize}").view(dt)[()]
            got = np.where(present, got, poison)
        m._put(dsts[0], sel, got.astype(dt), mask)
        if len(dsts) > 1:
            m._put(dsts[1], sel, ok, mask)
    return shuffle
