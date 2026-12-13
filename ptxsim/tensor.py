"""ldmatrix and mma.sync: the lane maps of the m16n8k16 fragments.

A thread is lane l of its warp: group g = l / 4, t = l % 4.

    A (16 x 16)  register i holds row g + 8 (i % 2), columns 2t + 8 (i / 2) and the next one
    B (16 x 8)   register i holds rows 2t + 8i and the next one of column g
    C (16 x 8)   register i holds row g + 8 (i / 2), column 2t + i % 2

Each 32-bit register of A and B packs two 16-bit values, the first in its low half.
"""

from __future__ import annotations

import numpy as np

from .ops import _from_half
from .parse import Instr, SimError

_LANE = np.arange(32)
_G, _T = _LANE >> 2, _LANE & 3


def _whole_warps(m, sel, ins: Instr) -> tuple[np.ndarray, int]:
    threads = m._threads(sel)
    if len(threads) % 32 or (m.lane[threads].reshape(-1, 32) != _LANE).any():
        raise SimError(f"line {ins.line}: {ins.op.split('.')[0]} needs every lane of its warp")
    return threads, len(threads) // 32


def _per_warp(value, warps: int) -> np.ndarray:
    return np.broadcast_to(np.asarray(value), (warps * 32,)).reshape(warps, 32)


def mma(m, ins: Instr, parts):
    if parts[3] != "m16n8k16" or parts[4:6] != ["row", "col"]:
        raise SimError(f"line {ins.line}: unsupported {ins.op}")
    kind_a, kind_b = parts[7], parts[8]
    if parts[6] != "f32" or parts[9] != "f32" or {kind_a, kind_b} - {"f16", "bf16"}:
        raise SimError(f"line {ins.line}: unsupported {ins.op}")
    d, a, b, c = (m._vector(x) for x in ins.args)
    get_a = [m._get(r, np.uint32) for r in a]
    get_b = [m._get(r, np.uint32) for r in b]
    get_c = [m._get(r, np.float32) for r in c]

    def run(sel, mask):
        _, warps = _whole_warps(m, sel, ins)
        A = np.zeros((warps, 16, 16), np.float64)
        B = np.zeros((warps, 16, 8), np.float64)
        C = np.zeros((warps, 16, 8), np.float64)
        for i, get in enumerate(get_a):
            bits = _per_warp(get(sel), warps)
            for half in (0, 1):
                A[:, _G + 8 * (i & 1), 2 * _T + 8 * (i >> 1) + half] = _from_half((bits >> (16 * half)) & 0xFFFF, kind_a)
        for i, get in enumerate(get_b):
            bits = _per_warp(get(sel), warps)
            for half in (0, 1):
                B[:, 2 * _T + 8 * i + half, _G] = _from_half((bits >> (16 * half)) & 0xFFFF, kind_b)
        for i, get in enumerate(get_c):
            C[:, _G + 8 * (i >> 1), 2 * _T + (i & 1)] = _per_warp(get(sel), warps)
        D = (A @ B + C).astype(np.float32)
        m.stats["mma.products"] += warps * 16 * 16 * 8
        for i, name in enumerate(d):
            m._put(name, sel, D[:, _G + 8 * (i >> 1), 2 * _T + (i & 1)].reshape(-1), mask)
    return run


def ldmatrix(m, ins: Instr, parts):
    """Lanes 8k .. 8k+7 give the addresses of the eight rows of matrix k; every lane gets two
    values of each matrix: (g, 2t) and (g, 2t + 1), or with .trans (2t, g) and (2t + 1, g)."""
    count = int(next(p for p in parts if p in ("x1", "x2", "x4"))[1:])
    trans = "trans" in parts
    if "shared" not in parts or parts[-1] != "b16" or "m8n8" not in parts:
        raise SimError(f"line {ins.line}: unsupported {ins.op}")
    dsts = m._vector(ins.args[0])
    address = m._address(ins.args[1])

    def run(sel, mask):
        threads, warps = _whole_warps(m, sel, ins)
        addr = address(sel).reshape(warps, 32)
        owners = threads.reshape(warps, 32)
        for k in range(count):
            rows = slice(8 * k, 8 * k + 8)
            flat = m._shared_offsets(addr[:, rows].ravel(), 16, owners[:, rows].ravel(), ins)
            m._check_shared_read(flat, 16, owners[:, rows].ravel(), ins)
            M = m.Sv[2][(flat >> 1)[:, None] + np.arange(8)].reshape(warps, 8, 8)
            lo, hi = (M[:, 2 * _T, _G], M[:, 2 * _T + 1, _G]) if trans else (M[:, _G, 2 * _T], M[:, _G, 2 * _T + 1])
            m._put(dsts[k], sel, (lo.astype(np.uint32) | (hi.astype(np.uint32) << 16)).reshape(-1), mask)
        m.stats["bytes.shared.load"] += warps * count * 128
    return run
