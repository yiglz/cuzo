"""The slot bounds of the mesh size field as a compiled gmsh size callback (the default form,
`GmshMesher(slot_form="numba")`). Imported when a mesh has slot bounds. Its compiled code is cached on disk
(`cache=True`); the Docker image compiles it at build.

*Same values:* `size_callback` performs, per slot, the operations of `gmsh_backend.slot_bound` (the exact skip,
then the value of the MathEval string) in the same order on the same constants (packed by `pack` from
`slot_bound(...).params`); fastmath is off, so LLVM neither reorders nor contracts the floating-point operations, and
`sqrt` is the correctly rounded IEEE square root, as `math.sqrt`. A bit-identity check of both forms on 537 analyses
confirms this.
*Why:* gmsh calls the size callback 50 000–90 000 times per mesh in 1D; through Python each call costs at least about
1 µs, and a remaining slot check about 5 µs (measured). Compiled and called by gmsh directly
(`gmshModelMeshSetSizeCallback` with a C function pointer, no Python per call), a check costs tens of nanoseconds.
*Layout of the data array:* data[0] = number of slots; slot i occupies W = 52 doubles from 1 + i·W: lin0, lin1, lin2,
big, kk, hm, fmin, g, bx0, by0, bx1, by1, then for each of the 4 edges px, py, ex, ey, ell, bb, lp, sl, gg, sg.
"""

import math

import numpy as np
from numba import carray, cfunc, types

W = 52
_SIG = types.float64(types.int32, types.int32, types.float64, types.float64, types.float64, types.float64, types.voidptr)


def pack(params: list[tuple]) -> np.ndarray:
    """The data array of `size_callback` from the `params` of each slot's `slot_bound`."""
    out = np.zeros(1 + W * len(params))
    out[0] = len(params)
    for i, (lin, big, kk, hm, fmin, g, box, edges, signs) in enumerate(params):
        row = [*lin, big, kk, hm, fmin, g, *box]
        for e, sg in zip(edges, signs):
            row += [*e, sg]
        out[1 + W * i:1 + W * (i + 1)] = row
    return out


@cfunc(_SIG, cache=True)
def size_callback(dim, tag, x, y, z, lc, data):
    head = carray(data, 1, dtype=np.float64)
    n = int(head[0])
    d = carray(data, 1 + W * n, dtype=np.float64)
    for i in range(n):
        o = 1 + W * i
        lin0, lin1, lin2, big, kk, hm, fmin, g = d[o], d[o + 1], d[o + 2], d[o + 3], d[o + 4], d[o + 5], d[o + 6], d[o + 7]
        bx0, by0, bx1, by1 = d[o + 8], d[o + 9], d[o + 10], d[o + 11]
        # inside: the expression's first operand, as `slot_bound.inside`
        outside = 0.0
        for e in range(4):
            q = o + 12 + 10 * e
            cr = ((x - d[q]) * d[q + 3]) - ((y - d[q + 1]) * d[q + 2])
            t = d[q + 9] * cr
            v = t if t > 0 else 0.0
            outside = outside + v if outside != 0 else v
        inside = (lin0 * x + lin1 * y + lin2) + big * outside
        # the exact skip of `slot_bound.bound`
        dx = max(bx0 - x, 0.0, x - bx1)
        dy = max(by0 - y, 0.0, y - by1)
        if kk * min(hm, min(inside, (fmin + g * math.sqrt(dx * dx + dy * dy)) * (1.0 - 1e-9))) >= lc:
            continue
        # the value, as `slot_bound.value`
        expr = inside
        for e in range(4):
            q = o + 12 + 10 * e
            px, py, ex, ey, ell, bb, lp, sl, gg = d[q], d[q + 1], d[q + 2], d[q + 3], d[q + 4], d[q + 5], d[q + 6], d[q + 7], d[q + 8]
            s0 = ((x - px) * ex) + ((y - py) * ey)
            cr = ((x - px) * ey) - ((y - py) * ex)
            h = math.sqrt(cr * cr)
            m = s0 - bb * h
            m = m if m > 0 else 0.0
            s = ell if not (m < ell) else m
            term = lp + sl * s + gg * math.sqrt((s - s0) * (s - s0) + cr * cr)
            expr = term if term < expr else expr
        val = kk * (expr if expr < hm else hm)
        if val < lc:
            lc = val
    return lc
