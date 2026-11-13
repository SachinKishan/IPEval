"""Detect mesh penetration in a frame: crossing non-adjacent surface triangles and inverted tets (signed volume <= 0)."""
from __future__ import annotations

import numpy as np
from numba import njit, prange



@njit(cache=True)
def _candidate_pairs(lo, hi, tris, axis):
    """Sweep-and-prune on triangle AABBs; skips triangles that share a vertex."""
    n = lo.shape[0]
    order = np.argsort(lo[:, axis])
    cap = 1 << 16
    out = np.empty((cap, 2), np.int32)
    count = 0
    for ii in range(n):
        i = order[ii]
        for jj in range(ii + 1, n):
            j = order[jj]
            if lo[j, axis] > hi[i, axis]:
                break
            if (lo[j, 0] > hi[i, 0] or lo[i, 0] > hi[j, 0] or lo[j, 1] > hi[i, 1]
                    or lo[i, 1] > hi[j, 1] or lo[j, 2] > hi[i, 2] or lo[i, 2] > hi[j, 2]):
                continue
            shared = False
            for a in range(3):
                for b in range(3):
                    if tris[i, a] == tris[j, b]:
                        shared = True
            if shared:
                continue
            if count == cap:
                cap *= 2
                grown = np.empty((cap, 2), np.int32)
                grown[:count] = out[:count]
                out = grown
            out[count, 0] = i
            out[count, 1] = j
            count += 1
    return out[:count]


@njit(cache=True, inline="always")
def _dot(u, v):
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


@njit(cache=True, inline="always")
def _cross(u, v):
    return np.array([u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]])


@njit(cache=True)
def _segment_triangle(p, q, a, b, c, hit):
    """Intersection of segment pq with triangle abc (Moller-Trumbore). Writes point into hit."""
    e1 = b - a
    e2 = c - a
    d = q - p
    h = _cross(d, e2)
    det = _dot(e1, h)
    if abs(det) < 1e-18:
        return False
    inv = 1.0 / det
    s = p - a
    u = inv * _dot(s, h)
    if u < 0.0 or u > 1.0:
        return False
    qv = _cross(s, e1)
    v = inv * _dot(d, qv)
    if v < 0.0 or u + v > 1.0:
        return False
    t = inv * _dot(e2, qv)
    if t < 0.0 or t > 1.0:
        return False
    hit[:] = p + t * d
    return True


@njit(parallel=True, cache=True)
def _intersect_pairs(x, tris, pairs, segs, flags):
    for k in prange(pairs.shape[0]):
        ta = tris[pairs[k, 0]]
        tb = tris[pairs[k, 1]]
        pts = np.empty((6, 3))
        hit = np.empty(3)
        n = 0
        for side in range(2):
            t0 = ta if side == 0 else tb
            t1 = tb if side == 0 else ta
            a, b, c = x[t1[0]], x[t1[1]], x[t1[2]]
            for e in range(3):
                p = x[t0[e]]
                q = x[t0[(e + 1) % 3]]
                if _segment_triangle(p, q, a, b, c, hit):
                    pts[n] = hit
                    n += 1
        if n == 0:
            flags[k] = 0
            continue
        flags[k] = 1
        best, bi, bj = -1.0, 0, 0
        for i in range(n):
            for j in range(i, n):
                d2 = np.sum((pts[i] - pts[j]) ** 2)
                if d2 > best:
                    best, bi, bj = d2, i, j
        segs[k, :3] = pts[bi]
        segs[k, 3:] = pts[bj]


def inverted_tets(x: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Indices of tets whose signed volume is <= 0."""
    if len(tets) == 0:
        return np.zeros(0, np.int32)
    a, b, c, d = (x[tets[:, i]] for i in range(4))
    vol = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)
    return np.nonzero(vol <= 0.0)[0].astype(np.int32)


def analyze_frame(x: np.ndarray, surface: np.ndarray, tets: np.ndarray, t: float) -> dict:
    tri_pts = x[surface]
    lo, hi = tri_pts.min(1), tri_pts.max(1)
    axis = int(np.argmax(x.max(0) - x.min(0)))
    pairs = _candidate_pairs(lo, hi, surface, axis)
    segs = np.zeros((len(pairs), 6))
    flags = np.zeros(len(pairs), np.int8)
    if len(pairs):
        _intersect_pairs(x, surface, pairs, segs, flags)
    hit = flags.astype(bool)
    segs, hit_pairs = segs[hit], pairs[hit]
    seg_len = np.linalg.norm(segs[:, 3:] - segs[:, :3], axis=1)
    inverted = inverted_tets(x, tets)
    return {
        "time": float(t),
        "pairs": int(hit.sum()),
        "pair_ids": hit_pairs.astype(np.int32),
        "tris": np.unique(hit_pairs.ravel()).astype(np.int32),
        "segments": segs,
        "curve_length": float(seg_len.sum()),
        "inverted_tets": int(len(inverted)),
        "inverted_ids": inverted,
    }
