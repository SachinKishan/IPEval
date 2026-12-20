"""Sections:
  Frame and video metrics: AUROC, detection, IoU, bootstrap
  Ground truth: mesh self-intersection from sim.json
  Ground truth: camera recovered from silhouettes
  Ground truth: recomputed intersections vs labels.csv
  Ground truth: spatial violation masks
  Ground truth: mask preview figures
  Paired scoring: each violating clip against its plausible twin

Commands:
  python metrics.py check-labels ...
  python metrics.py build-masks ...
  python metrics.py preview-masks ...
  python metrics.py paired ...
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


####################################################################################################
# Frame and video metrics: AUROC, detection, IoU, bootstrap
####################################################################################################
# Metrics. Numpy only.
#
# AUROC and average precision rather than accuracy, because the positive rate runs
# from 29.8% pooled to 59.6% within the collisions-off condition, and accuracy is
# misleading at both. Per-video scoring with a bootstrap over videos, because the
# video is the resampling unit, not the frame.

import numpy as np


def auroc(scores, labels):
    """Rank-based AUROC with ties averaged. None if a class is absent."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None

    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    sorted_scores = scores[order]
    position = 0
    while position < len(sorted_scores):
        stop = position
        while stop + 1 < len(sorted_scores) and sorted_scores[stop + 1] == sorted_scores[position]:
            stop += 1
        ranks[order[position:stop + 1]] = (position + stop) / 2.0 + 1.0
        position = stop + 1

    rank_sum = ranks[labels == 1].sum()
    return float((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(scores, labels):
    """Step AP with one step per distinct score, so ties do not depend on row order."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if labels.sum() == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    scores, labels = scores[order], labels[order]
    last = np.r_[scores[1:] != scores[:-1], True]  # last row of each tied block
    true_positives = np.cumsum(labels)[last]
    precision = true_positives / (np.nonzero(last)[0] + 1)
    gained = np.diff(true_positives, prepend=0)
    return float((precision * gained).sum() / labels.sum())


def per_video_auroc(rows, score_key="score"):
    """AUROC within each video. rows: dicts with video, label and a score key."""
    by_video = {}
    for row in rows:
        by_video.setdefault(row["video"], []).append(row)
    out = {}
    for video, video_rows in by_video.items():
        value = auroc([r[score_key] for r in video_rows], [r["label"] for r in video_rows])
        if value is not None:
            out[video] = value
    return out


def bootstrap_ci(values, n_resamples=2000, alpha=0.05, seed=0):
    """Percentile CI for the mean, resampling videos, which is the unit of evidence."""
    values = np.asarray(list(values), dtype=float)
    if len(values) == 0:
        return None
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples)
    for i in range(n_resamples):
        means[i] = values[rng.integers(0, len(values), len(values))].mean()
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "lo": float(np.quantile(means, alpha / 2)),
        "hi": float(np.quantile(means, 1 - alpha / 2)),
        "n": int(len(values)),
    }


def intervals_from_binary(flags, indices):
    """Contiguous runs of 1 in flags, as (start, end) over the given indices."""
    runs = []
    for flag, index in zip(flags, indices):
        if flag:
            if runs and index == runs[-1][1] + 1:
                runs[-1][1] = index
            else:
                runs.append([index, index])
    return [tuple(run) for run in runs]


def temporal_iou(predicted, truth):
    """IoU over frame sets defined by two lists of (start, end) intervals."""
    def expand(intervals):
        out = set()
        for start, end in intervals:
            out.update(range(start, end + 1))
        return out

    predicted_set, truth_set = expand(predicted), expand(truth)
    if not predicted_set and not truth_set:
        return 1.0
    union = predicted_set | truth_set
    if not union:
        return 0.0
    return len(predicted_set & truth_set) / len(union)


def onset_latency(predicted, truth):
    """Signed frames between predicted and true first positive. None if either is empty.

    Positive means the model fired late. Reported separately from IoU, which
    rewards covering a long interval regardless of when it starts.
    """
    if not predicted or not truth:
        return None
    return min(start for start, _ in predicted) - min(start for start, _ in truth)


# Spatial metrics. Masks are boolean arrays: one frame is (H, W),
# a video is (T, H, W). Predicted and true masks must share a resolution; the caller
# upsamples a token grid to the ground-truth resolution before scoring.


def balanced_accuracy(predicted, labels):
    """Mean of recall and specificity. None if a class is absent."""
    predicted = np.asarray(predicted, dtype=bool)
    labels = np.asarray(labels, dtype=bool)
    if labels.all() or not labels.any():
        return None
    recall = (predicted & labels).sum() / labels.sum()
    specificity = (~predicted & ~labels).sum() / (~labels).sum()
    return float((recall + specificity) / 2)


def false_positive_rate(predicted_video_flags):
    """Share of videos flagged positive, for a set of videos with no violation at all.

    Used on valid-contact videos (IPC cloth, collisions-on cubes), so a model is
    penalised for firing on contact that is physically fine.
    """
    flags = np.asarray(predicted_video_flags, dtype=bool)
    return float(flags.mean()) if len(flags) else None


def mask_iou(predicted, truth):
    """IoU of two boolean masks of any shape. None when both are empty."""
    predicted = np.asarray(predicted, dtype=bool)
    truth = np.asarray(truth, dtype=bool)
    union = (predicted | truth).sum()
    if union == 0:
        return None
    return float((predicted & truth).sum() / union)


def spatiotemporal_iou(predicted, truth):
    """IoU_ST = sum_t |P_t & G_t| / sum_t |P_t | G_t| over a (T, H, W) video."""
    return mask_iou(predicted, truth)


def severity(truth):
    """IoU_GT = sum_t |G_t| / sum_t |I_t|: share of the video volume that is violation."""
    truth = np.asarray(truth, dtype=bool)
    return float(truth.mean())


def _components(mask):
    """4-connected components of a 2D boolean mask, as a list of (row, col) index arrays."""
    mask = np.asarray(mask, dtype=bool)
    seen = np.zeros_like(mask)
    out = []
    for r0, c0 in zip(*np.nonzero(mask)):
        if seen[r0, c0]:
            continue
        stack, rows, cols = [(r0, c0)], [], []
        seen[r0, c0] = True
        while stack:
            r, c = stack.pop()
            rows.append(r)
            cols.append(c)
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < mask.shape[0] and 0 <= cc < mask.shape[1] and mask[rr, cc] and not seen[rr, cc]:
                    seen[rr, cc] = True
                    stack.append((rr, cc))
        out.append((np.array(rows), np.array(cols)))
    return out


def boxes_from_mask(mask):
    """Bounding box (r0, c0, r1, c1), inclusive, of each connected component."""
    return [(r.min(), c.min(), r.max(), c.max()) for r, c in _components(mask)]


def box_mask(boxes, shape):
    out = np.zeros(shape, dtype=bool)
    for r0, c0, r1, c1 in boxes:
        out[r0:r1 + 1, c0:c1 + 1] = True
    return out


def box_iou(predicted, truth):
    """IoU of the regions covered by component boxes of each mask, for one frame.

    Reported separately from mask IoU: it scores a box-style output
    (an MLLM's, or a thresholded probe map) without penalising coarse shape.
    """
    predicted = np.asarray(predicted, dtype=bool)
    truth = np.asarray(truth, dtype=bool)
    return mask_iou(box_mask(boxes_from_mask(predicted), predicted.shape),
                    box_mask(boxes_from_mask(truth), truth.shape))


def fast_auroc(scores, labels):
    """Same value as ``auroc`` (ties averaged), vectorised for use inside a bootstrap."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    upper = np.cumsum(counts)
    ranks = (upper - (counts - 1) / 2.0)[inverse]
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def grouped_bootstrap_ci(values, groups, n_resamples=2000, alpha=0.05, seed=0):
    """Percentile CI for the mean of per-video values, resampling groups of videos.

    Videos that share initial conditions (the three simulators of one cloth scene, the pair of one
    cube seed) are not independent, so the group is the resampling unit.
    """
    values = np.asarray(list(values), dtype=float)
    groups = np.asarray(list(groups))
    if len(values) == 0:
        return None
    keys, member = np.unique(groups, return_inverse=True)
    sums = np.bincount(member, weights=values, minlength=len(keys))
    sizes = np.bincount(member, minlength=len(keys)).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(keys), size=(n_resamples, len(keys)))
    means = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "lo": float(np.quantile(means, alpha / 2)),
        "hi": float(np.quantile(means, 1 - alpha / 2)),
        "n": int(len(values)),
        "n_groups": int(len(keys)),
    }


def grouped_bootstrap_metric(scores, labels, groups, metric=None, n_resamples=200, alpha=0.05, seed=0):
    """Percentile CI for a pooled frame-level metric (default AUROC), resampling groups."""
    metric = metric or fast_auroc
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    keys, member = np.unique(groups, return_inverse=True)
    rows_of = [np.nonzero(member == k)[0] for k in range(len(keys))]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_resamples):
        take = np.concatenate([rows_of[k] for k in rng.integers(0, len(keys), len(keys))])
        value = metric(scores[take], labels[take])
        if value is not None:
            values.append(value)
    if not values:
        return None
    return {"lo": float(np.quantile(values, alpha / 2)), "hi": float(np.quantile(values, 1 - alpha / 2)),
            "n_groups": int(len(keys)), "n_resamples": len(values)}


####################################################################################################
# Ground truth: mesh self-intersection from sim.json
####################################################################################################
# Self-intersection of the cloth_twist surface mesh, recomputed from the simulator state.
#
# ``sim/sim.json`` holds the rest mesh (tets and surface triangles) and the vertex
# positions at every rendered frame. A frame intersects when two surface triangles that
# share no vertex cross each other. Triangles that share a vertex touch by construction
# and are never counted, which is the usual convention for mesh self-intersection.
#
# The test is exact for non-coplanar pairs: two triangles intersect iff an edge of one
# crosses the other. Coplanar overlaps are measure-zero in a simulated cloth and are not
# handled.

import json
import os

import numpy as np

_EPS = 1e-12


def load_sim(video_path):
    with open(os.path.join(video_path, "sim", "sim.json")) as f:
        return json.load(f)


def surface_triangles(sim):
    return np.asarray(sim["mesh"]["surface_triangles"], dtype=np.int64)


def frame_vertices(sim):
    """(n_frames, n_vertices, 3) vertex positions, one row per rendered frame."""
    return np.asarray([s["vertices"] for s in sim["animation"]["state_sequence"]], dtype=np.float64)


def _candidate_pairs(tris, faces, chunk=512):
    """Pairs (i < j) with overlapping axis-aligned boxes and no shared vertex."""
    lo, hi = tris.min(axis=1), tris.max(axis=1)
    n = len(tris)
    out_i, out_j = [], []
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        overlap = np.all((lo[start:stop, None] <= hi[None]) & (lo[None] <= hi[start:stop, None]), axis=-1)
        rows = np.arange(start, stop)[:, None]
        overlap &= np.arange(n)[None] > rows
        i, j = np.nonzero(overlap)
        out_i.append(i + start)
        out_j.append(j)
    i, j = np.concatenate(out_i), np.concatenate(out_j)
    shared = (faces[i][:, :, None] == faces[j][:, None, :]).any(axis=(1, 2))
    return i[~shared], j[~shared]


def _edges_cross_triangles(a0, a1, t):
    """Whether segment a0->a1 crosses triangle t, vectorised over rows (Moller-Trumbore)."""
    d = a1 - a0
    e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    p = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > _EPS
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = a0 - t[:, 0]
    u = np.einsum("ij,ij->i", s, p) * inv
    q = np.cross(s, e1)
    v = np.einsum("ij,ij->i", d, q) * inv
    w = np.einsum("ij,ij->i", e2, q) * inv  # parameter along the segment, in [0, 1] when it hits
    return ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (w >= 0) & (w <= 1)


def triangles_intersect(ta, tb):
    """(n,) bool: does triangle ta[k] intersect triangle tb[k]. Each input is (n, 3, 3)."""
    hit = np.zeros(len(ta), dtype=bool)
    for src, dst in ((ta, tb), (tb, ta)):
        for e in range(3):
            hit |= _edges_cross_triangles(src[:, e], src[:, (e + 1) % 3], dst)
    return hit


def intersecting_faces(vertices, faces):
    """Bool mask over faces: True for faces that cross some non-adjacent face."""
    tris = vertices[faces]
    i, j = _candidate_pairs(tris, faces)
    hit = triangles_intersect(tris[i], tris[j])
    mask = np.zeros(len(faces), dtype=bool)
    mask[i[hit]] = True
    mask[j[hit]] = True
    return mask


def per_frame_intersections(sim):
    """(n_frames, n_faces) bool: which surface faces intersect at each frame."""
    faces = surface_triangles(sim)
    return np.stack([intersecting_faces(v, faces) for v in frame_vertices(sim)])


####################################################################################################
# Ground truth: camera recovered from silhouettes
####################################################################################################
# Camera model for cloth_twist_v2, recovered from rendered silhouettes.
#
# The renderer script is not available. ``render_config.json`` states only: perspective,
# an orbit camera looking at the origin, azimuth moving linearly from ``azimuth_deg`` to
# ``azimuth_end_deg`` over the clip, and "half-width of the view = zoom * max cloth side".
# Everything else (field of view, axis conventions, how the azimuth maps to frames, and any
# scale on the stated half-width) was fitted offline so that the
# projected mesh silhouette matches the rendered foreground (pixels != 255). The fitted
# constants live in ``configs/cloth_masks.yaml`` and are passed in as ``params``.
#
# Model (world is z-up; the cloth rests in the xy plane):
#
#     a(t)  = azimuth_deg + (azimuth_end_deg - azimuth_deg) * t / (n_frames - 1)   (degrees)
#     a'    = azimuth_sign * a(t) + azimuth_offset_deg
#     eye   = d * (cos e cos a', cos e sin a', sin e),     looking at the origin, up = +z
#     half  = scale * zoom * max(cloth size_m)               (view half-width at the origin)
#     d     = half / tan(fov / 2)
#     pixel u = W/2 + (W/2) * x_cam / (z_cam * tan(fov/2)),   v likewise, image v down
#
# Rasterisation is a vectorised z-buffer over surface triangles, sampled at pixel centres.
# It returns the id of the nearest triangle per pixel (-1 for background), which gives
# both the silhouette and depth-aware visibility of any face subset.

import math

import numpy as np

DEFAULT_PARAMS = dict(
    fov_deg=30.0,
    scale=1.0,
    azimuth_sign=1.0,
    azimuth_offset_deg=0.0,
    flip_u=False,
    flip_v=False,
    frame_denominator="n_minus_1",  # or "n": a(t) uses t / (n - 1) or t / n
    look_at_z=0.0,  # world z of the look-at point (metres)
    u_offset_px=0.0,  # constant image shift, in pixels of the 512 render
    v_offset_px=0.0,
)


def cloth_extent(sim):
    """Max cloth side in metres, from the scene args (falls back to the rest mesh)."""
    try:
        return float(max(sim["args"]["scene"]["cloth"]["size_m"]))
    except (KeyError, TypeError):
        rv = np.asarray(sim["mesh"]["rest_vertices"], dtype=np.float64)
        span = rv.max(0) - rv.min(0)
        return float(max(span[0], span[1]))


def azimuth_at(camera, frame, n_frames, params):
    """Azimuth in degrees at 0-based frame index, before sign and offset."""
    a0, a1 = float(camera["azimuth_deg"]), float(camera.get("azimuth_end_deg", camera["azimuth_deg"]))
    denom = (n_frames - 1) if params.get("frame_denominator", "n_minus_1") == "n_minus_1" else n_frames
    return a0 + (a1 - a0) * frame / max(denom, 1)


def view_matrix(camera, frame, n_frames, extent, params):
    """(R, eye, tan_half): rows of R are camera right, down, forward in world coordinates."""
    p = {**DEFAULT_PARAMS, **params}
    e = math.radians(float(camera["elevation_deg"]))
    a = math.radians(p["azimuth_sign"] * azimuth_at(camera, frame, n_frames, p) + p["azimuth_offset_deg"])
    tan_half = math.tan(math.radians(p["fov_deg"]) / 2)
    half = p["scale"] * float(camera["zoom"]) * extent
    d = half / tan_half
    target = np.array([0.0, 0.0, p["look_at_z"]])
    eye = target + d * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    fwd = (target - eye) / np.linalg.norm(target - eye)
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, up)
    if np.linalg.norm(right) < 1e-9:  # looking straight down: pick a stable right vector
        right = np.array([-math.sin(a), math.cos(a), 0.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    return np.stack([right, down, fwd]), eye, tan_half


def project(vertices, camera, frame, n_frames, extent, params, size=512):
    """(n, 2) pixel coordinates (u right, v down; pixel centres at +0.5) and (n,) depth."""
    p = {**DEFAULT_PARAMS, **params}
    R, eye, tan_half = view_matrix(camera, frame, n_frames, extent, p)
    cam = (np.asarray(vertices, dtype=np.float64) - eye) @ R.T
    z = cam[:, 2]
    half = size / 2
    u = half + half * cam[:, 0] / (z * tan_half)
    v = half + half * cam[:, 1] / (z * tan_half)
    if p["flip_u"]:
        u = size - u
    if p["flip_v"]:
        v = size - v
    u = u + p["u_offset_px"] * size / 512
    v = v + p["v_offset_px"] * size / 512
    return np.stack([u, v], axis=1), z


def _raster_bucket(tri_uv, tri_z, ids, x0, y0, box, size):
    """Pixels covered by each triangle in a bucket of equal bounding-box size."""
    n = len(ids)
    gx = x0[:, None, None] + np.arange(box)[None, None, :]
    gy = y0[:, None, None] + np.arange(box)[None, :, None]
    px = gx + 0.5
    py = gy + 0.5
    (ax, ay), (bx, by), (cx, cy) = [(tri_uv[:, k, 0, None, None], tri_uv[:, k, 1, None, None]) for k in range(3)]
    det = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
    det_safe = np.where(np.abs(det) < 1e-12, 1.0, det)
    w1 = ((px - ax) * (cy - ay) - (cx - ax) * (py - ay)) / det_safe
    w2 = ((bx - ax) * (py - ay) - (px - ax) * (by - ay)) / det_safe
    w0 = 1 - w1 - w2
    inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0) & (np.abs(det) >= 1e-12)
    inside &= (gx >= 0) & (gx < size) & (gy >= 0) & (gy < size)
    za, zb, zc = (tri_z[:, k, None, None] for k in range(3))
    depth = w0 * za + w1 * zb + w2 * zc
    t, yy, xx = np.nonzero(np.broadcast_to(inside, (n, box, box)))
    gxx = (x0[t] + xx).astype(np.int64)
    gyy = (y0[t] + yy).astype(np.int64)
    return gyy * size + gxx, depth[t, yy, xx], ids[t]


def rasterize(uv, depth, faces, size=512):
    """(size, size) int32 buffer of the nearest face id per pixel, -1 where empty.

    Triangles with any vertex behind the camera are skipped (the camera never gets
    that close to the cloth in this dataset).
    """
    faces = np.asarray(faces)
    tri_uv = uv[faces]
    tri_z = depth[faces]
    keep = (tri_z > 1e-6).all(axis=1)
    lo = np.floor(tri_uv.min(axis=1) - 0.5).astype(np.int64)
    hi = np.ceil(tri_uv.max(axis=1) - 0.5).astype(np.int64)
    keep &= (hi[:, 0] >= 0) & (hi[:, 1] >= 0) & (lo[:, 0] < size) & (lo[:, 1] < size)
    lo = np.clip(lo, 0, size - 1)
    hi = np.clip(hi, 0, size - 1)
    span = np.maximum(hi[:, 0] - lo[:, 0], hi[:, 1] - lo[:, 1]) + 1
    ids_all = np.arange(len(faces))
    pix, dep, fid = [], [], []
    prev = 0
    for box in (4, 8, 16, 32, 64, 128, 256, 512):
        sel = keep & (span <= box) & (span > prev)
        prev = box
        idx = np.nonzero(sel)[0]
        if len(idx) == 0:
            continue
        chunk = max(1, 2_000_000 // (box * box))
        for s in range(0, len(idx), chunk):
            c = idx[s:s + chunk]
            out = _raster_bucket(tri_uv[c], tri_z[c], ids_all[c], lo[c, 0], lo[c, 1], box, size)
            pix.append(out[0]); dep.append(out[1]); fid.append(out[2])
    buf = np.full(size * size, -1, dtype=np.int32)
    if pix:
        pix = np.concatenate(pix); dep = np.concatenate(dep); fid = np.concatenate(fid)
        order = np.lexsort((dep, pix))
        pix, fid = pix[order], fid[order]
        first = np.ones(len(pix), dtype=bool)
        first[1:] = pix[1:] != pix[:-1]
        buf[pix[first]] = fid[first]
    return buf.reshape(size, size)


def face_buffer(vertices, faces, camera, frame, n_frames, extent, params, size=512):
    uv, z = project(vertices, camera, frame, n_frames, extent, params, size)
    return rasterize(uv, z, faces, size)


def foreground(frame_rgb, background=255):
    """Rendered foreground: any channel differs from the background value."""
    a = np.asarray(frame_rgb)
    if a.ndim == 3:
        a = a[..., :3]
        return (a != background).any(axis=-1)
    return a != background


def iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 1.0


def token_grid(mask, grid=16):
    """Fraction of each grid cell covered by ``mask`` -> (grid, grid) float32."""
    h, w = mask.shape
    return mask.reshape(grid, h // grid, grid, w // grid).mean(axis=(1, 3)).astype(np.float32)


####################################################################################################
# Ground truth: recomputed intersections vs labels.csv
####################################################################################################
# Gate: does mesh self-intersection recomputed from sim.json reproduce cloth_twist_v2's labels.
#
# For every simulation and frame, computes which surface faces cross a non-adjacent face,
# compares "any face intersects" with labels.csv, and saves the per-frame face masks.
# Those masks are the ground truth that the spatial masks are later projected from, so
# a disagreement here would make every spatial metric meaningless.
#
# Writes <out>/intersections/<sim>.npz (faces: (n_frames, n_faces) bool, label: (n_frames,))
# and <out>/cloth_label_check.json with a per-simulation confusion table.

import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np



def read_labels(video_path):
    with open(os.path.join(video_path, "render_config", "labels.csv")) as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["frame_index"]))
    return np.array([r["label"] == "INTERSECT" for r in rows])


def check_one(args):
    root, name, out_dir = args
    dest = os.path.join(out_dir, "intersections", f"{name}.npz")
    path = os.path.join(root, name)
    label = read_labels(path)
    if os.path.exists(dest):
        faces = np.load(dest)["faces"]
    else:
        t0 = time.time()
        faces = per_frame_intersections(load_sim(path))
        tmp = dest + ".partial"
        with open(tmp, "wb") as f:
            np.savez_compressed(f, faces=faces, label=label)
        os.replace(tmp, dest)
        print(f"{name}: {time.time() - t0:.1f}s", flush=True)
    pred = faces.any(axis=1)
    if len(pred) != len(label):
        return name, dict(error=f"{len(pred)} sim frames vs {len(label)} labels")
    return name, dict(
        n=int(len(label)), tp=int((pred & label).sum()), fp=int((pred & ~label).sum()),
        fn=int((~pred & label).sum()), tn=int((~pred & ~label).sum()),
        disagree_frames=[int(i) + 1 for i in np.nonzero(pred != label)[0]],
        max_faces=int(faces.sum(axis=1).max()),
    )


def labels_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=0, help="first N simulations only, for a smoke run")
    args = ap.parse_args()

    os.makedirs(os.path.join(args.out, "intersections"), exist_ok=True)
    names = sorted(d for d in os.listdir(args.root) if os.path.isdir(os.path.join(args.root, d)))
    if args.limit:
        names = names[: args.limit]
    with Pool(args.workers) as pool:
        results = dict(pool.map(check_one, [(args.root, n, args.out) for n in names]))

    total = {k: sum(r.get(k, 0) for r in results.values()) for k in ("tp", "fp", "fn", "tn")}
    n = sum(total.values())
    summary = dict(
        n_sims=len(results), n_frames=n, **total,
        agreement=(total["tp"] + total["tn"]) / max(n, 1),
        sims_with_disagreement=sorted(k for k, r in results.items() if r.get("disagree_frames") or r.get("error")),
        per_sim=results,
    )
    with open(os.path.join(args.out, "cloth_label_check.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_sim"}, indent=1))


####################################################################################################
# Ground truth: spatial violation masks
####################################################################################################
# Ground-truth spatial interpenetration masks for cloth_twist_v2.
#
# The intersecting surface faces per frame come from metrics.py check-labels
# (<out>/intersections/<sim>.npz). This script projects them into the rendered frames with
# the camera model in metrics.py (recovered from silhouettes; constants in
# configs/cloth_masks.yaml), and checks the camera on every frame by comparing the
# projected mesh silhouette with the rendered foreground (pixels != background).
#
# Per simulation it writes <out>/masks/<sim>.npz:
#     visible_512      (n_frames, 512, 512) bool  intersecting faces that are the nearest
#                                                 surface at the pixel (depth-aware)
#     all_512          (n_frames, 512, 512) bool  pixels covered by any intersecting face,
#                                                 occluded or not
#     visible_tokens   (n_frames, 16, 16) float32 share of each 32x32 cell in visible_512
#     all_tokens       (n_frames, 16, 16) float32 same for all_512
#     silhouette_iou   (n_frames,) float32        projected mesh vs rendered foreground
#     n_faces          (n_frames,) int32          intersecting faces
#     n_faces_visible  (n_frames,) int32          of those, faces owning >= 1 visible pixel
#     label            (n_frames,) bool           labels.csv (from the intersections file)
#     gate_exception   (n_frames,) bool           frame is a listed label-gate exception
# and <out>/masks/<sim>.json with the per-frame numbers. ``--summarize`` aggregates every
# finished simulation into <out>/masks/summary.json.
#
# Resumable: simulations whose .npz exists are skipped.

import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import yaml
from PIL import Image



def load_cfg(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    src = cfg.get("label_gate_exceptions_from")
    if src:
        repo = os.path.dirname(os.path.abspath(__file__))
        with open(src if os.path.isabs(src) else os.path.join(repo, src)) as f:
            cfg["label_gate_exceptions"] = yaml.safe_load(f)["dataset"]["label_gate_exceptions"]
    return cfg


def frame_paths(sim_dir):
    paths = sorted(glob.glob(os.path.join(sim_dir, "render_config", "frames", "frame_*.png")))
    return paths


def build_one(args):
    name, cfg = args
    out_dir = os.path.join(cfg["out"], "masks")
    dest = os.path.join(out_dir, f"{name}.npz")
    if os.path.exists(dest):
        return name, "skipped"
    t0 = time.time()
    sim_dir = os.path.join(cfg["root"], name)
    sim = load_sim(sim_dir)
    with open(os.path.join(sim_dir, "render_config.json")) as f:
        render = json.load(f)
    camera = render["camera"]
    params = cfg["camera"]
    size = int(cfg.get("render_size", 512))
    grid = int(cfg.get("token_grid", 16))
    bg = int(cfg.get("background_value", 255))

    faces = surface_triangles(sim)
    verts = frame_vertices(sim)
    n = len(verts)
    inter = np.load(os.path.join(cfg["intersections_dir"], f"{name}.npz"))
    face_hit, label = inter["faces"], inter["label"]
    paths = frame_paths(sim_dir)
    assert len(paths) == n == len(face_hit), (name, len(paths), n, len(face_hit))
    extent = cloth_extent(sim)
    exceptions = {int(fr) for s, fr in cfg.get("label_gate_exceptions", []) if s == name}

    vis = np.zeros((n, size, size), dtype=bool)
    allm = np.zeros((n, size, size), dtype=bool)
    sil_iou = np.zeros(n, dtype=np.float32)
    n_faces = face_hit.sum(axis=1).astype(np.int32)
    n_vis_faces = np.zeros(n, dtype=np.int32)
    for t in range(n):
        uv, z = project(verts[t], camera, t, n, extent, params, size)
        buf = rasterize(uv, z, faces, size)
        fg = foreground(np.asarray(Image.open(paths[t])), bg)
        sil_iou[t] = iou(buf >= 0, fg)
        if n_faces[t]:
            hit = face_hit[t]
            owner = np.where(buf >= 0, buf, 0)
            vis[t] = (buf >= 0) & hit[owner]
            n_vis_faces[t] = len(np.unique(buf[vis[t]]))
            allm[t] = rasterize(uv, z, faces[hit], size) >= 0
    vis_tok = np.stack([token_grid(m, grid) for m in vis])
    all_tok = np.stack([token_grid(m, grid) for m in allm])
    gate = np.zeros(n, dtype=bool)
    for fr in exceptions:
        gate[fr - 1] = True  # exceptions are 1-based frame indices, as in labels.csv

    os.makedirs(out_dir, exist_ok=True)
    tmp = dest + ".partial"
    with open(tmp, "wb") as f:
        np.savez_compressed(
            f, visible_512=vis, all_512=allm, visible_tokens=vis_tok, all_tokens=all_tok,
            silhouette_iou=sil_iou, n_faces=n_faces, n_faces_visible=n_vis_faces,
            label=label.astype(bool), gate_exception=gate,
            camera_params=json.dumps(params), render_camera=json.dumps(camera))
    os.replace(tmp, dest)
    per = dict(
        name=name, n_frames=n, extent=extent, camera=camera,
        silhouette_iou=sil_iou.round(4).tolist(),
        n_faces=n_faces.tolist(), n_faces_visible=n_vis_faces.tolist(),
        visible_pixels=vis.sum(axis=(1, 2)).tolist(), all_pixels=allm.sum(axis=(1, 2)).tolist(),
        label=label.astype(int).tolist(), gate_exception_frames=sorted(exceptions),
        seconds=round(time.time() - t0, 1),
    )
    with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
        json.dump(per, f)
    print(f"{name}: median IoU {np.median(sil_iou):.3f}, min {sil_iou.min():.3f}, "
          f"{per['seconds']}s", flush=True)
    return name, "built"


def summarize(cfg):
    out_dir = os.path.join(cfg["out"], "masks")
    per = []
    for p in sorted(glob.glob(os.path.join(out_dir, "*.json"))):
        if os.path.basename(p) == "summary.json":
            continue
        with open(p) as f:
            per.append(json.load(f))
    ious = np.concatenate([r["silhouette_iou"] for r in per])
    sim_median = {r["name"]: float(np.median(r["silhouette_iou"])) for r in per}
    sim_min = {r["name"]: float(np.min(r["silhouette_iou"])) for r in per}
    nf = np.concatenate([r["n_faces"] for r in per])
    nv = np.concatenate([r["n_faces_visible"] for r in per])
    vp = np.concatenate([r["visible_pixels"] for r in per])
    ap = np.concatenate([r["all_pixels"] for r in per])
    lab = np.concatenate([r["label"] for r in per]).astype(bool)
    pos = nf > 0
    gate = np.concatenate([np.isin(np.arange(1, r["n_frames"] + 1), r["gate_exception_frames"]) for r in per])
    simulators = {}
    for sim in ("ipc", "chaos_collisions_on", "chaos_collisions_off"):
        rs = [r for r in per if r["name"].endswith(sim)]
        if not rs:
            continue
        f_ = np.concatenate([r["n_faces"] for r in rs]); v_ = np.concatenate([r["n_faces_visible"] for r in rs])
        simulators[sim] = dict(
            n_sims=len(rs),
            iou_median=float(np.median(np.concatenate([r["silhouette_iou"] for r in rs]))),
            positive_frames=int((f_ > 0).sum()),
            face_occluded_share=float(1 - v_.sum() / max(f_.sum(), 1)),
        )
    summary = dict(
        n_sims=len(per), n_frames=int(len(ious)),
        iou=dict(median=float(np.median(ious)), mean=float(ious.mean()),
                 p05=float(np.percentile(ious, 5)), p01=float(np.percentile(ious, 1)),
                 min=float(ious.min()), share_below_0_90=float((ious < 0.90).mean()),
                 share_below_0_85=float((ious < 0.85).mean())),
        sims_median_below_0_95=sorted(k for k, v in sim_median.items() if v < 0.95),
        sims_min_below_0_85={k: round(v, 3) for k, v in sorted(sim_min.items()) if v < 0.85},
        per_sim_median={k: round(v, 4) for k, v in sorted(sim_median.items())},
        per_sim_min={k: round(v, 4) for k, v in sorted(sim_min.items())},
        positive_frames=int(pos.sum()),
        positive_frames_label_mismatch=int((pos != lab).sum()),
        label_mismatch_outside_gate_exceptions=int(((pos != lab) & ~gate).sum()),
        face_occluded_share=float(1 - nv[pos].sum() / max(nf[pos].sum(), 1)),
        pixel_occluded_share=float(1 - vp[pos].sum() / max(ap[pos].sum(), 1)),
        positive_frames_with_no_visible_pixel=int(((vp == 0) & pos).sum()),
        median_visible_pixels_on_positive=float(np.median(vp[pos])) if pos.any() else 0.0,
        median_all_pixels_on_positive=float(np.median(ap[pos])) if pos.any() else 0.0,
        by_simulator=simulators,
    )
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if not k.startswith("per_sim")}, indent=1))


def masks_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="configs/cloth_masks.yaml")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--sims", default="", help="comma-separated simulation names (subset run)")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    if not args.summarize or args.sims:
        root = cfg["root"]
        names = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
        if args.sims:
            want = args.sims.split(",")
            missing = set(want) - set(names)
            assert not missing, missing
            names = want
        os.makedirs(os.path.join(cfg["out"], "masks"), exist_ok=True)
        with Pool(args.workers) as pool:
            for name, status in pool.imap_unordered(build_one, [(n, cfg) for n in names]):
                if status == "skipped":
                    print(f"{name}: skipped (exists)", flush=True)
    summarize(cfg)


####################################################################################################
# Ground truth: mask preview figures
####################################################################################################
# Overlay PNGs of cloth spatial masks on rendered frames, for visual checks.
#
# For each requested (simulation, frame) it writes one PNG with four panels:
#   1. the rendered frame
#   2. silhouette check: rendered foreground only in red, projected mesh only in cyan,
#      both in white (frame IoU in the file name)
#   3. visible mask (red fill) and all-faces mask (yellow outline region) on the frame
#   4. the 16x16 token grid of the visible mask (cell share as red intensity) on the frame
#
# Usage:
#     python metrics.py preview-masks --config configs/cloth_masks.yaml \
#         --frames sim:frame[,sim:frame...] --out <dir>
# Frames are 1-based, as in labels.csv. ``--auto N`` picks N positive frames spread
# across the two Chaos conditions instead.

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image



def panels(cfg, name, frame):
    sim_dir = os.path.join(cfg["root"], name)
    m = np.load(os.path.join(cfg["out"], "masks", f"{name}.npz"))
    t = frame - 1
    img = np.asarray(Image.open(frame_paths(sim_dir)[t]).convert("RGB"))
    sim = load_sim(sim_dir)
    with open(os.path.join(sim_dir, "render_config.json")) as f:
        camera = json.load(f)["camera"]
    verts = frame_vertices(sim)
    buf = face_buffer(verts[t], surface_triangles(sim), camera, t, len(verts),
                         cloth_extent(sim), cfg["camera"])
    fg, sil = foreground(img), buf >= 0
    check = np.zeros_like(img)
    check[fg & ~sil] = (220, 30, 30)
    check[~fg & sil] = (30, 200, 220)
    check[fg & sil] = (255, 255, 255)

    vis, allm = m["visible_512"][t], m["all_512"][t]
    over = img.astype(float).copy()
    occl = allm & ~vis
    over[occl] = 0.5 * over[occl] + 0.5 * np.array([240, 200, 40])
    over[vis] = 0.35 * over[vis] + 0.65 * np.array([230, 20, 20])

    tok = m["visible_tokens"][t]
    tok_up = np.kron(tok, np.ones((32, 32)))[..., None]
    grid = img.astype(float) * (1 - 0.7 * tok_up) + 0.7 * tok_up * np.array([230, 20, 20])
    grid[::32, :] = 180
    grid[:, ::32] = 180

    iou = float(m["silhouette_iou"][t])
    out = np.concatenate([img, check, over.astype(np.uint8), grid.astype(np.uint8)], axis=1)
    return out, iou, int(m["n_faces"][t]), int(m["n_faces_visible"][t])


def auto_frames(cfg, n):
    """n positive frames spread across the simulators and scene sizes, from built masks."""
    mdir = os.path.join(cfg["out"], "masks")
    picks = []
    built = sorted(f[:-4] for f in os.listdir(mdir) if f.endswith(".npz"))
    for sim in ("chaos_collisions_on", "chaos_collisions_off", "ipc"):
        for name in [b for b in built if b.endswith(sim)]:
            nf = np.load(os.path.join(mdir, f"{name}.npz"))["n_faces"]
            pos = np.nonzero(nf > 0)[0]
            if len(pos):
                picks.append((name, int(pos[len(pos) // 2]) + 1))
    # interleave so the first n cover both Chaos conditions
    on = [p for p in picks if p[0].endswith("_on")]
    off = [p for p in picks if p[0].endswith("_off")]
    other = [p for p in picks if not p[0].endswith(("_on", "_off"))]
    mixed = [x for pair in zip(on, off) for x in pair] + on[len(off):] + off[len(on):] + other
    return mixed[:n]


def preview_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--frames", default="")
    ap.add_argument("--auto", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    os.makedirs(args.out, exist_ok=True)
    todo = [(s.rsplit(":", 1)[0], int(s.rsplit(":", 1)[1])) for s in args.frames.split(",") if s]
    if args.auto:
        todo += auto_frames(cfg, args.auto)
    for name, frame in todo:
        img, iou, nf, nv = panels(cfg, name, frame)
        dest = os.path.join(args.out, f"{name}_f{frame:04d}_iou{iou:.3f}_faces{nf}_vis{nv}.png")
        Image.fromarray(img).save(dest)
        print(dest, flush=True)


####################################################################################################
# Paired scoring: each violating clip against its plausible twin
####################################################################################################
# Paired evaluation on cloth_triplets: each violating clip against its own plausible twin.
#
# A triplet is one scene (same cloth, twist and camera path) simulated three ways. The IPC
# member never intersects; each Chaos member that does is scored against it. Frame t is
# the same moment in all three, so frames pair as well as videos. This is the IntPhys
# relative protocol (a matched possible and impossible clip, a correct call when the
# impossible one scores higher) applied to every score column at once: probe columns
# (out of fold), V-JEPA 2 surprise cells and MLLM queries. No threshold is chosen, so
# nothing is fitted on the scored data.
#
# Per score column and per Chaos member (and both pooled):
#
#   video_max       triplet correct if max_t s(chaos) > max_t s(ipc), ties count 1/2
#   video_mean      the same with the mean over frames
#   matched_frames  over frames where the Chaos member is INTERSECT, the share with
#                   s(chaos, t) > s(ipc, t); averaged within a triplet, then across
#   clean_matched   the same over frames after the Chaos member's onset where it is clean
#                   (OK), so the cloth is as deformed as on the violating frames. A score
#                   that reads violations sits at 0.5 here; one that reads the solver (IPC,
#                   Gauss-Seidel and XPBD cloth look different, and more so as the twist
#                   grows) sits near 1. Frames before onset are not a control: they are the
#                   early, less deformed frames, where the solvers look most alike.
#   matched_minus_clean   the headline: the paired difference, per triplet, on triplets
#                   where both are defined
#   no_violation    on triplets whose Chaos member never violates (same_dir_same_speed),
#                   the share of frames with s(chaos, t) > s(ipc, t): a pure solver control
#
# A column whose scored values are constant inside every video is taken to be a whole-video
# readout, even if it was meant per frame (an exact 0/1 oracle is read that way).
# Only frames the column scored (non-null, finite) count, the same frames in both clips. Columns
# that are constant within every video (the MLLM whole-video query) get the video measures
# only. Each measure reports its own n_triplets; compare measures on matched n. Intervals
# are percentile bootstraps over triplets. Probe columns are fitted with IPC frames as
# negatives, so they are trained to separate solvers: report them, but the paired headline
# is the zero-shot columns. png_bytes (compressed frame size, no violation information) is
# scored as a positive control for the solver cue.
#
# cloth_drape (paired release): the same measures with the pass-through video as the only member and
# its all-collide twin in place of IPC. Both come from one simulator, so there is no solver cue and
# matched_frames against 0.5 is the headline. Its violations run from onset to the last frame, so
# clean_matched is defined in almost no pair. Extra measures, each against the twin at the same frame:
#
#   matched_visible / matched_hidden   violating frames where the violation can / cannot be seen
#                   (labels.csv violation_visible). The cloth has fallen through either way, so a
#                   score that reads the cloth's shape rather than the crossing wins on both.
#   matched_early / matched_late       violating frames in the first ONSET_WINDOW frames from onset
#                   (the cloth is passing through; a 16-frame clip ending there contains the onset)
#                   / after them (the settled end state). The window is the video encoders' clip
#                   length, fixed by the protocol, not chosen from the scores.
#   pre_onset       frames before the violation starts, where the two videos are (near) identical:
#                   0.5 by construction, a check on the pairing, not a control
#
# Usage:
#     python src/paired_eval.py --predictions <out>/predictions_zeroshot.json --out <out>/paired_summary.json

import argparse
import json
import os
from collections import defaultdict

import math

import numpy as np


def scored(row, column):
    """A frame counts only if the column gave it a finite score (unscored frames are None or NaN)."""
    x = row.get(column)
    return x is not None and not (isinstance(x, float) and not math.isfinite(x))


MEMBERS = ("chaos_collisions_on", "chaos_collisions_off")
# Per dataset: (violating members, the member that never violates).
DESIGNS = {"cloth_twist": (MEMBERS, "ipc"), "cloth_drape": (("pass_through",), "all_collide")}
# cloth_drape: frames onset .. onset + ONSET_WINDOW - 1 are "early". 16 = the video rows' clip length.
ONSET_WINDOW = 16


def wins(a, b):
    return 1.0 if a > b else 0.5 if a == b else 0.0


def triplet_scores(by_video, column, members=MEMBERS, twin_condition="ipc"):
    """Per triplet and Chaos member: the four per-triplet values (None where undefined)."""
    out = defaultdict(dict)
    for (seed, condition), frames in by_video.items():
        if condition not in members or (seed, twin_condition) not in by_video:
            continue
        twin = by_video[(seed, twin_condition)]
        shared = [t for t in sorted(frames) if t in twin
                  and scored(frames[t], column) and scored(twin[t], column)]
        if not shared:
            continue
        s = np.array([frames[t][column] for t in shared], dtype=float)
        r = np.array([twin[t][column] for t in shared], dtype=float)
        frame_level = not constant_per_video(by_video, column)

        def share(ts):
            return float(np.mean([wins(frames[t][column], twin[t][column]) for t in ts])) if ts and frame_level else None

        positives = [t for t in shared if frames[t]["label"] == 1]
        if not any(f["label"] == 1 for f in frames.values()):
            out[seed][condition] = {"no_violation": share(shared)}
            continue
        if not positives:
            continue
        onset = min(t for t in frames if frames[t]["label"] == 1)
        clean = [t for t in shared if t > onset and frames[t]["label"] == 0]
        matched, control = share(positives), share(clean)
        out[seed][condition] = {
            "video_max": wins(s.max(), r.max()),
            "video_mean": wins(s.mean(), r.mean()),
            "matched_frames": matched,
            "clean_matched": control,
            "matched_minus_clean": matched - control if matched is not None and control is not None else None,
            "n_positive_frames": len(positives),
            "n_clean_frames": len(clean),
        }
        if twin_condition == "all_collide":
            seen = {t: frames[t].get("violation_visible") for t in positives}
            out[seed][condition].update({
                "matched_visible": share([t for t in positives if seen[t] == 1]),
                "matched_hidden": share([t for t in positives if seen[t] == 0]),
                "matched_early": share([t for t in positives if t < onset + ONSET_WINDOW]),
                "matched_late": share([t for t in positives if t >= onset + ONSET_WINDOW]),
                "pre_onset": share([t for t in shared if t < onset]),
            })
    return out


_constant_cache = {}


def constant_per_video(by_video, column):
    if column not in _constant_cache:
        _constant_cache[column] = all(
            len({f[column] for f in frames.values() if scored(f, column)}) <= 1
            for frames in by_video.values())
    return _constant_cache[column]


def summarise(per_triplet, measure, members, n_resamples, seed):
    seeds = sorted(s for s in per_triplet if any(per_triplet[s].get(m, {}).get(measure) is not None for m in members))
    if not seeds:
        return None
    # A triplet's value is the mean over the members asked for, so it is the resampling unit.
    values = np.array([np.mean([per_triplet[s][m][measure] for m in members
                                if per_triplet[s].get(m, {}).get(measure) is not None]) for s in seeds])
    rng = np.random.default_rng(seed)
    boots = values[rng.integers(0, len(values), size=(n_resamples, len(values)))].mean(axis=1)
    return {"mean": float(values.mean()), "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "n_triplets": len(seeds)}


def paired_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--columns", default="", help="comma-separated; default every p_ column")
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = json.load(open(args.predictions))["rows"]
    columns = args.columns.split(",") if args.columns else sorted(
        {k for r in rows for k in r if k.startswith("p_") or k == "png_bytes"})
    by_video = defaultdict(dict)
    for r in rows:
        by_video[(r["seed"], r["condition"])][int(r["frame_index"])] = r
    conditions = {condition for _, condition in by_video}
    design = [k for k, (m, t) in DESIGNS.items() if {t, *m} <= conditions]
    if len(design) != 1:
        raise RuntimeError("predictions hold conditions " + str(sorted(conditions)) + ", need ipc and both Chaos members "
                           "(cloth_triplets) or pass_through and all_collide (cloth_drape)")
    violating_members, twin_condition = DESIGNS[design[0]]

    measures = ("video_max", "video_mean", "matched_frames", "clean_matched", "matched_minus_clean", "no_violation")
    if design[0] == "cloth_drape":
        measures += ("matched_visible", "matched_hidden", "matched_early", "matched_late", "pre_onset")
    result = {"predictions": os.path.abspath(args.predictions), "n_resamples": args.resamples, "design": design[0],
              "n_triplets_in_file": len({s for s, _ in by_video}), "columns": {}}
    for column in columns:
        per = triplet_scores(by_video, column, violating_members, twin_condition)
        entry = {}
        for name, members in (("pooled", violating_members), *((m, (m,)) for m in violating_members)):
            entry[name] = {m: summarise(per, m, members, args.resamples, args.seed) for m in measures}
        entry["per_triplet"] = per
        result["columns"][column] = entry
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=1)
    for column in columns:
        p = result["columns"][column]["pooled"]
        cells = []
        for m in measures:
            if p[m]:
                cells.append(f"{m} {p[m]['mean']:.2f} (n={p[m]['n_triplets']})")
        print(f"{column:48s} " + "  ".join(cells))


COMMANDS = {"check-labels": labels_main, "build-masks": masks_main, "preview-masks": preview_main, "paired": paired_main}


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit("usage: python metrics.py {" + ", ".join(COMMANDS) + "} [args]")
    command = sys.argv.pop(1)
    sys.argv[0] = f"{sys.argv[0]} {command}"
    sys.exit(COMMANDS[command]())
