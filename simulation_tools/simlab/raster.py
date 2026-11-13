"""Small z-buffer rasterizer with a per-pixel triangle id buffer.

Visibility annotations need exact per-pixel depth: a painter's sort (matplotlib) orders whole triangles and
is wrong precisely where surfaces cross. Every pixel here records the triangle that owns it, so the RGB frame
and the violation mask come from the same pass and are aligned by construction.
"""
from __future__ import annotations

import numpy as np
from numba import njit

SURFACE_RGB = np.array([0.62, 0.68, 0.76])
LIGHT_DIR = np.array([0.4, -0.5, 0.75]) / np.linalg.norm([0.4, -0.5, 0.75])


def camera_basis(elevation_deg: float, azimuth_deg: float, distance: float):
    """Orbit camera looking at the origin with +z up. Returns eye, right, up, forward."""
    el, az = np.radians(elevation_deg), np.radians(azimuth_deg)
    eye = distance * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    forward = -eye / distance
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    return eye, right, np.cross(right, forward), forward


def project(x: np.ndarray, eye, right, up, forward, focal_px: float, size: int) -> np.ndarray:
    """World points -> (pixel x, pixel y, camera depth)."""
    v = x - eye
    z = v @ forward
    c = 0.5 * size
    return np.stack([c + focal_px * (v @ right) / z, c - focal_px * (v @ up) / z, z], 1)


@njit(cache=True)
def _rasterize(p, tris, size):
    ids = np.full((size, size), -1, np.int32)
    inv_depth = np.zeros((size, size))
    for t in range(tris.shape[0]):
        ax, ay, az = p[tris[t, 0], 0], p[tris[t, 0], 1], p[tris[t, 0], 2]
        bx, by, bz = p[tris[t, 1], 0], p[tris[t, 1], 1], p[tris[t, 1], 2]
        cx, cy, cz = p[tris[t, 2], 0], p[tris[t, 2], 1], p[tris[t, 2], 2]
        area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if area == 0.0:
            continue
        x0 = max(int(np.floor(min(ax, bx, cx))), 0)
        x1 = min(int(np.ceil(max(ax, bx, cx))), size - 1)
        y0 = max(int(np.floor(min(ay, by, cy))), 0)
        y1 = min(int(np.ceil(max(ay, by, cy))), size - 1)
        for y in range(y0, y1 + 1):
            py = y + 0.5
            for x in range(x0, x1 + 1):
                px = x + 0.5
                w0 = ((bx - px) * (cy - py) - (by - py) * (cx - px)) / area
                w1 = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) / area
                w2 = 1.0 - w0 - w1
                if w0 < 0.0 or w1 < 0.0 or w2 < 0.0:
                    continue
                inv = w0 / az + w1 / bz + w2 / cz  # 1/depth is linear in screen space
                if inv > inv_depth[y, x]:
                    inv_depth[y, x] = inv
                    ids[y, x] = t
    return ids


def render(x: np.ndarray, tris: np.ndarray, camera: tuple, focal_px: float, size: int, supersample: int,
           violating: np.ndarray, tri_rgb: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render one frame.

    x: (n, 3) vertices, tris: (m, 3), violating: ids of triangles to report in the mask,
    tri_rgb: optional (m, 3) per-triangle base colors (default: the cloth color).
    Returns the (size, size, 3) uint8 frame, the (size, size) bool mask of visible violating triangles (a pixel is
    set if any of its subsamples shows one), and the (size, size) bool coverage of the mesh.
    """
    big = size * supersample
    p = project(x, *camera, focal_px * supersample, big)
    ids = _rasterize(p, tris, big)

    tri = x[tris]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    shade = 0.35 + 0.65 * np.abs(n @ LIGHT_DIR)  # two-sided
    base = SURFACE_RGB[None] if tri_rgb is None else tri_rgb
    palette = np.vstack([np.ones((1, 3)), base * shade[:, None]])  # index 0 = white background
    image = palette[ids + 1]
    image = image.reshape(size, supersample, size, supersample, 3).mean((1, 3))

    flag = np.zeros(len(tris) + 1, bool)
    flag[np.asarray(violating, dtype=np.int64) + 1] = True
    mask = flag[ids + 1].reshape(size, supersample, size, supersample).any((1, 3))
    covered = (ids >= 0).reshape(size, supersample, size, supersample).any((1, 3))
    return np.clip(image * 255 + 0.5, 0, 255).astype(np.uint8), mask, covered
