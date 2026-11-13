"""Structured tet meshes for cloth-like mats.

A mat of size Lx x Ly (meters) and thickness h is nz layers (default 1) of hexahedral cells
(nx x ny x nz), each split into 6 tets along its main diagonal so neighbouring cells
match. It lies in the xy plane, centred at the origin, thickness along z, so
the clamped edges are x = +-Lx/2 and twisting is about the x axis.
"""
from __future__ import annotations

from pathlib import Path

import meshio
import numpy as np

# Kuhn subdivision of the unit cube (corner indices 0..7 = bits x|y<<1|z<<2) into 6 tets.
_KUHN = [(0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7), (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 6, 7)]


def make_mat(lx: float, ly: float, thickness: float, nx: int, ny: int, nz: int = 1):
    xs = np.linspace(-lx / 2, lx / 2, nx + 1)
    ys = np.linspace(-ly / 2, ly / 2, ny + 1)
    zs = np.linspace(-thickness / 2, thickness / 2, nz + 1)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    points = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)

    def vid(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    tets = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                corner = [vid(i + (c & 1), j + ((c >> 1) & 1), k + ((c >> 2) & 1)) for c in range(8)]
                tets.extend([corner[a], corner[b], corner[c], corner[d]] for a, b, c, d in _KUHN)
    tets = np.array(tets, dtype=np.int64)

    a, b, c, d = (points[tets[:, i]] for i in range(4))
    neg = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) < 0
    tets[neg, 2], tets[neg, 3] = tets[neg, 3].copy(), tets[neg, 2].copy()
    return points, tets


def write_msh(path: Path, points: np.ndarray, tets: np.ndarray) -> None:
    ones = np.ones(len(tets), dtype=np.int32)
    mesh = meshio.Mesh(points, [("tetra", tets)],
                       cell_data={"gmsh:physical": [ones], "gmsh:geometrical": [ones]})
    meshio.write(path, mesh, file_format="gmsh22", binary=False)


if __name__ == "__main__":
    import sys

    p, t = make_mat(1.0, 1.0, 0.008, 40, 40)
    write_msh(Path(sys.argv[1]), p, t)
    print(len(p), "verts", len(t), "tets")
