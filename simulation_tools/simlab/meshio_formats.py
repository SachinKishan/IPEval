"""Interchange formats between Python, PolyFEM output and the Unreal commandlet (positions in meters).

  *.tetmesh  (text)   rest tet mesh + outward surface triangles + named vertex groups
  *.tpf      (binary) per-frame vertex positions: 'TPF1', int32 num_verts, int32 num_frames,
                      float32 times[num_frames], float32 positions[num_frames][num_verts][3]
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class TetMesh:
    vertices: np.ndarray            # (n, 3) float64, meters
    tets: np.ndarray                # (m, 4) int32, positively oriented
    surface: np.ndarray             # (k, 3) int32, outward-facing
    groups: dict[str, np.ndarray] = field(default_factory=dict)


def orient_tets(vertices: np.ndarray, tets: np.ndarray) -> np.ndarray:
    a, b, c, d = (vertices[tets[:, i]] for i in range(4))
    vol = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)
    tets = tets.copy()
    neg = vol < 0
    tets[neg, 2], tets[neg, 3] = tets[neg, 3].copy(), tets[neg, 2].copy()
    return tets


def extract_surface(tets: np.ndarray) -> np.ndarray:
    """Boundary faces of a positively oriented tet mesh, wound outward."""
    a, b, c, d = tets.T
    faces = np.concatenate([
        np.stack([b, c, d], 1), np.stack([a, d, c], 1),
        np.stack([a, b, d], 1), np.stack([a, c, b], 1)])
    key = np.sort(faces, axis=1)
    _, inv, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    return faces[counts[inv.ravel()] == 1].astype(np.int32)


def write_tetmesh(path: Path, mesh: TetMesh) -> None:
    with open(path, "w") as f:
        f.write("TETMESH 1\nunits m\n")
        f.write(f"vertices {len(mesh.vertices)}\n")
        np.savetxt(f, mesh.vertices, fmt="%.9g")
        f.write(f"tets {len(mesh.tets)}\n")
        np.savetxt(f, mesh.tets, fmt="%d")
        f.write(f"surface {len(mesh.surface)}\n")
        np.savetxt(f, mesh.surface, fmt="%d")
        for name, idx in mesh.groups.items():
            f.write(f"group {name} {len(idx)}\n")
            f.write(" ".join(map(str, idx.tolist())) + "\n")


def read_tetmesh(path: Path) -> TetMesh:
    tokens = Path(path).read_text().split()
    pos = 0

    def take(n):
        nonlocal pos
        out = tokens[pos:pos + n]
        pos += n
        return out

    assert take(2) == ["TETMESH", "1"]
    take(2)  # units m
    groups = {}
    verts = tets = surf = None
    while pos < len(tokens):
        kind = take(1)[0]
        if kind == "group":
            name, n = take(2)
            groups[name] = np.array(take(int(n)), dtype=np.int32)
            continue
        n = int(take(1)[0])
        if kind == "vertices":
            verts = np.array(take(3 * n), dtype=np.float64).reshape(n, 3)
        elif kind == "tets":
            tets = np.array(take(4 * n), dtype=np.int32).reshape(n, 4)
        elif kind == "surface":
            surf = np.array(take(3 * n), dtype=np.int32).reshape(n, 3)
    return TetMesh(verts, tets, surf, groups)


def write_tpf(path: Path, times: np.ndarray, frames: np.ndarray) -> None:
    frames = np.asarray(frames, dtype="<f4")
    nf, nv, _ = frames.shape
    with open(path, "wb") as f:
        f.write(b"TPF1" + struct.pack("<ii", nv, nf))
        f.write(np.asarray(times, dtype="<f4").tobytes())
        f.write(frames.tobytes())


def read_tpf(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = Path(path).read_bytes()
    assert data[:4] == b"TPF1", f"{path} is not a TPF1 file"
    nv, nf = struct.unpack_from("<ii", data, 4)
    times = np.frombuffer(data, "<f4", nf, 12)
    frames = np.frombuffer(data, "<f4", nf * nv * 3, 12 + 4 * nf).reshape(nf, nv, 3)
    return times.astype(np.float64), frames.astype(np.float64)
