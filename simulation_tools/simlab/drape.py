"""Cloth drape data points: a cloth falls onto a tile holding objects; each object either collides with the cloth or lets it
pass through (collide=false). Called by reproduce.py for JSONs with "scene_type": "cloth_drape".

Objects with collide=false are left out of the PolyFEM simulation (IPC contact applies to everything simulated) and only
drawn at render time. Labels and masks mark cloth triangles that cross an object, the tile, or the cloth itself.
"""
from __future__ import annotations

import csv
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

from mesh_gen import make_mat, write_msh
from meshio_formats import extract_surface, orient_tets
from penetration import analyze_frame
from raster import camera_basis, project, render
from reproduce import run_polyfem, weld

CLOTH_RGB = [0.62, 0.68, 0.76]
TILE_RGB = [0.82, 0.81, 0.78]
BOX_FACES = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def icosphere(center, radius: float, levels: int = 3) -> tuple[np.ndarray, np.ndarray]:
    t = (1 + 5 ** 0.5) / 2
    v = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
         [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]
    f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
         [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]]
    v = [np.array(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(levels):
        mid, finer = {}, []

        def midpoint(a, b):
            key = (min(a, b), max(a, b))
            if key not in mid:
                p = v[a] + v[b]
                v.append(p / np.linalg.norm(p))
                mid[key] = len(v) - 1
            return mid[key]
        for a, b, c in f:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            finer += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        f = finer
    return np.array(v) * radius + np.asarray(center, float), np.array(f)


def object_mesh(o: dict) -> tuple[np.ndarray, np.ndarray]:
    if o["type"] == "sphere":
        return icosphere(o["center"], o["radius"])
    hx, hy, hz = o["half_extents"]
    v = np.array([[x, y, z] for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)])
    a = np.radians(o.get("yaw_deg", 0.0))
    return v @ np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]]) + o["center"], BOX_FACES


def tile_mesh(scene: dict) -> tuple[np.ndarray, np.ndarray]:
    s, h = scene["tile"]["size_m"] / 2, scene["tile"]["height_m"]
    return np.array([[-s, -s, h], [s, -s, h], [s, s, h], [-s, s, h]]), np.array([[0, 1, 2], [0, 2, 3]])


def write_obj(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    with open(path, "w") as out:
        out.writelines(f"v {x:.9g} {y:.9g} {z:.9g}\n" for x, y, z in verts)
        out.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in faces)


def cloth_mesh(scene: dict):
    """Unwelded points/tets for PolyFEM's .msh, plus the welded mesh (vertex order of every frame)."""
    (lx, ly), h, (nx, ny) = scene["cloth"]["size_m"], scene["cloth"]["thickness_m"], scene["cloth"]["cells"]
    points, tets = make_mat(lx, ly, h, nx, ny)
    points = points + [0, 0, scene["cloth"]["drop_height_m"]]
    first, inverse = weld(points)
    verts = points[first]
    t = orient_tets(verts, inverse[tets].astype(np.int32))
    return points, tets, verts, t, extract_surface(t)


def polyfem_config(scene: dict) -> dict:
    """PolyFEM input from the JSON's top-level fields; contact, solver and output options come from solver_settings."""
    config = json.loads(json.dumps(scene["solver_settings"]))
    config["geometry"] = [{"mesh": "mat.msh", "volume_selection": 1}, {"mesh": "tile.obj", "is_obstacle": True}]
    config["geometry"] += [{"mesh": f"object_{o['id']}.obj", "is_obstacle": True} for o in scene["objects"] if o["collide"]]
    config["time"] = {"tend": scene["max_time"], "dt": scene["timestep"]}
    config["boundary_conditions"] = {"rhs": [-g if g else 0 for g in scene["gravity"]]}
    material = scene["material"]
    config["materials"] = [{"id": 1, "type": material["model"], "E": material["E"], "nu": material["nu"], "rho": material["rho"]}]
    config["contact"] = {**config.get("contact", {}), "enabled": True, "friction_coefficient": scene["friction"]}
    return {k: config[k] for k in ("geometry", "time", "boundary_conditions", "materials", "contact", "solver", "output")}


def reproduce(scene: dict, d: Path, config: dict, threads: int) -> tuple[list, float]:
    """Simulate and render one drape data point into d (sim/, render_config/, logs/ already created by reproduce.py)."""
    points, tets, verts, cloth_tets, cloth_surface = cloth_mesh(scene)
    work = d / "sim/polyfem"
    work.mkdir()
    write_msh(work / "mat.msh", points, tets)
    write_obj(work / "tile.obj", *tile_mesh(scene))
    for o in scene["objects"]:
        if o["collide"]:
            write_obj(work / f"object_{o['id']}.obj", *object_mesh(o))
    start = time.time()
    times, frames = run_polyfem(polyfem_config(scene), work, verts, d, threads)
    wall = time.time() - start

    # Static geometry after the cloth: tile, then every object (colliding or not), each with its own color.
    statics = [tile_mesh(scene)] + [object_mesh(o) for o in scene["objects"]]
    owners = [-1] + [o["id"] for o in scene["objects"]]
    colors = [TILE_RGB] + [o["color"] for o in scene["objects"]]
    n_cloth = len(verts)
    static_v, static_f, tri_owner, tri_rgb, offset = [], [], [-2] * len(cloth_surface), [CLOTH_RGB] * len(cloth_surface), n_cloth
    for (v, f), owner, rgb in zip(statics, owners, colors):
        static_v.append(v); static_f.append(f + offset); offset += len(v)
        tri_owner += [owner] * len(f); tri_rgb += [rgb] * len(f)
    static_v = np.vstack(static_v)
    all_tris = np.vstack([cloth_surface, *static_f]).astype(np.int32)
    tri_owner, tri_rgb = np.array(tri_owner), np.array(tri_rgb, float)
    is_cloth = tri_owner == -2

    out = d / "render_config"
    (out / "frames").mkdir(parents=True)
    (out / "masks").mkdir()
    cam, size = config["camera"], config["resolution"][0]
    rows, clipped = [], 0
    for k, (t, x) in enumerate(zip(times, frames)):
        x_all = np.vstack([x, static_v])
        record = analyze_frame(x_all, all_tris, cloth_tets, t)
        pairs = record["pair_ids"]
        a_cloth, b_cloth = is_cloth[pairs[:, 0]], is_cloth[pairs[:, 1]]
        keep = a_cloth | b_cloth  # ignore objects and the tile touching each other
        pairs, a_cloth, b_cloth = pairs[keep], a_cloth[keep], b_cloth[keep]
        hit = sorted({int(tri_owner[p[1]] if ac else tri_owner[p[0]]) for p, ac, bc in zip(pairs, a_cloth, b_cloth) if ac != bc})
        violating = np.unique(np.concatenate([pairs[a_cloth, 0], pairs[b_cloth, 1]])) if len(pairs) else np.zeros(0, np.int64)
        if record["inverted_tets"]:
            member = np.zeros((record["inverted_tets"], n_cloth), bool)
            member[np.arange(record["inverted_tets"])[:, None], cloth_tets[record["inverted_ids"]]] = True
            violating = np.union1d(violating, np.nonzero((member[:, cloth_surface].sum(2) >= 2).any(0))[0])
        u = k / max(1, len(frames) - 1)
        basis = camera_basis(cam["elevation_deg"], cam["azimuth_deg"] + u * (cam["azimuth_end_deg"] - cam["azimuth_deg"]), cam["distance_m"])
        image, mask, _ = render(x_all, all_tris, basis, cam["focal_px"], size, config["supersample"], violating, tri_rgb)
        p = project(x, *basis, cam["focal_px"], size)
        clipped += int(((p[:, :2] < 0) | (p[:, :2] >= size)).any())
        label = "INTERSECT" if len(violating) else "OK"
        name = f"frame_{k + 1:04d}_{label}.png"
        Image.fromarray(image).save(out / "frames" / name)
        Image.fromarray((mask * 255).astype(np.uint8)).save(out / "masks" / name)
        rows.append([k + 1, label, int(mask.any()), int(mask.sum()), ";".join(str(h) for h in hit if h >= 0)])

    with open(out / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_index", "label", "violation_visible", "visible_violation_pixels", "penetrated_objects"])
        w.writerows(rows)
    with tempfile.TemporaryDirectory() as tmp:
        for k, png in enumerate(sorted((out / "frames").glob("frame_*.png"))):
            Path(tmp, f"f{k:04d}.png").symlink_to(png.resolve())
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(config["fps"]), "-i", f"{tmp}/f%04d.png",
                        "-pix_fmt", "yuv420p", "-c:v", "libx264", str(out / "video.mp4")], check=True)

    (d / "sim/sim.json").write_text(json.dumps({
        "args": {"scene": scene, "units": "meters"},
        "mesh": {"rest_vertices": np.round(verts, 7).tolist(), "tets": cloth_tets.tolist(), "surface_triangles": cloth_surface.tolist()},
        "tile": {"vertices": statics[0][0].tolist(), "triangles": statics[0][1].tolist()},
        "objects": [{"id": o["id"], "collide": o["collide"], "vertices": np.round(v, 6).tolist(), "triangles": f.tolist()}
                    for o, (v, f) in zip(scene["objects"], statics[1:])],
        "animation": {"state_sequence": [{"time": round(float(t), 5), "vertices": np.round(x, 6).tolist()} for t, x in zip(times, frames)]},
        "stats": {"num_frames": len(times), "wall_seconds": round(wall, 2), "num_vertices": n_cloth, "num_tets": len(cloth_tets)},
    }))
    collide_hits = sorted({int(h) for r in rows for h in r[4].split(";") if h and next(o for o in scene["objects"] if o["id"] == int(h))["collide"]})
    (d / "logs/render_render_config.log").write_text(
        f"[render] {len(rows)} frames, {sum(r[1] != 'OK' for r in rows)} with interpenetration, {sum(r[2] for r in rows)} visible, "
        f"{clipped} with cloth outside the frame; colliding objects penetrated: {collide_hits or 'none'}\n")
    (d / ".done").touch()
    return rows, wall
