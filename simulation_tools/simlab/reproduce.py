"""Reproduce a dataset data point from its JSON: rebuild the mesh, rerun the simulation, and re-render it.

usage: python reproduce.py <data_point>/<name>.json [more.json ...] [--out reproduced] [--threads 8]

Handles cloth twist data points (solver "ipc" uses PolyFEM, "chaos_flesh_*" uses the Unreal TetTwistSim commandlet) and cloth
drape data points (scene_type "cloth_drape", PolyFEM; see drape.py).
The camera comes from render_config.json next to the JSON when present, otherwise a default view is used. Output goes to
<out>/<name>/ in the dataset layout: <name>.json, render_config.json, render_config/{frames,masks,labels.csv,video.mp4},
sim/sim.json, logs/. See simulation_tools/README.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import meshio
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from mesh_gen import make_mat, write_msh  # noqa: E402
from meshio_formats import TetMesh, extract_surface, orient_tets, read_tpf, write_tetmesh  # noqa: E402
from penetration import analyze_frame  # noqa: E402
from raster import camera_basis, render  # noqa: E402

PROJECT = Path(os.environ.get("TESTCV_PROJECT", Path(__file__).resolve().parents[1] / "unreal/TestCV"))
UE_EDITOR = Path(os.environ.get("UE_EDITOR", Path(os.environ.get("UE_ROOT", "/Users/Shared/Epic Games/UE_5.8")) /
                                "Engine/Binaries/Mac/UnrealEditor.app/Contents/MacOS/UnrealEditor"))
POLYFEM = Path(os.environ.get("POLYFEM_BIN", "PolyFEM_bin"))

RESOLUTION, SUPERSAMPLE, FPS = 512, 2, 25
IPC_ATTEMPTS = [(1, None), (2, 2000), (4, 4000)]  # (timestep divisor, Newton iteration limit)


def weld(points: np.ndarray, decimals: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Unique points in lexicographic order: the vertex order every simulator's frames use."""
    _, first, inverse = np.unique(np.round(points, decimals), axis=0, return_index=True, return_inverse=True)
    return first, inverse.ravel()


def build_mesh(scene: dict, d: Path) -> TetMesh:
    """Rebuild the cloth from the JSON. Writes sim/mat.msh for PolyFEM and sim/mesh.tetmesh for Unreal."""
    (lx, ly), h, (nx, ny) = scene["cloth"]["size_m"], scene["cloth"]["thickness_m"], scene["cloth"]["cells"]
    points, tets = make_mat(lx, ly, h, nx, ny)
    write_msh(d / "sim/mat.msh", points, tets)
    first, inverse = weld(points)
    verts = points[first]
    t = orient_tets(verts, inverse[tets].astype(np.int32))
    groups = {"clampPos": np.nonzero(verts[:, 0] >= lx / 2 - 1e-6)[0].astype(np.int32),
              "clampNeg": np.nonzero(verts[:, 0] <= -lx / 2 + 1e-6)[0].astype(np.int32)}
    mesh = TetMesh(verts, t, extract_surface(t), groups)
    write_tetmesh(d / "sim/mesh.tetmesh", mesh)
    return mesh


def polyfem_config(scene: dict) -> dict:
    """PolyFEM input built from the JSON's top-level fields, so editing cloth, material, twist or timing changes IPC the
    same way it changes Unreal. Contact, solver and output options come from solver_settings. No gravity: the cloth
    scenes don't use it, and the Unreal commandlet has none."""
    lx = scene["cloth"]["size_m"][0]
    omega, material = scene["twist"]["omega_rad_s"], scene["material"]

    def rotation(w):  # rigid rotation of a clamp about the x axis, as a displacement
        if w == 0:
            return [0, 0, 0]
        a = f"({w!r})*t"
        return [0, f"y*cos({a})-z*sin({a})-y", f"y*sin({a})+z*cos({a})-z"]

    config = json.loads(json.dumps(scene["solver_settings"]))
    config["geometry"] = [{"mesh": "../mat.msh", "volume_selection": 1,
                           "surface_selection": [{"id": 1, "axis": 1, "position": lx / 2 - 1e-6},
                                                 {"id": 3, "axis": -1, "position": -lx / 2 + 1e-6}]}]
    config["time"] = {"tend": scene["max_time"], "dt": scene["timestep"]}
    config["boundary_conditions"] = {"rhs": [0, 0, 0],
                                     "dirichlet_boundary": [{"id": 1, "value": rotation(omega["x_max"])},
                                                            {"id": 3, "value": rotation(omega["x_min"])}]}
    config["materials"] = [{"id": 1, "type": material["model"], "E": material["E"], "nu": material["nu"], "rho": material["rho"]}]
    return config


def run_polyfem(config: dict, work: Path, rest: np.ndarray, d: Path, threads: int) -> tuple[np.ndarray, np.ndarray]:
    """Run PolyFEM on config inside work (inputs already there), converting and deleting each raw step file as it appears
    (raw output is about 1 GB per scene). Retries with smaller timesteps if Newton fails; frames stay at config's dt."""
    frame_dt = config["time"]["dt"]
    for attempt, (divisor, newton) in enumerate(IPC_ATTEMPTS):
        attempt_config = json.loads(json.dumps(config))
        attempt_config["time"]["dt"] = frame_dt / divisor
        if newton:
            attempt_config["solver"]["nonlinear"]["max_iterations"] = newton
        (work / "polyfem.json").write_text(json.dumps(attempt_config, indent=2))
        shutil.rmtree(work / "out", ignore_errors=True)
        (work / "out").mkdir()
        frames, order = {}, None

        def drain(final: bool) -> None:
            nonlocal order
            steps = sorted(int(m[1]) for p in work.glob("out/step_*.vtu") if (m := re.fullmatch(r"step_(\d+)", p.stem)))
            for step in steps if final else steps[:-1]:  # the newest file may still be being written
                path = work / f"out/step_{step}.vtu"
                m = meshio.read(path)
                if order is None:
                    cloth = np.unique(m.cells_dict["tetra"])  # obstacles, if written to the same file, have no tets
                    order = cloth[weld(m.points[cloth])[0]]
                    assert np.allclose(m.points[order], rest, atol=1e-6), "IPC vertex order does not match the mesh"
                frames[step] = (m.points + m.point_data["displacement"])[order]
                path.unlink()
                path.with_suffix(".vtm").unlink(missing_ok=True)

        with open(d / "logs/sim.log", "a") as log:
            process = subprocess.Popen([str(POLYFEM), "-j", "polyfem.json", "-o", "out", "--max_threads", str(threads), "--log_level", "info"],
                                       cwd=work, stdout=log, stderr=subprocess.STDOUT)
            while process.poll() is None:
                time.sleep(2)
                drain(final=False)
        if process.returncode == 0:
            drain(final=True)
            shutil.rmtree(work)
            keep = [s for s in sorted(frames) if s % divisor == 0]
            return np.array([s * attempt_config["time"]["dt"] for s in keep]), np.stack([frames[s] for s in keep])
    raise RuntimeError(f"PolyFEM failed after {len(IPC_ATTEMPTS)} attempts")


def run_ipc(scene: dict, mesh: TetMesh, d: Path, threads: int) -> tuple[np.ndarray, np.ndarray]:
    work = d / "sim/polyfem"
    work.mkdir()
    return run_polyfem(polyfem_config(scene), work, mesh.vertices, d, threads)


def run_unreal(scene: dict, d: Path) -> tuple[np.ndarray, np.ndarray]:
    tpf = (d / "sim/frames.tpf").resolve()
    omega, material = scene["twist"]["omega_rad_s"], scene["material"]
    args = [str(PROJECT / "TestCV.uproject"), "-run=TetTwistSim", f"-Mesh={(d / 'sim/mesh.tetmesh').resolve()}", f"-Out={tpf}",
            f"-Duration={scene['max_time']}", f"-FrameDt={scene['timestep']}", f"-E={material['E']}", f"-Nu={material['nu']}",
            f"-Rho={material['rho']}", f"-OmegaPos={omega['x_max']}", f"-OmegaNeg={omega['x_min']}",
            *scene["solver_settings"]["commandlet_args"], "-unattended", "-nopause", "-nullrhi", "-stdout"]
    with open(d / "logs/sim.log", "a") as log:
        subprocess.run([str(UE_EDITOR), *args], stdout=log, stderr=subprocess.STDOUT)  # engine warnings can give a non-zero exit
    if not tpf.exists():
        raise RuntimeError("Unreal did not write any frames; see logs/sim.log")
    times, frames = read_tpf(tpf)
    tpf.unlink()
    tpf.with_suffix(".json").unlink(missing_ok=True)
    expected = int(round(scene["max_time"] / scene["timestep"])) + 1
    if len(frames) != expected:
        raise RuntimeError(f"Unreal wrote {len(frames)} of {expected} frames; see logs/sim.log")
    return times, frames


def default_config(scene: dict) -> dict:
    radius = 0.5 * float(np.hypot(*scene["cloth"]["size_m"]))
    distance = 4 * radius
    return {"camera": {"elevation_deg": 25.0, "azimuth_deg": 300.0, "azimuth_end_deg": 300.0, "distance_m": round(distance, 4),
                       "focal_px": round(0.5 * RESOLUTION * distance / (1.6 * radius), 3), "look_at": [0, 0, 0], "up": [0, 0, 1],
                       "projection": "perspective"},
            "resolution": [RESOLUTION, RESOLUTION], "supersample": SUPERSAMPLE, "fps": FPS,
            "mask": "white = pixels showing a violating triangle, black = everything else"}


def violating_triangles(record: dict, mesh: TetMesh) -> np.ndarray:
    """Crossing surface triangles, plus surface triangles sharing an edge with an inverted tet."""
    ids = record["tris"]
    if len(record["inverted_ids"]):
        member = np.zeros((len(record["inverted_ids"]), len(mesh.vertices)), bool)
        member[np.arange(len(member))[:, None], mesh.tets[record["inverted_ids"]]] = True
        ids = np.union1d(ids, np.nonzero((member[:, mesh.surface].sum(2) >= 2).any(0))[0]).astype(np.int32)
    return ids


def render_all(times: np.ndarray, frames: np.ndarray, mesh: TetMesh, config: dict, d: Path) -> list:
    out = d / "render_config"
    (out / "frames").mkdir(parents=True)
    (out / "masks").mkdir()
    cam, size = config["camera"], config["resolution"][0]
    rows = []
    for k, (t, x) in enumerate(zip(times, frames)):
        record = analyze_frame(x, mesh.surface, mesh.tets, t)
        bad = violating_triangles(record, mesh)
        u = k / max(1, len(frames) - 1)
        azimuth = cam["azimuth_deg"] + u * (cam["azimuth_end_deg"] - cam["azimuth_deg"])
        image, mask, _ = render(x, mesh.surface, camera_basis(cam["elevation_deg"], azimuth, cam["distance_m"]),
                                cam["focal_px"], size, config["supersample"], bad)
        label = "INTERSECT" if len(bad) else "OK"
        name = f"frame_{k + 1:04d}_{label}.png"
        Image.fromarray(image).save(out / "frames" / name)
        Image.fromarray((mask * 255).astype(np.uint8)).save(out / "masks" / name)
        rows.append([k + 1, label, int(mask.any()), int(mask.sum())])
    with open(out / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_index", "label", "violation_visible", "visible_violation_pixels"])
        w.writerows(rows)
    with tempfile.TemporaryDirectory() as tmp:
        for k, png in enumerate(sorted((out / "frames").glob("frame_*.png"))):
            Path(tmp, f"f{k:04d}.png").symlink_to(png.resolve())
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(config["fps"]), "-i", f"{tmp}/f%04d.png",
                        "-pix_fmt", "yuv420p", "-c:v", "libx264", str(out / "video.mp4")], check=True)
    return rows


def reproduce(path: Path, out_root: Path, threads: int) -> None:
    scene = json.loads(path.read_text())
    name = path.stem
    d = out_root / name
    if d.exists():
        shutil.rmtree(d)
    (d / "sim").mkdir(parents=True)
    (d / "logs").mkdir()
    shutil.copy(path, d / path.name)

    source_config = path.parent / "render_config.json"
    config = json.loads(source_config.read_text()) if source_config.exists() else {}
    if "focal_px" not in config.get("camera", {}):
        config = default_config(scene)
    (d / "render_config.json").write_text(json.dumps(config, indent=4))

    if scene.get("scene_type") == "cloth_drape":
        import drape
        start = time.time()
        rows, wall = drape.reproduce(scene, d, config, threads)
        print(f"{name}: {len(rows)} frames, {sum(r[1] != 'OK' for r in rows)} with interpenetration, simulation {wall:.0f}s", flush=True)
        return

    start = time.time()
    mesh = build_mesh(scene, d)
    times, frames = run_ipc(scene, mesh, d, threads) if scene["solver"] == "ipc" else run_unreal(scene, d)
    wall = time.time() - start
    (d / "sim/sim.json").write_text(json.dumps({
        "args": {"scene": scene, "units": "meters"},
        "mesh": {"rest_vertices": np.round(mesh.vertices, 7).tolist(), "tets": mesh.tets.tolist(),
                 "surface_triangles": mesh.surface.tolist(),
                 "clamped_vertices": {"x_max": mesh.groups["clampPos"].tolist(), "x_min": mesh.groups["clampNeg"].tolist()}},
        "animation": {"state_sequence": [{"time": round(float(t), 5), "vertices": np.round(x, 6).tolist()} for t, x in zip(times, frames)]},
        "stats": {"num_frames": len(times), "wall_seconds": round(wall, 2), "num_vertices": len(mesh.vertices), "num_tets": len(mesh.tets)},
    }))
    (d / "sim/mat.msh").unlink()
    (d / "sim/mesh.tetmesh").unlink()

    rows = render_all(times, frames, mesh, config, d)
    (d / "logs/render_render_config.log").write_text(
        f"[render] {len(rows)} frames, {sum(r[1] != 'OK' for r in rows)} with violations, {sum(r[2] for r in rows)} with visible violations\n")
    (d / ".done").touch()
    print(f"{name}: {len(rows)} frames, {sum(r[1] != 'OK' for r in rows)} with violations, simulation {wall:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("json", type=Path, nargs="+", help="data point JSON files, <data_point>/<name>.json")
    ap.add_argument("--out", type=Path, default=Path("reproduced"))
    ap.add_argument("--threads", type=int, default=8, help="PolyFEM threads")
    args = ap.parse_args()
    for path in args.json:
        scene = json.loads(path.read_text())
        if not {"solver", "cloth"} <= scene.keys():  # e.g. render_config.json picked up by a */*.json wildcard
            print(f"skipping {path.name}: not a data point JSON", flush=True)
            continue
        reproduce(path.resolve(), args.out.resolve(), args.threads)


if __name__ == "__main__":
    main()
