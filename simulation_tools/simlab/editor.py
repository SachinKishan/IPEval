"""Local web editor for data point JSONs: pick a data point, edit its parameters, run reproduce.py, watch the result.

usage: python editor.py <dataset_dir> [more dirs ...] [--work editor_runs] [--port 8765]

Opens http://127.0.0.1:<port> in your browser. Edited JSONs are saved to <work>/<run name>/inputs/ (with the source
render_config.json, for the camera) and simulated into <work>/<run name>/output/. The server only listens on localhost
and only serves files inside the dataset dirs and the work dir.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).parent))
from reproduce import POLYFEM, PROJECT, UE_EDITOR  # noqa: E402

HERE = Path(__file__).resolve().parent
# Fields shared by every member of a triplet (the scene itself); solver_settings stays per member.
SHARED_FIELDS = ["cloth", "material", "twist", "max_time", "timestep"]


class Editor:
    def __init__(self, roots: list[Path], work: Path):
        self.roots, self.work = roots, work
        self.lock = threading.Lock()
        self.job: dict | None = None

    # ------------------------------------------------------------------ data points

    def allowed(self, path: Path) -> bool:
        path = path.resolve()
        return any(path.is_relative_to(r) for r in [*self.roots, self.work])

    def points(self) -> list[dict]:
        found = []
        for root in self.roots:
            for d in sorted(p for p in root.iterdir() if p.is_dir()):
                spec = d / f"{d.name}.json"
                if not spec.exists():
                    continue
                try:
                    scene = json.loads(spec.read_text())
                except json.JSONDecodeError:
                    continue
                if "solver" in scene:
                    found.append({"name": d.name, "path": str(spec), "root": root.name, "solver": scene["solver"],
                                  "kind": scene.get("scene_type", "cloth_twist"),
                                  "triplet": scene.get("triplet", {}).get("id")})
        return found

    def load(self, path: Path) -> dict:
        if not self.allowed(path):
            raise PermissionError(path)
        config = path.parent / "render_config.json"
        return {"scene": json.loads(path.read_text()),
                "render_config": json.loads(config.read_text()) if config.exists() else None}

    def environment(self) -> dict:
        def which(p: Path) -> bool:
            return p.exists() or shutil.which(str(p)) is not None
        built = any((PROJECT / "Binaries").glob("*/*")) if (PROJECT / "Binaries").exists() else False
        return {"polyfem": {"path": str(POLYFEM), "ok": which(POLYFEM)},
                "unreal": {"path": str(UE_EDITOR), "ok": UE_EDITOR.exists()},
                "project_built": {"path": str(PROJECT), "ok": built},
                "ffmpeg": {"path": "ffmpeg", "ok": shutil.which("ffmpeg") is not None}}

    # ------------------------------------------------------------------ runs

    def start(self, request: dict) -> dict:
        with self.lock:
            if self.job and self.job["state"] == "running":
                raise RuntimeError("A run is already in progress")
            source = Path(request["source"])
            if not self.allowed(source):
                raise PermissionError(source)
            run_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", request.get("run_name") or "").strip("_") or time.strftime("edit_%Y%m%d_%H%M%S")
            run_dir = self.work / run_name
            if run_dir.exists():
                shutil.rmtree(run_dir)
            inputs = run_dir / "inputs"
            edited = request["scene"]

            # Which data points to run: the edited one, or every triplet member with the shared fields applied.
            targets = [(source, edited)]
            if request.get("whole_triplet") and edited.get("triplet"):
                targets = []
                for member in edited["triplet"]["members"]:
                    member_path = source.parent.parent / member / f"{member}.json"
                    if member_path.resolve() == source.resolve():
                        targets.append((source, edited))
                    elif member_path.exists():
                        scene = json.loads(member_path.read_text())
                        scene.update({k: edited[k] for k in SHARED_FIELDS if k in edited})
                        targets.append((member_path, scene))

            jsons = []
            for src, scene in targets:
                d = inputs / src.parent.name
                d.mkdir(parents=True)
                (d / src.name).write_text(json.dumps(scene, indent=4))
                config = request.get("render_config") or (json.loads((src.parent / "render_config.json").read_text())
                                                          if (src.parent / "render_config.json").exists() else None)
                if config:
                    (d / "render_config.json").write_text(json.dumps(config, indent=4))
                jsons.append(str(d / src.name))

            log = run_dir / "editor.log"
            command = [sys.executable, str(HERE / "reproduce.py"), *jsons, "--out", str(run_dir / "output")]
            handle = open(log, "w")
            process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, cwd=run_dir)
            self.job = {"state": "running", "run": run_name, "dir": run_dir, "log": log, "process": process,
                        "names": [Path(j).stem for j in jsons], "started": time.time(), "handle": handle}
            return {"run": run_name, "points": self.job["names"]}

    def status(self) -> dict:
        with self.lock:
            job = self.job
            if not job:
                return {"state": "idle"}
            if job["state"] == "running" and job["process"].poll() is not None:
                job["handle"].close()
                job["state"] = "finished" if job["process"].returncode == 0 else "failed"
                job["ended"] = time.time()
            outputs = []
            for name in job["names"]:
                d = job["dir"] / "output" / name
                entry = {"name": name, "done": (d / ".done").exists(),
                         "frames_rendered": len(list((d / "render_config/frames").glob("*.png"))) if (d / "render_config/frames").exists() else 0}
                labels = d / "render_config/labels.csv"
                if entry["done"] and labels.exists():
                    rows = [line.split(",") for line in labels.read_text().splitlines()[1:]]
                    entry.update(frames=len(rows), violating=sum(r[1] != "OK" for r in rows), visible=sum(r[2] == "1" for r in rows),
                                 video=str(d / "render_config/video.mp4"), folder=str(d))
                sim_log = d / "logs/sim.log"
                if sim_log.exists():
                    tail = sim_log.read_text(errors="ignore").splitlines()[-1:]
                    entry["sim_log"] = tail[0][-160:] if tail else ""
                outputs.append(entry)
            text = job["log"].read_text(errors="ignore") if job["log"].exists() else ""
            return {"state": job["state"], "run": job["run"], "folder": str(job["dir"]),
                    "elapsed": round((job.get("ended") or time.time()) - job["started"]), "log": text[-6000:], "outputs": outputs}

    def stop(self) -> dict:
        with self.lock:
            if self.job and self.job["state"] == "running":
                self.job["process"].terminate()
                self.job["state"] = "stopped"
            return {"ok": True}


def make_handler(editor: Editor):
    page = (HERE / "editor.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code: int, body, kind="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlparse(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path == "/":
                    self.reply(200, page, "text/html; charset=utf-8")
                elif url.path == "/api/points":
                    self.reply(200, {"points": editor.points(), "env": editor.environment(), "work": str(editor.work)})
                elif url.path == "/api/point":
                    self.reply(200, editor.load(Path(query["path"])))
                elif url.path == "/api/status":
                    self.reply(200, editor.status())
                elif url.path == "/file":
                    path = Path(query["path"])
                    if not editor.allowed(path) or not path.is_file():
                        return self.reply(404, {"error": "not found"})
                    kind = {".mp4": "video/mp4", ".png": "image/png", ".json": "application/json", ".csv": "text/csv"}.get(path.suffix, "application/octet-stream")
                    self.reply(200, path.read_bytes(), kind)
                else:
                    self.reply(404, {"error": "not found"})
            except Exception as e:  # report errors to the page instead of dropping the connection
                self.reply(400, {"error": f"{type(e).__name__}: {e}"})

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if self.path == "/api/run":
                    self.reply(200, editor.start(body))
                elif self.path == "/api/stop":
                    self.reply(200, editor.stop())
                else:
                    self.reply(404, {"error": "not found"})
            except Exception as e:
                self.reply(400, {"error": f"{type(e).__name__}: {e}"})

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", type=Path, nargs="+", help="dataset folders containing data point folders")
    ap.add_argument("--work", type=Path, default=Path("editor_runs"), help="where edited inputs and outputs go")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    args.work = args.work.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    editor = Editor([d.resolve() for d in args.datasets], args.work)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(editor))
    url = f"http://127.0.0.1:{args.port}"
    print(f"Editor running at {url} (Ctrl+C to stop). Runs go to {args.work}", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
