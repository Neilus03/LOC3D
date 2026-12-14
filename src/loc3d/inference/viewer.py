"""Single-user loopback viewer. No cloud services or remote JavaScript."""
from __future__ import annotations

import json
import secrets
import tempfile
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.resources import files
from pathlib import Path

import numpy as np

from loc3d.registry import catalog
from .api import Session, save_result, room, room_clicks
from .scene import load_scene


class Viewer:
    def __init__(self, scene, mode):
        self.initial = mode
        self.session = None
        self.change(scene)

    def change(self, scene):
        if scene.normals is None:
            raise ValueError("Supply oriented unit normals as well as RGB")
        self.scene = scene
        self.result = self.session = None
        # A preview is only a rendering index. Inference uses every point.
        self.info, self.ids = scene.preview(limit=90000)
        self.info.update(modes=[{"mode": m.mode, "model": m.id} for m in catalog().values()],
                         mode=self.initial, example=scene.sha256 == room().sha256)
        return self.info

    def predict(self, request):
        mode = request["mode"]
        clicks = request.get("clicks", [])
        threshold = float(request.get("threshold", .5))
        if request.get("example"):
            if not self.info["example"]:
                raise ValueError("Load the example room first")
            clicks = room_clicks()[:1 if mode == "features" else 3]
        if self.session is None or self.session.model.mode != mode:
            self.session = self.result = None
            self.session = Session(self.scene, mode)
        self.result = self.session.predict(clicks, threshold)
        self.clicks = clicks
        result = dict(clicks=clicks, markers=[self.scene.points[c["point_index"]].tolist() for c in clicks])
        for key in ("labels", "pca", "similarity"):
            if key in self.result:
                data = self.result[key][self.ids]
                result[key] = data.round(4).tolist() if key == "similarity" else data.tolist()
        if "scores" in self.result:
            result["objects"] = len(np.unique(result["labels"])) - int(0 in result["labels"])
        return result

    def export(self):
        if self.result is None:
            raise ValueError("Run inference before exporting")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prediction.npz"
            save_result(path, self.result, self.scene, self.clicks)
            return path.read_bytes()


STATIC = {"/": ("index.html", "text/html"), "/viewer.mjs": ("viewer.mjs", "text/javascript"),
          "/viewer.css": ("viewer.css", "text/css")}


def handler(viewer):
    token = secrets.token_hex(24)

    class Handler(BaseHTTPRequestHandler):
        def respond(self, payload, mime="application/json", status=200):
            if not isinstance(payload, bytes):
                payload = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; object-src 'none'")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def allowed(self):
            return self.headers.get("Host", "").split(":")[0] in ("localhost", "127.0.0.1")

        def do_GET(self):
            if not self.allowed():
                return self.respond({}, status=403)
            if self.path in STATIC:
                name, mime = STATIC[self.path]
                data = files("loc3d.inference").joinpath("static", name).read_bytes()
                return self.respond(data, mime)
            if self.path == "/scene":
                return self.respond(dict(viewer.info, token=token))
            return self.respond({}, status=404)

        def do_POST(self):
            if not self.allowed() or self.headers.get("X-LOC3D") != token:
                return self.respond({}, status=403)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 <= size <= (128 * 1024**2 if self.path == "/upload" else 65536):
                    raise ValueError("Input exceeds the viewer size limit")
                data = self.rfile.read(size)
                if self.path == "/predict":
                    return self.respond(viewer.predict(json.loads(data)))
                if self.path == "/upload":
                    return self.respond(viewer.change(load_scene(data, filename=self.headers["X-Name"])))
                if self.path == "/room":
                    return self.respond(viewer.change(room()))
                if self.path == "/export":
                    return self.respond(viewer.export(), "application/octet-stream")
                return self.respond({}, status=404)
            except (ConnectionError, BrokenPipeError):
                return
            except Exception as error:
                self.respond({"error": str(error)}, status=400)

    return Handler


def serve(scene, mode, port, open_browser):
    with HTTPServer(("127.0.0.1", port), handler(Viewer(scene, mode))) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"LOC3D viewer • {url} • Ctrl+C to stop", flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
