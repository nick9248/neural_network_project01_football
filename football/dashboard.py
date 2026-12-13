"""Live dashboard backend.

Two things run next to training, each in its own thread:
  * an HTTP server that hands the browser the current state as JSON, and
  * the "showcase": ONE game played at watchable speed with a CPU copy of the latest
    actor, recording every neuron's value on every step so the page can draw them.

Training calls Dashboard.publish() after every iteration with the new weights.
"""
import json
import math
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import torch

from .env import ACT_LABELS, KICK_DEADZONE, KICK_REACH, OBS_LABELS, FootballEnv
from .model import ActorCritic

WEB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web")
STEPS_PER_SEC = 20          # one env step = 0.05 s of game time, so 20/s is real time
PAUSE_AFTER_EPISODE = 0.8   # seconds to show "GOAL!" before the next game
CONTENT_TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}
LINEAR_LAYERS = (0, 2, 4)   # positions of the Linear layers inside each Sequential network


def clean(x):
    """JSON has no NaN. Turn NaN/inf into None, recursively."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x


def rounded(t, decimals=6):
    return torch.round(t * 10 ** decimals) / 10 ** decimals


class Dashboard:
    def __init__(self, model, port=8800, baseline=None, steps_per_iter=0):
        self.port = port
        self.baseline = baseline            # goal rate of a random player, drawn as a dashed line
        self.steps_per_iter = steps_per_iter
        self.lock = threading.Lock()
        self.history = []                   # one dict per training iteration (history[i]["iter"] == i+1)
        self.weights = None
        self.weights_version = 0
        self.deterministic = False          # showcase: False = sample actions like training does
        self.showcase_stats = {"games": 0, "goals": 0}
        self.frame = None
        self.frame_id = 0

        self.model = ActorCritic()          # CPU copy used only by the showcase
        self.env = FootballEnv(1, device="cpu", seed=7)
        self.publish(model)                 # show the untrained network right away

        handler = type("Handler", (_Handler,), {"dashboard": self})
        self.server = ThreadingHTTPServer(("127.0.0.1", port), handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        threading.Thread(target=self._showcase_loop, daemon=True).start()

    # ------------------------------------------------------- called by training
    def publish(self, model, row=None, before=None):
        """New weights (and optionally a finished iteration's log row).
        `before` = the weights before that iteration, so we can show what changed."""
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        with self.lock:
            self.model.load_state_dict(state)
            self.weights = self._export(state, before)
            self.weights_version += 1
            if row is not None:
                self.history.append(clean(row))

    @staticmethod
    def _export(state, before):
        out = {}
        for net in ("actor", "critic"):
            layers = []
            for i in LINEAR_LAYERS:
                w = state[f"{net}.{i}.weight"]
                dw = w - before[f"{net}.{i}.weight"].cpu() if before else torch.zeros_like(w)
                layers.append({"w": rounded(w).tolist(), "dw": rounded(dw, 7).tolist(),
                               "b": rounded(state[f"{net}.{i}.bias"]).tolist()})
            out[net] = layers
        return out

    # --------------------------------------------------------- called by the web
    def state(self, since):
        with self.lock:
            return {
                "rows": self.history[since:],
                "frame": self.frame,
                "frame_id": self.frame_id,
                "weights_version": self.weights_version,
                "showcase": dict(self.showcase_stats),
                "deterministic": self.deterministic,
                "baseline": self.baseline,
                "steps_per_iter": self.steps_per_iter,
                "obs_labels": OBS_LABELS,
                "act_labels": ACT_LABELS,
            }

    def weights_json(self):
        with self.lock:
            return {"version": self.weights_version, "nets": self.weights}

    # ---------------------------------------------------------------- showcase
    def _showcase_loop(self):
        env = self.env
        env.reset()
        while True:
            started = time.time()
            with self.lock:
                obs = env.observe()
                action, _, value = self.model.act(obs, deterministic=self.deterministic)
                acts = self.model.activations(obs[0])
                a = action[0].clamp(-1, 1)
                p, b = env.p_pos[0].tolist(), env.b_pos[0].tolist()
                step_no = int(env.t[0])
                kicked = bool((env.b_pos[0] - env.p_pos[0]).norm() < KICK_REACH
                              and a[2:4].norm() > KICK_DEADZONE)
            _, reward, done, info = env.step(action)
            event = None
            if bool(done[0]):
                event = "goal" if bool(info["goal"][0]) else "timeout"
            with self.lock:
                self.frame_id += 1
                self.frame = clean({
                    "t": step_no, "player": p, "ball": b,
                    "run": a[:2].tolist(), "kick": a[2:4].tolist(), "kicked": kicked,
                    "value": float(value[0]), "reward": float(reward[0]),
                    "obs": obs[0].tolist(), "acts": acts, "event": event,
                })
                if event:
                    self.showcase_stats["games"] += 1
                    self.showcase_stats["goals"] += event == "goal"
            if event:
                time.sleep(PAUSE_AFTER_EPISODE)
            time.sleep(max(0.0, 1 / STEPS_PER_SEC - (time.time() - started)))


class _Handler(BaseHTTPRequestHandler):
    dashboard = None   # filled in by Dashboard.__init__

    def log_message(self, *args):   # keep the console quiet
        pass

    def _send(self, body, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj):
        self._send(json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        url = urlparse(self.path)
        query = parse_qs(url.query)
        if url.path == "/state":
            self._json(self.dashboard.state(int(query.get("since", ["0"])[0])))
        elif url.path == "/weights":
            self._json(self.dashboard.weights_json())
        elif url.path == "/set":
            self.dashboard.deterministic = query.get("deterministic", ["0"])[0] == "1"
            self._json({"ok": True})
        else:
            name = "index.html" if url.path == "/" else url.path.lstrip("/")
            path = os.path.abspath(os.path.join(WEB_DIR, name))
            ext = os.path.splitext(path)[1]
            if not path.startswith(WEB_DIR) or ext not in CONTENT_TYPES or not os.path.isfile(path):
                self._send(b"not found", "text/plain", 404)
                return
            with open(path, "rb") as f:
                self._send(f.read(), CONTENT_TYPES[ext])
