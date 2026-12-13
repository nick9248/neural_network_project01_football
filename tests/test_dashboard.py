import json
import time
import urllib.request

import torch

from football.dashboard import Dashboard, clean
from football.model import ActorCritic


def get(dash, path):
    port = dash.server.server_address[1]
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as r:
        return r.status, r.read()


def test_clean_turns_nan_into_none():
    assert clean({"a": float("nan"), "b": [1.0, float("inf")]}) == {"a": None, "b": [1.0, None]}


def test_server_state_weights_and_static_files():
    model = ActorCritic()
    dash = Dashboard(model, port=0, baseline=0.003, steps_per_iter=100)
    try:
        before = {k: v.clone() for k, v in model.named_parameters() if k.endswith("weight")}
        with torch.no_grad():
            model.actor[0].weight += 0.01                       # pretend one learning step happened
        dash.publish(model, {"iter": 1, "goal_rate": float("nan"), "total_steps": 100}, before)

        time.sleep(0.4)                                          # let the showcase play a few steps
        status, body = get(dash, "/state?since=0")
        s = json.loads(body)                                     # must be valid JSON (no NaN)
        assert status == 200
        assert s["rows"] == [{"iter": 1, "goal_rate": None, "total_steps": 100}]
        assert s["baseline"] == 0.003
        f = s["frame"]
        assert f is not None and len(f["obs"]) == 12 and len(f["acts"]["actor"]) == 4
        assert [len(a) for a in f["acts"]["critic"]] == [12, 32, 32, 1]
        assert s["frame_id"] >= 1

        # "since" only returns rows the page has not seen yet
        assert json.loads(get(dash, "/state?since=1")[1])["rows"] == []

        w = json.loads(get(dash, "/weights")[1])["nets"]
        assert len(w["actor"][0]["w"]) == 32 and len(w["actor"][0]["w"][0]) == 12
        assert abs(w["actor"][0]["dw"][0][0] - 0.01) < 1e-5     # the change we made shows up as dw
        assert w["critic"][2]["dw"][0][0] == 0.0

        get(dash, "/set?deterministic=1")
        assert dash.deterministic is True

        assert b"<canvas" in get(dash, "/")[1]
        assert get(dash, "/app.js")[0] == 200
    finally:
        dash.server.shutdown()


def test_unknown_and_escaping_paths_are_refused():
    dash = Dashboard(ActorCritic(), port=0)
    try:
        for path in ("/nope.html", "/../train.py", "/..%2ftrain.py", "/style.css.bak"):
            try:
                get(dash, path)
                assert False, path
            except urllib.error.HTTPError as e:
                assert e.code == 404
    finally:
        dash.server.shutdown()
