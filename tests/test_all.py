"""Checks for the mistakes that would quietly ruin this project. Uses fake walks only."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from navigat import data, export, train                                   # noqa: E402
from navigat.features import motion_vectors                                # noqa: E402
from navigat.models import NaviGAT                                         # noqa: E402
from scripts.make_standin import main as make                              # noqa: E402


@pytest.fixture(scope="session")
def D(tmp_path_factory):
    base = tmp_path_factory.mktemp("s"); make(str(base), n_train=6, n_test=3, seconds=60)
    d = data.load(base); d["base"] = base
    return d


@pytest.fixture(scope="session")
def W(D): return data.windows(D["train"])


@pytest.fixture(scope="session")
def net(W): torch.manual_seed(0); return NaviGAT(train.stats(W)).eval()


def call(net, W, n=8):
    with torch.no_grad():
        return net(*(torch.as_tensor(W[k][:n]) for k in ("wifi", "imu", "mag", "on")))[0].numpy()


def test_no_walk_is_in_two_splits(D):
    s = [{x["walk"] for x in D[k]} for k in ("train", "val", "test")]
    assert not (s[0] & s[1] or s[0] & s[2] or s[1] & s[2])
    assert max(x["date"] for x in D["train"]) < min(x["date"] for x in D["test"])


def test_position_is_not_an_input(D, tmp_path):
    """The old fake-camera feature was built from the true position. Nothing may do that again."""
    c, t = data.files(D["base"], "oppo", "val")[0]
    df = pd.read_csv(c); df[["x", "y"]] += 500; df[["xd", "gx", "ax", "mx"]] = 99; g = tmp_path / c.name; df.to_csv(g, index=False)
    a, b = (data.to_arrays(data.read_walk(q, t)[0], D["meta"]["aps"]) for q in (c, g))
    for k in ("wifi", "imu", "mag", "on"):
        assert np.allclose(a[k], b[k])


def test_model_cannot_see_the_future(net, W):
    a = call(net, W)
    X = {k: v[:8].copy() for k, v in W.items()}
    for k in ("wifi", "imu", "mag"):
        X[k][:, 6:] += 3
    b = call(net, X)
    assert np.allclose(a[:, :6], b[:, :6], atol=1e-3) and not np.allclose(a[:, 6:], b[:, 6:], atol=1e-3)


def test_switched_off_sensor_is_really_ignored(net, W):
    X = data.fail({k: v[:8].copy() for k, v in W.items()}, "Wi-Fi off 5 s")
    a = call(net, X); X["wifi"][:, -5:] = 9
    assert np.allclose(a, call(net, X), atol=1e-3)


def test_turning_the_phone_over_does_not_change_walking_features():
    r = np.random.RandomState(0); t = np.arange(150) / 150
    b = np.c_[r.normal(0, .1, (150, 3)), 0 * t, 0 * t, 9.8 + 2 * np.sin(12 * t), np.tile([5, 20, -35.0], (150, 1))]
    q, _ = np.linalg.qr(r.normal(size=(3, 3))); q *= np.sign(np.linalg.det(q))
    c = np.concatenate([b[:, i:i + 3] @ q.T for i in (0, 3, 6)], 1)
    (i1, m1), (i2, m2) = motion_vectors(b), motion_vectors(c)
    assert np.allclose(i1, i2, atol=1e-3) and np.allclose(m1[:4], m2[:4], atol=1e-3)


def test_wifi_is_joined_on_time(tmp_path):
    """No reading before the phone had it, none older than 10 s, old repeats do not replace new ones."""
    t0 = 1_000_000; t = np.arange(0, 30_001, 12.5); one = np.ones(len(t))
    df = pd.DataFrame({"time": t0 + t, "x": t / 1000, "y": one, "z": one})
    c, x = tmp_path / "DATA_01112020_100000.csv", tmp_path / "DATA_01112020_100000.txt"; df.to_csv(c, index=False)
    late = {4500: [f"WIFI;0;{t0 + 2000};a;b;AA:01;-50"],                    # measured at 2 s, delivered at 4.5 s
            8200: [f"WIFI;0;{t0 + 8000};n;AA:01;-60", f"WIFI;0;{t0 + 2000};n;AA:01;-50", "WIFI;bad"]}
    x.write_text("\n".join(l for ms in range(0, 30_001, 20) for l in
                           [f"{k};0;{t0 + ms};{ms / 1000};0;9.8;3" for k in ("GYRO", "ACCE", "MAGN")] + late.get(ms, [])))
    s = data.read_walk(c, x)[0]
    assert len(s) == 30 and [q["wifi"].get("aa:01") for q in s[:10]] == [None] * 4 + [-50] * 4 + [-60] * 2
    assert "aa:01" in s[17]["wifi"] and not s[18]["wifi"]                  # reading from 8 s is dropped after 18 s
    assert s[8]["age"] == pytest.approx(1.0)
    assert all(q["motion"].max(0)[0] <= i + 1 for i, q in enumerate(s))    # motion of a second never comes from later


def test_checks_catch_bad_data(D, tmp_path):
    c, t = data.files(D["base"], "oppo", "train")[0]; other = data.files(D["base"], "oppo", "train")[1][1]
    good = data.check_walk(c, t)
    assert good["position_gap_m"] < 1 and good["motion_match"] > .8 and data.problems(good) == ""
    assert "line up" in data.problems(data.check_walk(c, other))
    late = tmp_path / "late.csv"; z = pd.read_csv(c); z["time"] += 20_000; z.to_csv(late, index=False)
    assert "line up" in data.problems(data.check_walk(late, t))            # right walk, clock 20 s off
    q = tmp_path / "x.txt"; q.write_text("\n".join(l for l in t.read_text().split("\n") if not l.startswith("WIFI")))
    assert "no Wi-Fi" in data.problems(data.check_walk(c, q))
    with pytest.raises(ValueError, match="oppo/train/train"):
        p = tmp_path / "w.csv"; pd.read_csv(c).drop(columns="time").to_csv(p, index=False); data.read_walk(p, t)


def test_service_matches_training_and_handles_bad_input(D, net, tmp_path, monkeypatch):
    X = data.windows(D["test"])
    export.export(net, X, D["test"], D["meta"], tmp_path, standin=True)
    monkeypatch.setenv("NAVIGAT_ARTIFACTS", str(tmp_path))
    import importlib
    from fastapi.testclient import TestClient
    import service.app as sa
    importlib.reload(sa)
    secs = [dict(wifi=q["wifi"], wifi_age=q["age"], motion=q["motion"].tolist())
            for q in data.read_walk(*data.files(D["base"], "oppo", "val")[0])[0][:10]]
    with TestClient(sa.app) as c:
        assert c.get("/health").json() == {"ok": True, "stand_in_data": True}
        r = c.post("/predict", json=dict(seconds=secs)).json()
        want = call(net, X, 1)[0, -1]
        assert abs(r["x"] - want[0]) < .05 and abs(r["y"] - want[1]) < .05          # raw input gives training's answer
        off = [dict(motion=s["motion"]) for s in secs]
        assert c.post("/predict", json=dict(seconds=off)).json()["reliable"] is False
        assert c.post("/predict", json=dict(seconds=secs[:3])).status_code == 422
        assert c.post("/predict", json=dict(seconds=[{}] * 10)).status_code == 422
        assert c.post("/predict", json=dict(seconds=[dict(motion=[[1, 2]] * 20)] * 10)).status_code == 422
        assert c.post("/demo/step", json=dict(walk=0, t=3, on=[[True] * 3] * 10)).status_code == 422
        assert c.post("/demo/step", json=dict(walk=0, t=20, on=[[True] * 3] * 10)).status_code == 200
        assert c.get("/").status_code == 200
    monkeypatch.setenv("NAVIGAT_ARTIFACTS", str(tmp_path / "none")); importlib.reload(sa)
    with TestClient(sa.app) as c:
        assert c.get("/demo/walks").status_code == 503
    assert json.loads((tmp_path / "meta.json").read_text())["standin"] is True
