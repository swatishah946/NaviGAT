"""NaviGAT web service. Needs only numpy, onnxruntime and fastapi (no PyTorch)."""
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from navigat.features import IMU_DIM, MAG_DIM, motion_vectors, wifi_vector

ART = Path(os.getenv("NAVIGAT_ARTIFACTS", Path(__file__).parent.parent / "artifacts"))
S = {}


@asynccontextmanager
async def life(app):
    if (ART / "model.onnx").exists():
        o = ort.SessionOptions(); o.intra_op_num_threads = 1
        S["net"] = ort.InferenceSession(str(ART / "model.onnx"), o, providers=["CPUExecutionProvider"])
        S["meta"] = json.loads((ART / "meta.json").read_text())
        z = np.load(ART / "demo.npz")
        S["demo"] = [dict(name=str(n), **{k: z[f"{k}_{i}"] for k in ("wifi", "imu", "mag", "on", "y")}) for i, n in enumerate(z["names"])]
    yield
    S.clear()


app = FastAPI(title="NaviGAT", lifespan=life)


class Second(BaseModel):
    wifi: dict[str, float] | None = Field(None, description="access point (BSSID) -> dBm, readings up to 10 s old. Leave out if Wi-Fi is off")
    wifi_age: float = Field(0, ge=0, description="seconds since the newest Wi-Fi reading")
    motion: list[list[float]] | None = Field(None, description="rows of gx,gy,gz,ax,ay,az,mx,my,mz. Leave out if off")


class Window(BaseModel):
    seconds: list[Second]


class DemoStep(BaseModel):
    walk: int = Field(ge=0)
    t: int = Field(ge=0, description="which second of the walk")
    on: list[list[bool]] = Field(description="for each of the last 10 seconds: [wifi, motion, magnet] working?")


def ready():
    if "net" not in S:
        raise HTTPException(503, "No trained model yet. Run the notebook and put its files in artifacts/.")


def run(wifi, imu, mag, on):
    a = time.perf_counter()
    p, trust = S["net"].run(None, dict(wifi=wifi[None].astype(np.float32), imu=imu[None].astype(np.float32),
                                       mag=mag[None].astype(np.float32), on=on[None].astype(bool)))
    x, y, z = map(float, p[0, -1])
    floors = S["meta"]["floors"]
    return dict(x=round(x, 2), y=round(y, 2), floor=int(np.argmin([abs(z - f) for f in floors])),
                trust=dict(zip(("wifi", "motion", "magnet"), [round(float(t), 3) for t in trust[0, -1]])),
                reliable=bool(on[:, 0].any()),       # no Wi-Fi in 10 s: the answer is only a guess
                model_ms=round((time.perf_counter() - a) * 1000, 2))


@app.get("/health")
def health():
    return dict(ok="net" in S, stand_in_data=S.get("meta", {}).get("standin"))


@app.post("/predict")
def predict(w: Window):
    ready()
    m, T = S["meta"], S["meta"]["seq"]
    if len(w.seconds) != T:
        raise HTTPException(422, f"Send exactly {T} seconds of readings, got {len(w.seconds)}")
    col, n_ap = {a: i for i, a in enumerate(m["aps"])}, len(m["aps"])
    W, I, M = np.zeros((T, n_ap + 2)), np.zeros((T, IMU_DIM)), np.zeros((T, MAG_DIM))
    on = np.zeros((T, 3), bool)
    for t, s in enumerate(w.seconds):
        if s.wifi is not None:
            scan = np.full(n_ap, np.nan, np.float32)
            for a, v in s.wifi.items():
                if a.lower() in col and -110 <= v < 0:
                    scan[col[a.lower()]] = v
            W[t] = wifi_vector(scan, s.wifi_age)
            on[t, 0] = (W[t, :-2] > 0).any()          # only unknown access points = same as no Wi-Fi
        if s.motion is not None:
            b = np.asarray(s.motion, np.float32) if all(len(r) == 9 for r in s.motion) else np.empty(0)
            if b.ndim != 2 or len(b) < 10 or not np.isfinite(b).all():
                raise HTTPException(422, f"Second {t}: motion needs at least 10 rows of 9 numbers")
            I[t], M[t] = motion_vectors(b)
            on[t, 1:] = True
    if not on.any():
        raise HTTPException(422, "Every sensor is off, so there is nothing to work with")
    return run(W, I, M, on)


@app.get("/demo/walks")
def walks():
    ready()
    f = S["meta"]["floors"]
    return dict(seq=S["meta"]["seq"], stand_in=S["meta"]["standin"], floors=len(f), walks=[
        dict(name=d["name"], path=np.round(d["y"][:, :2], 2).tolist(),
             floor=[int(np.argmin([abs(z - k) for k in f])) for z in d["y"][:, 2]]) for d in S["demo"]])


@app.post("/demo/step")
def step(d: DemoStep):
    ready()
    T = S["meta"]["seq"]
    if d.walk >= len(S["demo"]) or not T - 1 <= d.t < len(S["demo"][d.walk]["y"]) or [len(r) for r in d.on] != [3] * T:
        raise HTTPException(422, "Bad walk, second or sensor list")
    w = S["demo"][d.walk]; s = slice(d.t - T + 1, d.t + 1)
    return run(w["wifi"][s], w["imu"][s], w["mag"][s], np.array(d.on) & w["on"][s])


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")
