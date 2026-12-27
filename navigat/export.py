"""Save the trained model for the web service (ONNX: small and runs without PyTorch)."""
import json
import time
from pathlib import Path

import numpy as np
import torch

from .data import SEQ


def export(model, X, segs, meta, out="artifacts", standin=False, n_demo=3):
    out = Path(out); out.mkdir(exist_ok=True)
    model = model.cpu().eval()
    ex = tuple(torch.as_tensor(X[k][:2]) for k in ("wifi", "imu", "mag", "on"))
    torch.onnx.export(model, ex, str(out / "model.onnx"), input_names=["wifi", "imu", "mag", "on"],
                      output_names=["position", "trust"], opset_version=17, dynamo=False,
                      dynamic_axes={k: {0: "batch"} for k in ("wifi", "imu", "mag", "on", "position", "trust")})
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out / "model.onnx"), providers=["CPUExecutionProvider"])
    n = min(64, len(X["y"]))
    feed = {k: X[k][:n] for k in ("wifi", "imu", "mag", "on")}
    with torch.no_grad():
        ref = model(*(torch.as_tensor(feed[k]) for k in ("wifi", "imu", "mag", "on")))[0].numpy()
    gap = float(np.abs(sess.run(None, feed)[0] - ref).max())
    assert gap < 0.05, f"exported model differs by {gap} m"

    # Demo walks: typical ones (closest to the middle length), not the best-scoring ones
    by = {}
    for s in segs:
        if len(s["y"]) > len(by.get(s["walk"], {"y": []})["y"]):
            by[s["walk"]] = s                                          # longest unbroken piece of each walk
    names = sorted(by, key=lambda w: abs(len(by[w]["y"]) - np.median([len(s["y"]) for s in by.values()])))[:n_demo]
    np.savez_compressed(out / "demo.npz", names=np.array(names),
                        **{f"{k}_{i}": by[w][k] for i, w in enumerate(names) for k in ("wifi", "imu", "mag", "on", "y")})
    (out / "meta.json").write_text(json.dumps(dict(meta, seq=SEQ, standin=standin), indent=1))
    print(f"Saved to {out}/  (ONNX vs PyTorch: largest gap {gap * 1000:.2f} mm)")


def latency(path="artifacts/model.onnx", n=500):
    """Time for one prediction on ONE CPU thread, as a small server would run it."""
    import onnxruntime as ort
    o = ort.SessionOptions(); o.intra_op_num_threads = 1
    s = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
    d = {i.name: i.shape for i in s.get_inputs()}
    feed = {k: (np.ones((1, *v[1:]), bool) if k == "on" else np.random.rand(1, *v[1:]).astype(np.float32)) for k, v in d.items()}
    for _ in range(20):
        s.run(None, feed)
    t = []
    for _ in range(n):
        a = time.perf_counter(); s.run(None, feed); t.append((time.perf_counter() - a) * 1000)
    return dict(p50_ms=float(np.percentile(t, 50)), p95_ms=float(np.percentile(t, 95)))
