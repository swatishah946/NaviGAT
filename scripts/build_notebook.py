"""Rebuilds notebooks/NaviGAT_IMUWiFine.ipynb from the code in navigat/, so they never drift apart."""
from pathlib import Path

import nbformat as nbf

R = Path(__file__).parent.parent
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# NaviGAT on IMUWiFine
**Question:** can we still find a phone indoors when Wi-Fi drops out?

Before you start: **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**.

| What changed from the mid-term notebook | Why |
|---|---|
| Fake camera removed | It was built from the true position, so it leaked the answer |
| Simple baselines added | Otherwise we can't tell whether the neural model helps |
| Wi-Fi rebuilt from the phone's own recordings | In the ready-made OPPO CSV we opened, Wi-Fi was all zeros |
| A real graph layer | The old notebook only had attention between sensors |
| Walking and turning features | A plain average of the accelerometer is mostly gravity |
| Test walks recorded weeks later | Harder, and closer to real use |
""")
md("## 1 · Setup")
code("""
import importlib.util, subprocess, sys
need = {"lightgbm": "lightgbm", "onnx": "onnx", "onnxruntime": "onnxruntime", "huggingface_hub": "huggingface_hub"}
todo = [p for m, p in need.items() if importlib.util.find_spec(m) is None]
if todo: subprocess.run([sys.executable, "-m", "pip", "install", "-q", *todo], check=True)
import os; os.makedirs("navigat", exist_ok=True); open("navigat/__init__.py", "w").close()
import torch; print("GPU" if torch.cuda.is_available() else "No GPU: this will be slow. Change the runtime type.")
""")
md("""
## 2 · The code
These cells write the project's files. Read them in this order: features → data → models → train.

**features.py**: one small vector per sensor per second. It uses only the current second and the past.
""")
code("%%writefile navigat/features.py\n" + (R / "navigat/features.py").read_text())
md("**data.py**: joins Wi-Fi and position on time, checks every step and keeps every walk in exactly one of train, validation or test.")
code("%%writefile navigat/data.py\n" + (R / "navigat/data.py").read_text())
md("**models.py**: the graph layer, written by hand so you can explain each line.")
code("%%writefile navigat/models.py\n" + (R / "navigat/models.py").read_text())
md("**train.py**: baselines, training, scoring and confidence intervals.")
code("%%writefile navigat/train.py\n" + (R / "navigat/train.py").read_text())
md("**export.py**: saves the model for the web service.")
code("%%writefile navigat/export.py\n" + (R / "navigat/export.py").read_text())
md("""
## 3 · Download the data
About 3 GB. In the authors' ready-made OPPO CSV we opened, the Wi-Fi columns were **all zero**, so we rebuild each walk from two files:
- the phone's own recording (`.txt`): real Wi-Fi and raw motion readings
- a CSV with cleaned position on the same clock (its motion columns are smoothed so much that footsteps vanish, so we don't use them)

Three walks are checked first, so a problem shows up before the big download.

Dataset: Nurpeiissov et al., *End-to-End Sequential Indoor Localization Using Smartphone Inertial Sensors and WiFi*, IEEE/SICE SII 2022, CC BY 4.0.
""")
code("""
from navigat import data
BASE = os.getenv("NAVIGAT_DATA", "imuwifine")
STANDIN = "NAVIGAT_DATA" in os.environ            # True only when testing with fake walks

def show(r):
    for k, v in r.items(): print(f"  {k:14} {v:.2f}" if isinstance(v, float) else f"  {k:14} {v}")

if STANDIN:
    show(data.check_walk(*data.files(BASE, "oppo", "train")[0]))
elif len(data.files(BASE, "oppo", "train")) < 40 or len(data.files(BASE, "oppo", "val")) < 20:
    from huggingface_hub import hf_hub_download, snapshot_download
    def get(split, walk):
        return [hf_hub_download("issai/IMUWiFine", f"{data.ROOT}/oppo/{split}/{f}", repo_type="dataset", local_dir=BASE)
                for f in (f"{split}/{walk}.csv", f"{walk}.txt")]
    issues = []
    for split, walk in (("train", "DATA_27102020_160850"), ("val", "DATA_22122020_172308"), ("val", "DATA_23112020_154945")):
        r = data.check_walk(*get(split, walk)); show(r); issues.append(data.problems(r)); print("  ->", issues[-1] or "GOOD", "\\n")
    assert not any(issues), "STOPPED before the big download. Send a screenshot of the numbers above."
    print("ALL 3 WALKS ARE GOOD. Downloading the rest...")
    snapshot_download("issai/IMUWiFine", repo_type="dataset", local_dir=BASE, allow_patterns=data.patterns("oppo"))
print(len(data.files(BASE, "oppo", "train")), "walks in 'train',", len(data.files(BASE, "oppo", "val")), "walks in 'val'")
if STANDIN: print("\\n*** FAKE DATA: these results mean nothing ***")
""")
md("""
## 4 · Look before training
- **heard**: how many access points the phone hears at a time. At least 3.
- **position_gap_m**: distance between the CSV position and the phone's own marks at the same moment. Small means the clocks agree.
- **motion_match**, **time_shift_s**: a second clock test using motion. Near 1, with a shift near 0. The CSV is smoothed, so it won't be exactly 1.
- **speed_m_s**: should look like walking.
- **pieces**: walks are split wherever the recording has a gap.
- **problem**: should be empty.
""")
code("""
A = data.audit(BASE, "oppo"); display(A.round(2))
bad = (A.problem != "").mean()
print(f"{100 * bad:.0f}% of the checked walks have a problem")
assert bad <= 0.34, "Too many walks have problems. Stop and read the 'problem' column."
""")
code("""
D = data.load(BASE, "oppo", cache="cache_oppo_v3.npz")
W, V, X = (data.windows(D[k]) for k in ("train", "val", "test"))
FLOORS = D["meta"]["floors"]
import pandas as pd
display(pd.DataFrame([dict(split=n, walks=len(set(w["walk"])), seconds=len(w["y"]), first=min(w["date"]), last=max(w["date"]))
                      for n, w in (("train", W), ("validation", V), ("test", X))]))
print(len(D["meta"]["aps"]), "access points kept | floor heights:", [round(f, 1) for f in FLOORS])
""")
md("""
## 5 · Train everything
Each graph row adds **one** idea, so you can see what helps. Neural models run 3 times with different random starts. Test walks are used only for scoring.
""")
code("""
from navigat import train
SEEDS = tuple(range(int(os.getenv("NAVIGAT_SEEDS", 3)))); EPOCHS = int(os.getenv("NAVIGAT_EPOCHS", 60))
res, errs, models, hists = train.run_all(W, V, X, FLOORS, SEEDS, EPOCHS)
""")
md("""
## 6 · Results
Mean error in metres on the floor plan, with a 95% interval. The interval re-draws whole walks, because seconds from the same walk are alike.
""")
code("""
T = train.table(errs, X["walk"]); display(T)
display(res[res.scenario == "all sensors"].groupby("model", sort=False)[["mean", "median", "p90", "floor_acc"]].mean().round(2))
""")
md("**Is NaviGAT really better?** Negative means NaviGAT has less error. If the interval crosses zero, there is no clear winner.")
code("""
cmp = train.compare(errs, X["walk"]); display(cmp)
""")
md("""
**Which walks are hard?** Test dates may belong to different floors, so don't blame a bad date only on the passing weeks.
""")
code("""
import numpy as np
lvl = np.abs(X["y"][:, -1, 2][:, None] - np.array(FLOORS)[None]).argmin(1) + 1
display(pd.DataFrame(dict(date=X["date"], floor=lvl, error=errs[train.MAIN, "all sensors"]))
        .groupby(["date", "floor"]).error.agg(["mean", "median", "count"]).round(2))
""")
md("## 7 · Figures")
code("""
import matplotlib.pyplot as plt
os.makedirs("artifacts", exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25})
SHOW = {"kNN on Wi-Fi": "#8a9692", "LightGBM": "#4a7fb5", "GRU + failure training": "#c79a2b", train.MAIN: "#c2410c"}

# Fig 1: how fast does each method get lost after Wi-Fi disappears?
def off(k):
    on = X["on"].copy()
    if k: on[:, -k:, 0] = False
    return dict(X, on=on)
knn, gbm = train.KNN().fit(W), train.LGBM().fit(W, V)
fig, ax = plt.subplots(figsize=(8, 4.5))
for name, c in SHOW.items():
    y = []
    for k in range(11):
        x = off(k)
        if name.startswith("kNN"): e = train.errors(knn.predict(x), x)
        elif name == "LightGBM": e = train.errors(gbm.predict(x), x)
        else: e = np.mean([train.errors(train.predict(models[name, s].to(train.DEV), x), x) for s in SEEDS], 0)
        y.append(e.mean())
    ax.plot(range(11), y, marker="o", color=c, lw=2, label=name)
ax.set_xlabel("Seconds since Wi-Fi was lost"); ax.set_ylabel("Mean error (m)"); ax.set_ylim(0)
ax.set_title("What happens after Wi-Fi drops" + (" (FAKE DATA)" if STANDIN else ""), loc="left"); ax.legend(frameon=False)
plt.tight_layout(); plt.savefig("artifacts/fig_wifi_loss.png", dpi=180); plt.show()
""")
code("""
# Fig 2: how often is the error below a given distance?
fig, ax = plt.subplots(figsize=(8, 4.5))
for name, c in SHOW.items():
    e = np.sort(errs[name, "all sensors"]); ax.plot(e, 100 * np.arange(1, len(e) + 1) / len(e), color=c, lw=2, label=name)
ax.set_xlim(0, max(10, np.percentile(errs["kNN on Wi-Fi", "all sensors"], 97))); ax.set_ylim(0, 100)
ax.set_xlabel("Error (m)"); ax.set_ylabel("% of seconds at or below this error")
ax.set_title("All sensors working" + (" (FAKE DATA)" if STANDIN else ""), loc="left"); ax.legend(frameon=False, loc="lower right")
plt.tight_layout(); plt.savefig("artifacts/fig_errors.png", dpi=180); plt.show()

# Fig 3: a TYPICAL test walk (middle error), not the best one
e = pd.Series(errs[train.MAIN, "all sensors"]).groupby(X["walk"]).mean().sort_values()
pick = X["walk"] == e.index[len(e) // 2]
p = train.predict(models[train.MAIN, 0].to(train.DEV), X)[pick]; y = X["y"][pick][:, -1]
fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(y[:, 0], y[:, 1], s=10, color="#1d6f63", label="Real position"); ax.scatter(p[:, 0], p[:, 1], s=10, color="#c2410c", alpha=.6, label="NaviGAT")
ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.legend(frameon=False)
ax.set_title(f"A typical test walk: {e.iloc[len(e) // 2]:.1f} m average error" + (" (FAKE DATA)" if STANDIN else ""), loc="left")
plt.tight_layout(); plt.savefig("artifacts/fig_walk.png", dpi=180); plt.show()
""")
md("""
## 8 · Save for the web demo
We export the seed-0 model, chosen in advance. Picking the seed that did best on the test walks would be cheating.
""")
code("""
from navigat import export
export.export(models[train.MAIN, 0], X, D["test"], D["meta"], standin=STANDIN)
lat = export.latency(); print({k: round(v, 2) for k, v in lat.items()}, "on one CPU thread")
""")
md("""
## 9 · What you may honestly claim
This is written from your results. Use these sentences, and don't claim a win where it says "no clear winner".
""")
code("""
m = {s: errs[train.MAIN, s].mean() for s in data.SCENARIOS}
lines = [f"NaviGAT: {m['all sensors']:.2f} m average error with all sensors, {m['Wi-Fi off 5 s']:.2f} m after 5 s without Wi-Fi "
         f"({len(set(X['walk']))} test walks{', all recorded after the last training walk' if max(W['date']) < min(X['date']) else ''}).",
         f"One prediction takes {lat['p95_ms']:.1f} ms (p95) on one CPU thread, model only."]
for _, r in cmp[cmp.scenario.isin(["all sensors", "Wi-Fi off 5 s"])].iterrows():
    lines.append(f"{r.scenario}, against {r.rival}: {r.verdict} (difference {r.difference_m:+.2f} m, 95% interval {r.low:+.2f} to {r.high:+.2f}).")
head = "# RESULTS FROM FAKE DATA: DO NOT USE\\n" if STANDIN else "# Results on IMUWiFine (OPPO walks)\\n"
note = "\\nOur train/test split differs from the paper's, so these numbers cannot be compared directly with its 1.1 m.\\n"
open("artifacts/RESULTS.md", "w").write(head + "\\n" + "\\n".join("- " + l for l in lines) + "\\n" + note)
T.to_csv("artifacts/results_table.csv"); cmp.to_csv("artifacts/comparison.csv", index=False); res.to_csv("artifacts/all_runs.csv", index=False)
print(head, *lines, note, sep="\\n")
""")
code("""
import shutil; shutil.make_archive("artifacts", "zip", "artifacts")
try:
    from google.colab import files; files.download("artifacts.zip")
except ImportError: print("Saved artifacts.zip")
""")
nb = nbf.v4.new_notebook(cells=C, metadata={"accelerator": "GPU", "colab": {"gpuType": "T4"},
                                            "kernelspec": {"name": "python3", "display_name": "Python 3"}})
for i, c in enumerate(nb.cells): c["id"] = f"c{i}"
nbf.write(nb, R / "notebooks/NaviGAT_IMUWiFine.ipynb"); print(len(C), "cells")
