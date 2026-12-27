"""Rebuild IMUWiFine walks from the original phone recordings, then cut them into 10-second windows.

Why rebuild? In the authors' ready-made OPPO CSV that we opened, the Wi-Fi columns were all zero. So we join two sources on time:
  DATA_x.txt  the phone's own recording: Wi-Fi, accelerometer, gyroscope, magnetometer
  DATA_x.csv  cleaned position, on the same clock
The CSV has motion columns too, but they were smoothed so heavily that footsteps disappear. We use the raw ones.
"""
import hashlib
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .features import IMU_COLS, motion_vectors, wifi_vector

ROOT = "IMU_DATA/raw_IUMIWiFi"
SEQ = 10                    # seconds of history the model sees
KEEP_READING = 10.0         # seconds; a Wi-Fi reading older than this is thrown away
MIN_ROWS = 25               # motion rows needed in one second (normal is about 85)
KINDS = {"GYRO;": 0, "ACCE;": 1, "MAGN;": 2}


# ---------- files ----------
def patterns(phone="oppo"):
    return [p for s in ("train", "val") for p in (f"{ROOT}/{phone}/{s}/{s}/*.csv", f"{ROOT}/{phone}/{s}/DATA_*.txt")]


def files(base, phone, split):
    """Pairs (csv, txt) for walks that have both."""
    d = Path(base, ROOT, phone, split)
    return [(c, d / f"{c.stem}.txt") for c in sorted((d / split).glob("DATA_*.csv")) if (d / f"{c.stem}.txt").exists()]


def recorded_on(path):
    return datetime.strptime(re.search(r"DATA_(\d{8})_", Path(path).name).group(1), "%d%m%Y").date()


# ---------- reading ----------
def read_recording(txt):
    """Phone recording -> Wi-Fi readings, motion (time + 9 columns) and rough position marks.

    Wi-Fi rows are (available_at, measured_at, access point, dBm). The phone repeats old readings inside new
    scans; each keeps its own measuring time, so old ones can be spotted. 'available_at' is when the phone wrote
    the line, so we never use a reading before the phone had it.
    """
    wifi, streams, marks, now = [], ([], [], []), [], None
    with open(txt, encoding="utf-8", errors="ignore") as f:
        for line in f:
            kind = line[:5]
            try:
                if kind == "WIFI;":
                    head, tail = line.rstrip("\n").split(";", 3), line.rstrip("\n").rsplit(";", 2)
                    at, ap, dbm = float(head[2]), tail[1].lower(), float(tail[2])
                    if -110 <= dbm < 0 and now is not None:
                        wifi.append((max(now, at), at, ap, dbm))
                elif kind in KINDS:
                    p = line.split(";")
                    row = (float(p[2]), float(p[3]), float(p[4]), float(p[5]))
                    streams[KINDS[kind]].append(row); now = row[0]
                elif kind == "POSI;":
                    p = line.split(";")
                    marks.append((float(p[2]), float(p[3]), float(p[4]), float(p[5])))
            except (ValueError, IndexError):
                continue                                              # a damaged line
    wifi.sort(key=lambda r: r[0])
    if min(map(len, streams)) < 100:
        raise ValueError(f"{Path(txt).name}: a motion sensor is missing from the recording")
    g, a, m = (np.array(sorted(v)) for v in streams)
    t = a[max(np.searchsorted(a[:, 0], max(g[0, 0], m[0, 0])), 0):, 0]
    newest = lambda v: v[np.searchsorted(v[:, 0], t, "right") - 1, 1:]   # latest value so far, never a later one
    return wifi, np.c_[t, newest(g), newest(a), newest(m)], np.array(marks).reshape(-1, 4)


def read_positions(csv):
    df = pd.read_csv(csv)
    absent = [c for c in ["time", "x", "y", "z"] if c not in df.columns]
    if absent:
        raise ValueError(f"{Path(csv).name} has no {absent}. Use the CSVs in oppo/train/train and oppo/val/val.")
    return df[["time", "x", "y", "z"]].dropna().sort_values("time").to_numpy(float)


def read_walk(csv, txt):
    """One walk -> list of unbroken segments; each segment is a list of seconds."""
    P, (wifi, motion, _) = read_positions(csv), read_recording(txt)
    t0, segments, cur, known, w = P[0, 0], [], [], {}, 0
    jump = np.r_[False, np.linalg.norm(np.diff(P[:, 1:], axis=0), axis=1) > 1.0]
    for s in range(int((P[-1, 0] - t0) // 1000)):
        start, end = t0 + s * 1000, t0 + (s + 1) * 1000
        while w < len(wifi) and wifi[w][0] <= end:                    # everything the phone knew by now
            _, at, ap, dbm = wifi[w]; w += 1
            if ap not in known or at >= known[ap][0]:
                known[ap] = (at, dbm)
        fresh = {ap: v for ap, (at, v) in known.items() if end - at <= KEEP_READING * 1000}
        age = min((end - at for at, _ in known.values()), default=1e9) / 1000
        p = slice(*np.searchsorted(P[:, 0], [start, end], "right"))
        m = slice(*np.searchsorted(motion[:, 0], [start, end], "right"))
        if p.stop - p.start < 5 or m.stop - m.start < MIN_ROWS or jump[p].any():
            segments.append(cur); cur = []                            # gap in the recording: start a new segment
            continue
        cur.append(dict(wifi=fresh, age=max(age, 0.0), motion=motion[m, 1:].astype(np.float32),
                        y=P[p.stop - 1, 1:].astype(np.float32)))
    segments.append(cur)
    return [s for s in segments if len(s) >= SEQ]


def to_arrays(segment, aps):
    """Seconds -> feature arrays. 'on' says which sensors really had a reading."""
    col, W, I, M = {a: i for i, a in enumerate(aps)}, [], [], []
    for s in segment:
        scan = np.full(len(aps), np.nan, np.float32)
        for a, v in s["wifi"].items():
            if a in col:
                scan[col[a]] = v
        i, m = motion_vectors(s["motion"])
        W.append(wifi_vector(scan, s["age"])); I.append(i); M.append(m)
    W = np.stack(W)
    on = np.ones((len(W), 3), bool); on[:, 0] = (W[:, :-2] > 0).any(1)
    return dict(wifi=W, imu=np.stack(I), mag=np.stack(M), on=on, y=np.stack([s["y"] for s in segment]))


# ---------- checks before training ----------
def clock_check(csv, txt):
    """Do both files describe the same moments? Two separate tests.

    position_gap: distance in metres between the CSV position and the phone's own marks at the same time
                  (the authors flipped x and swapped two axes, so CSV x = -mark 1 and CSV y = mark 3)
    motion_match: after equal smoothing, do gyroscope and magnetometer move together? Best match and its time shift
    """
    P, (_, motion, marks) = read_positions(csv), read_recording(txt)
    k = marks[(marks[:, 0] >= P[0, 0]) & (marks[:, 0] <= P[-1, 0])]
    gap = np.nan
    if len(k) >= 10:
        gap = float(np.median(np.hypot(np.interp(k[:, 0], P[:, 0], P[:, 1]) + k[:, 1], np.interp(k[:, 0], P[:, 0], P[:, 2]) - k[:, 3])))
    cols = ["gx", "gy", "gz", "mx", "my", "mz"]
    df = pd.read_csv(csv)
    match, shift = np.nan, np.nan
    if set(cols) <= set(df.columns):
        df = df[["time"] + cols].dropna().sort_values("time")
        t = np.arange(P[0, 0] + 4000, P[-1, 0] - 4000, 100.0)         # 10 times a second, skipping the edges
        if len(t) > 100:
            def curve(time, v, at):
                x = np.interp(at, time, v); x = np.convolve(x, np.ones(15) / 15, "same")[10:-10]
                return (x - x.mean()) / (x.std() + 1e-9)
            A = [curve(df["time"].to_numpy(float), df[c].to_numpy(float), t) for c in cols]
            col = [1, 2, 3, 7, 8, 9]
            best = max(((np.mean([np.mean(a * curve(motion[:, 0], motion[:, c], t + d)) for a, c in zip(A, col)]), d)
                        for d in np.arange(-3000, 3001, 100)))
            match, shift = float(best[0]), float(best[1] / 1000)
    return gap, match, shift


def check_walk(csv, txt):
    """Facts about one walk, including whether the two files really share one clock."""
    segs = read_walk(csv, txt)
    gap, match, shift = clock_check(csv, txt)
    s = [x for g in segs for x in g]
    move = np.concatenate([np.linalg.norm(np.diff(np.stack([x["y"][:2] for x in g]), axis=0), axis=1) for g in segs]) if segs else np.array([])
    return dict(walk=Path(csv).stem, seconds=len(s), pieces=len(segs),
                heard=float(np.median([len(x["wifi"]) for x in s])) if s else 0.0,
                no_wifi_pct=100 * float(np.mean([not x["wifi"] for x in s])) if s else 100.0,
                position_gap_m=gap, motion_match=match, time_shift_s=shift,
                speed_m_s=float(np.median(move[move > 0.05])) if (move > 0.05).any() else float("nan"),
                height=float(np.median([x["y"][2] for x in s])) if s else float("nan"))


def problems(r):
    """Plain-language reasons not to trust a walk."""
    out = []
    if r["seconds"] < SEQ: out.append("too short")
    if r["heard"] < 3: out.append("almost no Wi-Fi")
    same_place = r["position_gap_m"] < 3
    same_motion = r["motion_match"] > 0.6 and abs(r["time_shift_s"]) <= 1.5
    if not (same_place or same_motion): out.append("the two files do not line up in time")
    if not 0.1 < r["speed_m_s"] < 2.5: out.append("speed is not like walking")
    return ", ".join(out)


def audit(base, phone="oppo", n=6):
    rows = []
    for split in ("train", "val"):
        fs = files(base, phone, split)
        for c, t in fs[:: max(1, len(fs) // n)][:n]:
            try:
                r = check_walk(c, t); rows.append(dict(folder=split, **r, problem=problems(r)))
            except ValueError as e:
                rows.append(dict(folder=split, walk=c.stem, problem=str(e)))
    return pd.DataFrame(rows)


# ---------- the dataset ----------
def load(base, phone="oppo", n_val=10, seed=0, cache=None):
    """Whole walks go to exactly one of train / val / test.

    train, val = the dataset's 'train' folder
    test       = the dataset's 'val' folder, never used for any choice
    """
    if cache and Path(cache).exists():
        return np.load(cache, allow_pickle=True)["d"].item()
    tr, te = files(base, phone, "train"), files(base, phone, "val")
    if not tr or not te:
        raise FileNotFoundError(f"No walks under {base}/{ROOT}/{phone}")
    md5 = lambda f: hashlib.md5(f.read_bytes()).hexdigest()
    seen = {md5(t) for _, t in tr}
    te = [(c, t) for c, t in te if md5(t) not in seen]                # no copied walk may cross over
    val_ids = set(np.random.RandomState(seed).choice(len(tr), min(n_val, max(1, len(tr) // 5)), replace=False).tolist())

    raw, skipped = {"train": [], "val": [], "test": []}, []
    for split, fs in (("train", tr), ("test", te)):
        for i, (c, t) in enumerate(fs):
            name = "val" if split == "train" and i in val_ids else split
            try:
                gap, match, shift = clock_check(c, t)
                if not (gap < 3 or (match > 0.6 and abs(shift) <= 1.5)):
                    raise ValueError(f"{c.stem}: files do not line up in time")
                raw[name] += [(c.stem, str(recorded_on(c)), g) for g in read_walk(c, t)]
            except ValueError as e:                                   # leave out a broken walk, but say so
                skipped.append(str(e))
            print(f"\r{split} folder: {i + 1}/{len(fs)} walks", end="", flush=True)
        print()

    print(f"Left out {len(skipped)} broken walks", *skipped, sep="\n  ")
    if len(skipped) > 0.2 * (len(tr) + len(te)):
        raise ValueError("Too many broken walks to trust the result.")

    # Keep access points heard for 20+ seconds AND in 2+ TRAINING walks. This also drops people's phone hotspots.
    secs, walks = {}, {}
    for walk, _, g in raw["train"]:
        for s in g:
            for a in s["wifi"]:
                secs[a] = secs.get(a, 0) + 1; walks.setdefault(a, set()).add(walk)
    aps = sorted(a for a in secs if secs[a] >= 20 and len(walks[a]) >= 2)
    if len(aps) < 3:
        raise ValueError(f"Only {len(aps)} usable access points. Run data.audit() and read the 'problem' column.")
    D = {k: [dict(to_arrays(g, aps), walk=w, date=d) for w, d, g in v] for k, v in raw.items()}
    z = np.concatenate([s["y"][:, 2] for s in D["train"]])
    D["meta"] = dict(phone=phone, aps=aps, skipped=skipped, floors=floor_heights(z))
    if cache:
        np.savez_compressed(cache, d=np.array(D, dtype=object))
    return D


def floor_heights(z):
    """Typical height of each floor = the busy, well-separated values of z in training."""
    vals, counts = np.unique(np.round(z, 0), return_counts=True)
    floors = []
    for v, c in sorted(zip(vals, counts), key=lambda t: -t[1]):
        if c > 0.03 * len(z) and all(abs(v - f) > 2 for f in floors):
            floors.append(float(np.median(z[np.abs(z - v) < 1])))
    return sorted(floors)


def windows(segs):
    """Stack 10-second windows (stride 1 s). We score only the LAST second, so nothing is counted twice."""
    out = {k: [] for k in ("wifi", "imu", "mag", "on", "y")}
    walk, date = [], []
    for s in segs:
        for t in range(SEQ, len(s["y"]) + 1):
            for k in out:
                out[k].append(s[k][t - SEQ:t])
            walk.append(s["walk"]); date.append(s["date"])
    W = {k: np.stack(v).astype(bool if k == "on" else np.float32) for k, v in out.items()}
    W["walk"], W["date"] = np.array(walk), np.array(date)
    return W


SCENARIOS = ["all sensors", "Wi-Fi off 5 s", "Wi-Fi off 10 s", "motion off", "magnet off"]


def fail(W, scenario):
    """Switch sensors off. The model gets no reading at all, not a fake zero reading."""
    on = W["on"].copy()
    if scenario == "Wi-Fi off 5 s":
        on[:, -5:, 0] = False
    elif scenario == "Wi-Fi off 10 s":
        on[:, :, 0] = False
    elif scenario == "motion off":
        on[:, :, 1] = False
    elif scenario == "magnet off":
        on[:, :, 2] = False
    return dict(W, on=on)
