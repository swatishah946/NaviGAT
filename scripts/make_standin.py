"""Make FAKE walks with the same file layout as IMUWiFine, to test the code without the 3 GB download.

Never report results from this data. It proves the code runs, nothing about real accuracy.
"""
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

RATE, L, H = 80, 60.0, 40.0


def main(base="standin", n_train=14, n_test=6, seconds=150, n_ap=60, seed=0):
    r = np.random.RandomState(seed)
    ap = np.c_[r.rand(n_ap, 2) * [L, H], r.randint(0, 3, n_ap) * 4.5 + 3]
    power = r.uniform(-38, -28, n_ap)
    for split, n, start in (("train", n_train, date(2020, 10, 23)), ("val", n_test, date(2020, 11, 20))):
        d = Path(base, "IMU_DATA/raw_IUMIWiFi/oppo", split); (d / split).mkdir(parents=True, exist_ok=True)
        for w in range(n):
            z = (w % 3) * 4.5 + 1.3
            corners = np.array([[3, 3], [L - 3, 3], [L - 3, H - 3], [3, H - 3], [3, 3], [L / 2, 3], [L / 2, H - 3]])
            if w % 2: corners = corners[::-1]
            seg = np.diff(corners, axis=0); ln = np.linalg.norm(seg, axis=1); cum = np.r_[0, ln.cumsum()]
            t = np.arange(seconds * RATE) / RATE
            speed = r.uniform(1.1, 1.4)
            dist = (r.rand() * cum[-1] + speed * t) % cum[-1]
            k = np.clip(np.searchsorted(cum, dist, "right") - 1, 0, len(ln) - 1)
            p = corners[k] + seg[k] * ((dist - cum[k]) / ln[k])[:, None] + r.normal(0, .3, 2)
            jump = np.linalg.norm(np.diff(p, axis=0), axis=1) > 1
            head = np.unwrap(np.arctan2(seg[k, 1], seg[k, 0]))
            kern = np.ones(RATE) / RATE
            smooth = np.convolve(np.pad(head, (RATE // 2, RATE - 1 - RATE // 2), "edge"), kern, "valid")
            step = 2 * np.pi * (speed / 0.7) * t
            acc = np.c_[r.normal(0, .4, len(t)), .6 * np.cos(step), 9.81 + 1.8 * np.sin(step)] + r.normal(0, .2, (len(t), 3))
            gyr = np.c_[r.normal(0, .1, (len(t), 2)), np.gradient(smooth) * RATE + r.normal(0, .05, len(t))]
            field = 28 + 6 * np.sin(p[:, 0] / 4) + 5 * np.cos(p[:, 1] / 3)
            mag = np.c_[-field * np.sin(smooth), field * np.cos(smooth), -35 + 5 * np.sin(p[:, 0] / 6 + z)] + r.normal(0, .5, (len(t), 3))
            day = start + timedelta(days=w)
            name, ms = f"DATA_{day:%d%m%Y}_{150000 + w}", 1.6e12 + w * 1e7 + np.round(t * 1000)
            lag = np.exp(-np.arange(200) / 40); lag /= lag.sum()        # like the real CSV: motion is smoothed, starting from zero
            soft = np.stack([np.convolve(v, lag)[:len(t)] for v in np.c_[gyr, acc, mag].T], 1)
            df = pd.DataFrame(np.c_[ms, soft, p, np.full(len(t), z)], columns="time gx gy gz ax ay az mx my mz x y z".split())
            df["xd"] = 0.0                                             # the real files have extra columns too
            df.round(4).to_csv(d / split / f"{name}.csv", index=False)

            drift, lines, old = r.normal(0, 3 if split == "val" else 1, n_ap), ["% Fake recording"], []
            scans = set(np.cumsum(r.uniform(2.5, 5, 200) * RATE).astype(int).tolist()) | {5}
            for i in range(len(t)):
                app = int(ms[i] - ms[0])
                lines.append(f"ACCE;{app};{int(ms[i])};{acc[i,0]:.5f};{acc[i,1]:.5f};{acc[i,2]:.5f};3")
                lines.append(f"GYRO;{app};{int(ms[i])};{gyr[i,0]:.5f};{gyr[i,1]:.5f};{gyr[i,2]:.5f};3")
                lines.append(f"MAGN;{app};{int(ms[i])};{mag[i,0]:.5f};{mag[i,1]:.5f};{mag[i,2]:.5f};3")
                if i % 48 == 0:                                        # the phone's own marks: x flipped, axes swapped, glitches
                    lines.append(f"POSI;{app};{int(ms[i])};{-p[i,0] + r.normal(0, .2):.4f};{r.uniform(5, 9):.4f};{p[i,1] + (r.rand() < .1) * 3.5:.4f}")
                if i in scans:
                    lines += old                                       # phones repeat old readings in new scans
                    dd = np.linalg.norm(ap - np.r_[p[i], z], axis=1)
                    rs = power - 27 * np.log10(np.maximum(dd, 1)) - 6 * (np.abs(ap[:, 2] - 1.7 - z) > 2) + drift + r.normal(0, 4, n_ap)
                    new = [f"WIFI;{app};{int(ms[i])};Net;work;00:08:2F:b1:90:{k:02x};{int(rs[k])}" for k in np.where((rs > -88) & (r.rand(n_ap) > .1))[0]]
                    lines += new; old = new[:5]
            (d / f"{name}.txt").write_text("\n".join(lines) + "\n")
    print("Fake walks written to", base)


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["standin"]))
