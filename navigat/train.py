"""Baselines, training, scoring and confidence intervals."""
import copy
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import SCENARIOS, SEQ, fail
from .models import NaviGAT, PlainGRU

DEV = "cuda" if torch.cuda.is_available() else "cpu"
warnings.filterwarnings("ignore", module="lightgbm")
warnings.filterwarnings("ignore", message=".*eval_set.*")
KEYS = ("wifi", "imu", "mag", "on", "y")


# ---------- scoring ----------
def errors(pred, W):
    return np.linalg.norm(pred[:, :2] - W["y"][:, -1, :2], axis=1)       # metres on the floor plan


def score(pred, W, floors):
    e = errors(pred, W)
    f = np.array(floors)
    lvl = lambda z: np.abs(z[:, None] - f[None]).argmin(1)
    return dict(mean=e.mean(), median=np.median(e), p90=np.percentile(e, 90),
                floor_acc=100 * (lvl(pred[:, 2]) == lvl(W["y"][:, -1, 2])).mean())


def ci(e, walk, other=None, n=2000, seed=0):
    """95% interval by re-drawing whole WALKS, because seconds in one walk are not independent."""
    v = e if other is None else e - other
    g = pd.DataFrame(dict(v=v, w=walk)).groupby("w")["v"].agg(["sum", "count"]).to_numpy()
    pick = np.random.RandomState(seed).randint(0, len(g), (n, len(g)))
    m = g[pick, 0].sum(1) / g[pick, 1].sum(1)
    return np.percentile(m, [2.5, 97.5])


# ---------- simple baselines ----------
class Mean:
    def fit(self, W): self.m = W["y"][:, -1].mean(0); return self
    def predict(self, W): return np.tile(self.m, (len(W["y"]), 1))


def _last_wifi(W):
    """Index of the newest second with Wi-Fi, or -1. When Wi-Fi dies, simple methods keep the last scan."""
    on = W["on"][:, :, 0]
    return np.where(on.any(1), SEQ - 1 - on[:, ::-1].argmax(1), -1)


class KNN:
    """Find the 5 most similar Wi-Fi fingerprints in training and average where they were."""

    def fit(self, W, k=5):
        from sklearn.neighbors import KNeighborsRegressor
        self.mean, ok = W["y"][:, -1].mean(0), W["on"][:, -1, 0]
        self.m = KNeighborsRegressor(k, weights="distance", n_jobs=-1).fit(W["wifi"][ok, -1, :-2], W["y"][ok, -1])
        return self

    def predict(self, W):
        i = _last_wifi(W); ok = i >= 0
        out = np.tile(self.mean, (len(i), 1)).astype(np.float64)
        if ok.any():
            out[ok] = self.m.predict(W["wifi"][np.where(ok)[0], i[ok], :-2])
        return out


class LGBM:
    """Boosted trees on the newest reading of every sensor."""

    @staticmethod
    def _x(W):
        i = _last_wifi(W); r = np.arange(len(i))
        wifi = np.where((i >= 0)[:, None], W["wifi"][r, i], np.nan)
        imu = np.where(W["on"][:, -1, 1:2], W["imu"][:, -1], np.nan)
        mag = np.where(W["on"][:, -1, 2:3], W["mag"][:, -1], np.nan)
        return np.concatenate([wifi, imu, mag], 1)

    def fit(self, W, V):
        import lightgbm as lgb
        self.m = []
        for a in range(3):
            m = lgb.LGBMRegressor(n_estimators=1500, learning_rate=0.05, num_leaves=63, subsample=0.8,
                                  subsample_freq=1, colsample_bytree=0.6, min_child_samples=30, verbose=-1)
            m.fit(self._x(W), W["y"][:, -1, a], eval_set=[(self._x(V), V["y"][:, -1, a])],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
            self.m.append(m)
        return self

    def predict(self, W):
        x = self._x(W)
        return np.stack([m.booster_.predict(x) for m in self.m], 1)


# ---------- neural models ----------
def stats(W):
    """Averages and spreads from TRAINING windows only."""
    s = {}
    for k in ("wifi", "imu", "mag", "y"):
        v = W[k].reshape(-1, W[k].shape[-1])
        s[f"{k}_mean"], s[f"{k}_std"] = v.mean(0), np.maximum(v.std(0), 0.02 if k == "wifi" else 1e-2)
    s["y_std"] = np.maximum(s["y_std"], 0.5)
    return s


def tensors(W):
    return {k: torch.as_tensor(W[k], device=DEV) for k in KEYS}


@torch.no_grad()
def predict(model, W, bs=2048, with_trust=False):
    model.eval(); T = tensors(W); P, Q = [], []
    for i in range(0, len(W["y"]), bs):
        p, q = model(*(T[k][i:i + bs] for k in KEYS[:4]))
        P.append(p[:, -1].cpu().numpy()); Q.append(q[:, -1].cpu().numpy())
    return (np.concatenate(P), np.concatenate(Q)) if with_trust else np.concatenate(P)


def random_failures(on):
    """Half of the training windows lose something: Wi-Fi for the last 1-10 s, or one whole sensor."""
    on = on.clone(); B, T, _ = on.shape
    r = torch.rand(B, device=on.device)
    k = torch.randint(1, T + 1, (B,), device=on.device)
    late = torch.arange(T, device=on.device)[None] >= (T - k)[:, None]
    on[..., 0] &= ~(late & (r < 0.30)[:, None])
    on[..., 1] &= ~((r >= 0.30) & (r < 0.40))[:, None]
    on[..., 2] &= ~((r >= 0.40) & (r < 0.50))[:, None]
    return on


CONFIGS = {   # each graph row adds exactly one idea
    "GRU + failure training": dict(kind="gru", failures=True),
    "Graph, no time links": dict(kind="graph", time=False, failures=False),
    "+ time links": dict(kind="graph", time=True, failures=False),
    "+ failure training (NaviGAT)": dict(kind="graph", time=True, failures=True),
}
MAIN = "+ failure training (NaviGAT)"


def fit(cfg, W, V, seed=0, epochs=60, patience=10, bs=256, lr=1e-3, log=True):
    torch.manual_seed(seed); np.random.seed(seed)
    s = stats(W)
    model = (PlainGRU(s) if cfg["kind"] == "gru" else NaviGAT(s, time_edges=cfg["time"])).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    T, n = tensors(W), len(W["y"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2 * lr, epochs=epochs, steps_per_epoch=max(1, n // bs))
    vals = [V, fail(V, "Wi-Fi off 5 s")]
    pick = np.mean if cfg["failures"] else (lambda v: v[0])              # judge each model on what it trained for
    best, state, bad, hist = np.inf, None, 0, []
    for ep in range(epochs):
        model.train(); tot = 0.0
        order = torch.randperm(n, device=DEV)[: max(1, n // bs) * bs]
        for ix in order.split(bs):
            b = {k: v[ix] for k, v in T.items()}
            on = random_failures(b["on"]) if cfg["failures"] else b["on"]
            p, _ = model(b["wifi"], b["imu"], b["mag"], on)
            loss = F.smooth_l1_loss((p - model.y_mean) / model.y_std, (b["y"] - model.y_mean) / model.y_std, beta=0.1)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tot += loss.item()
        v = [errors(predict(model, x), x).mean() for x in vals]
        hist.append(dict(epoch=ep + 1, loss=tot / max(1, len(order) // bs), val=v[0], val_wifi_off=v[1]))
        if pick(v) < best - 1e-3:
            best, state, bad = pick(v), copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    if log:
        print(f"    seed {seed}: stopped at epoch {ep + 1}, validation error {best:.2f} m")
    return model, pd.DataFrame(hist)


def run_all(W, V, X, floors, seeds=(0, 1, 2), epochs=60):
    """Train everything, then score on the test walks once. Returns table, per-window errors, models."""
    rows, errs, models, hists = [], {}, {}, {}
    tests = {s: fail(X, s) for s in SCENARIOS}

    def record(name, seed, predict_fn):
        for s, x in tests.items():
            p = predict_fn(x)
            rows.append(dict(model=name, seed=seed, scenario=s, **score(p, x, floors)))
            errs.setdefault((name, s), []).append(errors(p, x))

    for name, m in (("Always guess the centre", Mean().fit(W)), ("kNN on Wi-Fi", KNN().fit(W)), ("LightGBM", LGBM().fit(W, V))):
        record(name, 0, m.predict); print(name, "done")
    for name, cfg in CONFIGS.items():
        t = time.time(); print(name)
        for seed in seeds:
            model, h = fit(cfg, W, V, seed, epochs)
            record(name, seed, lambda x: predict(model, x))
            models[name, seed], hists[name, seed] = model.cpu(), h
            model.to(DEV)
        print(f"    {time.time() - t:.0f} s")
    errs = {k: np.mean(v, 0) for k, v in errs.items()}                  # average over seeds, per window
    return pd.DataFrame(rows), errs, models, hists


def table(errs, walk):
    """Mean error [95% interval] for every model and every failure."""
    names = list(dict.fromkeys(k[0] for k in errs))
    out = pd.DataFrame(index=names, columns=SCENARIOS, dtype=object)
    for (m, s), e in errs.items():
        lo, hi = ci(e, walk)
        out.loc[m, s] = f"{e.mean():.2f} [{lo:.2f}, {hi:.2f}]"
    return out


def compare(errs, walk, main=MAIN):
    """Is NaviGAT really better than each rival? Same walks, paired difference."""
    rows = []
    for m in dict.fromkeys(k[0] for k in errs):
        if m == main:
            continue
        for s in SCENARIOS:
            a, b = errs[main, s], errs[m, s]
            lo, hi = ci(a, walk, b)
            rows.append(dict(rival=m, scenario=s, difference_m=round(a.mean() - b.mean(), 2),
                             low=round(lo, 2), high=round(hi, 2),
                             verdict="NaviGAT better" if hi < 0 else "rival better" if lo > 0 else "no clear winner"))
    return pd.DataFrame(rows)
