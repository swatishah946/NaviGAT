"""The neural models. The graph layer is written out by hand so every step can be explained."""
import torch
import torch.nn as nn
import torch.nn.functional as F

SELF, SAME_SECOND, PAST = 0, 1, 2        # the three kinds of edge


def edge_types(T, S=3, time_edges=True):
    """Edge type from node j to node i, or -1 for no edge. Node = (second t, sensor s)."""
    t = torch.arange(T).repeat_interleave(S)
    s = torch.arange(S).repeat(T)
    e = torch.full((T * S, T * S), -1)
    e[(t[:, None] == t[None]) & (s[:, None] != s[None])] = SAME_SECOND
    if time_edges:
        e[(t[:, None] > t[None]) & (s[:, None] == s[None])] = PAST      # past -> present only
    e.fill_diagonal_(SELF)
    return e, (t[:, None] - t[None]).clamp(min=0)


class GraphLayer(nn.Module):
    """Graph attention (GATv2 style): each node scores its neighbours, then takes a weighted average."""

    def __init__(self, dim, heads, T, drop):
        super().__init__()
        self.h, self.d = heads, dim // heads
        self.to_i, self.to_j, self.val = (nn.Linear(dim, dim) for _ in range(3))
        self.score = nn.Parameter(torch.randn(heads, self.d) * 0.1)
        self.edge = nn.Parameter(torch.zeros(3, heads))                 # different edge kinds count differently
        self.gap = nn.Parameter(torch.zeros(T, heads))                  # so do 1 s ago and 9 s ago
        self.out = nn.Linear(dim, dim)
        self.ff = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(drop),
                                nn.Linear(2 * dim, dim))
        self.norm, self.drop = nn.LayerNorm(dim), nn.Dropout(drop)

    def forward(self, x, etype, gap, can_send):
        B, N, _ = x.shape
        q = self.norm(x)
        split = lambda z: z.view(B, N, self.h, self.d)
        i, j, v = split(self.to_i(q)), split(self.to_j(q)), split(self.val(q))
        a = (F.leaky_relu(i.unsqueeze(2) + j.unsqueeze(1), 0.2) * self.score).sum(-1)   # B, to, from, heads
        a = a + self.edge[etype.clamp(min=0)] + self.gap[gap]
        allowed = (etype >= 0) & (can_send.unsqueeze(1) | (etype == SELF))   # a dead sensor sends nothing
        a = a.masked_fill(~allowed.unsqueeze(-1), -1e9).softmax(2)
        m = torch.einsum("bijh,bjhd->bihd", self.drop(a), v).reshape(B, N, -1)
        x = x + self.drop(self.out(m))
        return x + self.drop(self.ff(x))


class NaviGAT(nn.Module):
    """Sensors at each second are nodes. Messages flow between sensors and from past to present."""

    def __init__(self, stats, dim=96, heads=4, layers=2, T=10, drop=0.2, time_edges=True):
        super().__init__()
        for k, v in stats.items():
            self.register_buffer(k, torch.as_tensor(v, dtype=torch.float32))
        enc = lambda d: nn.Sequential(nn.Linear(d, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(drop), nn.Linear(dim, dim))
        self.enc = nn.ModuleList([enc(len(stats[f"{m}_mean"])) for m in ("wifi", "imu", "mag")])
        self.missing = nn.Parameter(torch.randn(3, dim) * 0.02)         # learned stand-in for "no reading"
        self.layers = nn.ModuleList([GraphLayer(dim, heads, T, drop) for _ in range(layers)])
        self.trust = nn.Linear(dim, 1)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Dropout(drop), nn.Linear(dim, 3))
        e, g = edge_types(T, 3, time_edges)
        self.register_buffer("etype", e); self.register_buffer("gapt", g)

    def forward(self, wifi, imu, mag, on):
        x = [f((v - getattr(self, f"{k}_mean")) / getattr(self, f"{k}_std"))
             for f, v, k in zip(self.enc, (wifi, imu, mag), ("wifi", "imu", "mag"))]
        x = torch.stack(x, 2)                                           # B, T, sensor, dim
        B, T, S, D = x.shape
        x = torch.where(on.unsqueeze(-1), x, self.missing.expand(B, T, S, D)).reshape(B, T * S, D)
        send = on.reshape(B, T * S)
        for layer in self.layers:
            x = layer(x, self.etype, self.gapt, send)
        x = x.view(B, T, S, D)
        live = on | ~on.any(-1, keepdim=True)                           # if everything died, use all nodes
        trust = self.trust(x).squeeze(-1).masked_fill(~live, -1e9).softmax(-1)
        out = self.head((trust.unsqueeze(-1) * x).sum(2))
        return out * self.y_std + self.y_mean, trust


class PlainGRU(nn.Module):
    """Fair neural baseline: glue all sensors together and run an ordinary GRU."""

    def __init__(self, stats, dim=128, drop=0.2):
        super().__init__()
        for k, v in stats.items():
            self.register_buffer(k, torch.as_tensor(v, dtype=torch.float32))
        d = sum(len(stats[f"{m}_mean"]) for m in ("wifi", "imu", "mag")) + 3
        self.inp = nn.Sequential(nn.Linear(d, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(drop))
        self.gru = nn.GRU(dim, dim, batch_first=True)
        self.head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Dropout(drop), nn.Linear(dim, 3))

    def forward(self, wifi, imu, mag, on):
        x = [((v - getattr(self, f"{k}_mean")) / getattr(self, f"{k}_std")) * on[..., i:i + 1]
             for i, (v, k) in enumerate(zip((wifi, imu, mag), ("wifi", "imu", "mag")))]
        h, _ = self.gru(self.inp(torch.cat(x + [on.float()], -1)))
        return self.head(h) * self.y_std + self.y_mean, on.float()
