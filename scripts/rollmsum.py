# matched forest on the clean rolling weeks: median per-node AUC of within-block ranks, weekly bootstrap
import numpy as np, json, glob, pandas as pd

gap = np.load("work/gapr5.npy")
J = json.load(open("work/occ.json"))
t0, T = J["t0"], J["T"]
rng = np.random.default_rng(0)
N = []
for p in sorted(glob.glob("work/rollm/*.npz")):
    z = np.load(p)
    k = z["ts"] // 900 - t0
    f = np.isfinite(z["mt"]) & ~gap[k]
    b = z["ts"].astype("datetime64[s]").astype("datetime64[M]").astype(int) // 4
    s = pd.Series(z["mt"][f]).groupby(b[f]).rank(pct=True).values
    N.append((s, z["y"][f], z["idle"][f], (z["ts"][f] // 86400 + 3) // 7))
wk = np.unique(np.concatenate([x[3] for x in N]))
P = []
for s, y, i, w in N:
    for nm, m in (("mt_all", np.ones(len(y), bool)), ("mt_idle", i)):
        if y[m].sum() < 5 or (~y[m]).sum() < 50:
            continue
        e = (np.clip(s[m], 0, 0.9999) * 200).astype(int)
        h = np.zeros((2, len(wk), 200), "f4")
        np.add.at(h, (y[m].astype(int), np.searchsorted(wk, w[m]), e), 1)
        P.append((nm, h))


def sc(c):
    o = {"mt_all": [], "mt_idle": []}
    for nm, h in P:
        a = c @ h[0]
        b = c @ h[1]
        d = a.sum() * b.sum()
        if d > 0:
            o[nm].append((b * (np.cumsum(a) - a / 2)).sum() / d)
    return {k: np.median(v) for k, v in o.items()}


q = sc(np.ones(len(wk)))
B = [sc(np.bincount(rng.integers(0, len(wk), len(wk)), minlength=len(wk)).astype(float)) for _ in range(300)]
R = {
    k: [float(q[k]), *map(float, np.quantile([b[k] for b in B], [0.025, 0.975])), sum(n == k for n, _ in P)] for k in q
}
R["weeks"] = len(wk)
print(len(N), R)
json.dump(R, open("work/rollm_r5.json", "w"))
