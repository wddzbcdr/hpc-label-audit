import numpy as np, json, glob, pandas as pd

J = json.load(open("work/occ.json"))
t0, T = J["t0"], J["T"]
o = np.unpackbits(np.load("work/occ.npy"), axis=1)[:, :T].astype(bool)
fl = o.mean(0)
d = np.diff(np.r_[0, (fl < 0.01).astype(int), 0])
gap = np.zeros(T, bool)
for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
    if b - a >= 144:
        gap[max(0, a - 96) : b + 96] = 1
W = ((np.arange(T) + t0) * 900 // 86400 + 3) // 7
w0 = W[0]
H = np.zeros(W[-1] - w0 + 1)
C = H.copy()
for p in sorted(glob.glob("work/red/rack_*.parquet")):
    d = pd.read_parquet(p, columns=["node", "ts", "lab", "pw"], filters=[("lab", "==", 0)])
    d = d[np.isfinite(d.pw) & (d.node != "388")]
    for n, g in d.groupby("node"):
        k = g.ts.values // 900 - t0
        q = (k >= 0) & (k < T)
        k = k[q]
        pw = g.pw.values[q]
        hi = pw > 1.15 * np.quantile(pw, 0.05)
        m = ~gap[k] & ~o[int(n), k]
        np.add.at(C, W[k[m]] - w0, 1)
        np.add.at(H, W[k[m]] - w0, hi[m])
    del d
r = H / np.maximum(C, 1)
pd.DataFrame(dict(week=np.arange(len(r)) + w0, n=C, hi=r)).to_parquet("work/quality.parquet")
for th in (0.02, 0.05, 0.1):
    ok = (r <= th) & (C >= 500)
    np.save(f"work/gapq{int(th * 100)}.npy", gap | ~ok[W - w0])
    print(
        th,
        "weeks kept",
        ok.sum(),
        "of",
        (C >= 500).sum(),
        "from 2021-01:",
        (ok & ((np.arange(len(r)) + w0) * 7 * 86400 > 1609459200)).sum(),
    )
np.save("work/gap0.npy", gap)
