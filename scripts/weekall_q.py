# E2: whole period, untrained scores, weekly block bootstrap
import numpy as np, json, glob, pandas as pd, sys

sys.argv = ["x", "1"]
exec(open("scripts/weekboot.py").read().split("F = [p for p")[0])
import os

gap = np.load(os.environ["GAP"])
wk = lambda ts: (ts // 86400 + 3) // 7
L = []
for p in glob.glob("work/red/rack_*.parquet"):
    d = pd.read_parquet(p)
    d = d[np.isfinite(d.lab) & (d.node != "388")]
    k = d.ts.values // 900 - t0
    q = (k >= 0) & (k < T)
    d = d[q]
    k = k[q]
    g = ~gap[k]
    d = d[g]
    k = k[g]
    n = d.node.astype(int).values
    idle = ~o[n, k]
    L.append(
        pd.DataFrame(
            dict(
                n=n.astype("i4"),
                k=k.astype("i4"),
                y=d.lab.values > 0,
                s=-np.where(np.isnan(d.pw.values), -1, d.pw.values).astype("f4"),
                m=np.isnan(d.pw.values),
                idle=idle,
            )
        )
    )
D = pd.concat(L, ignore_index=True)
D["sh"] = np.isin((D.k.values + t0) * 900, S)
D["w"] = wk((D.k.values.astype("i8") + t0) * 900)
allw, D["w"] = np.unique(D.w.values, return_inverse=True)
H = len(allw)
print(len(D), "weeks", H, "nodes", D.n.nunique())
yw = np.bincount(D.w[D.y], minlength=H)
print(
    "weeks with half of the anomalous samples",
    int((np.cumsum(np.sort(yw)[::-1]) < yw.sum() / 2).sum() + 1),
    "largest share",
    (yw.max() / yw.sum()).round(3),
)
B = 400
rng = np.random.default_rng(0)
C = np.vstack([np.ones(H), [np.bincount(rng.integers(0, H, H), minlength=H) for _ in range(B)]]).astype(float)
R = {}
for n, g in D.groupby("n"):
    if n % 3:
        continue
    y = g.y.values
    id = g.idle.values
    sh = g.sh.values
    s = g.s.values
    w = g.w.values
    mi = g.m.values
    for nm, mk in (("powermiss", np.ones(len(y), bool)), ("power", ~mi)):
        for v, m in (("all", mk), ("idle", mk & id), ("iso", mk & id & ~sh)):
            Y = y[m]
            if not 5 <= Y.sum() <= len(Y) - 50:
                continue
            u = np.unique(np.round(s[m]), return_inverse=True)[1]
            q = w[m]
            K = u.max() + 1
            P = np.zeros((K, H), "f4")
            N = np.zeros((K, H), "f4")
            np.add.at(P, (u[Y], q[Y]), 1)
            np.add.at(N, (u[~Y], q[~Y]), 1)
            a = P @ C.T
            b = N @ C.T
            A = a.sum(0)
            Bn = b.sum(0)
            with np.errstate(all="ignore"):
                R.setdefault(nm + "_" + v, {})[n] = (a * (np.cumsum(b, 0) - b / 2)).sum(0) / (A * Bn)
res = {"weeks": H}
for q, r in R.items():
    M = np.array(list(r.values()))
    b = np.nanmedian(M[:, 1:], 0)
    res[q] = [float(np.median(M[:, 0])), *map(float, np.nanquantile(b, [0.025, 0.975])), len(M)]
    print(q, np.round(res[q], 3))
for nm in ("powermiss", "power"):
    a, b = R[nm + "_all"], R[nm + "_idle"]
    c = [n for n in a if n in b]
    X = np.array([a[n] for n in c])
    Y = np.array([b[n] for n in c])
    z = np.nanmedian(X, 0) - np.nanmedian(Y, 0)
    res[nm + "_diff"] = [float(z[0]), *map(float, np.quantile(z[1:], [0.025, 0.975]))]
    print(nm, "diff", np.round(res[nm + "_diff"], 3))
json.dump(res, open("work/weekall_q" + os.environ["GAP"][-6:-4].strip("q") + ".json", "w"), indent=1)
