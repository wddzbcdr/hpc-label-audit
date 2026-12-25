import pandas as pd, numpy as np, glob, json
from sklearn.metrics import roc_auc_score as A

J = json.load(open("work/occ.json"))
t0, T = J["t0"], J["T"]
O = np.unpackbits(np.load("work/occ.npy"), axis=1)[:, :T].astype(bool)
S = np.load("work/shared.npy")
CUT = pd.Timestamp("2022-03-27", tz="UTC").timestamp()
fl = O.mean(0)
d = np.diff(np.r_[0, (fl < 0.01).astype(int), 0])
gap = np.zeros(T, bool)
for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
    if b - a >= 144:
        gap[max(0, a - 96) : b + 96] = 1
i = np.arange(T)
last = np.maximum.accumulate(np.where(O, i, -1), 1)
R = []
for p in sorted(glob.glob("work/red/rack_*.parquet")):
    D = pd.read_parquet(p, columns=["ts", "lab", "node"])
    D = D[D.lab.notna()]
    P = []
    for n, x in D.groupby("node", observed=True):
        if str(n) == "388":
            continue
        x = x.sort_values("ts")
        ts = x.ts.values
        b = x.lab.values > 0
        w = np.nonzero(b)[0]
        j = np.searchsorted(w, np.arange(len(ts)), "right")
        nx = np.full(len(ts), np.inf)
        sh = np.zeros(len(ts), bool)
        o = j < len(w)
        if len(w):
            nx[o] = ts[w[j[o]]] - ts[o]
            sh[o] = np.isin(ts[w[j[o]]], S)
        k = (ts >= CUT) & ~b
        c = ts // 900 - t0
        k &= c < T
        k[k] &= ~gap[c[k]]
        q = c[k]
        n = int(n)
        P.append(np.c_[nx[k], sh[k], ~O[n, q], q - last[n, q]])
    if not P:
        continue
    P = np.concatenate(P)
    rack = p.split("_")[-1][:-8]
    for h in (1, 6, 24):
        y = P[:, 0] <= h * 3600
        sh = P[:, 1] > 0
        r = dict(rack=rack, h=h)
        for v, w in (("onset", np.ones(len(y), bool)), ("unsh", ~(y & sh))):
            if y[w].sum() >= 5:
                r[v + "_nojob"] = A(y[w], P[w, 2])
                r[v + "_since"] = A(y[w], P[w, 3])
                r[v + "_tpr"] = P[w, 2][y[w]].mean()
                r[v + "_fpr"] = P[w, 2][~y[w]].mean()
        R.append(r)
R = pd.DataFrame(R)
R.to_csv("results/jobpred.csv", index=False)
print(R.groupby("h").median(numeric_only=True).round(3).to_string(), R.groupby("h").count().rack.tolist())
