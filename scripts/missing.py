# missing node power as a signal: fleet-wide, excl. node 388
import pandas as pd, numpy as np, glob, json
from sklearn.metrics import roc_auc_score as A

O = []
S = np.load("work/shared.npy")
for p in sorted(glob.glob("work/red/rack_*.parquet")):
    d = pd.read_parquet(p, columns=["ts", "lab", "node", "pw"])
    d = d[d.lab.notna() & (d.node.astype(str) != "388")].sort_values(["node", "ts"])
    for n, x in d.groupby("node", observed=True):
        y = x.lab.values > 0
        na = x.pw.isna().values
        c = int(len(x) * 0.8)
        sh = np.isin(x.ts.values, S)
        r = dict(
            node=str(n),
            n=len(x),
            pos=int(y.sum()),
            na_pos=int(na[y].sum()),
            na_neg=int(na[~y].sum()),
            pos_sh=int((y & sh).sum()),
            na_pos_sh=int((na & y & sh).sum()),
        )
        t = y[c:]
        q = x.pw.values[c:]
        m = na[c:]
        if 0 < t.sum() < len(t):
            r["auc_na"] = A(t, m)
            r["auc_fill"] = A(t, np.where(m, 1e9, -np.nan_to_num(q)))
            if 0 < t[~m].sum() < (~m).sum():
                r["auc_drop"] = A(t[~m], -q[~m])
        O.append(r)
o = pd.DataFrame(O)
o.to_csv("results/missing.csv", index=False)
print(
    len(o),
    "share of anomalous rows w/o power",
    o.na_pos.sum() / o.pos.sum(),
    "normal",
    o.na_neg.sum() / (o.n - o.pos).sum(),
    "in shared",
    o.na_pos_sh.sum() / o.pos_sh.sum(),
    "isolated",
    (o.na_pos - o.na_pos_sh).sum() / (o.pos - o.pos_sh).sum(),
)
print("P(anom|missing)", o.na_pos.sum() / (o.na_pos + o.na_neg).sum())
print(o[["auc_na", "auc_fill", "auc_drop"]].describe())
