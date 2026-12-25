# isolated outages by length, drain at onset, job just before, alarm class at/before onset
import pandas as pd, numpy as np, glob, json

J = json.load(open("occ.json"))
t0, T = J["t0"], J["T"]
o = np.unpackbits(np.load("occ.npy"), axis=1)[:, :T].astype(bool)
A = pd.concat([pd.read_parquet(p) for p in glob.glob("results/months/*.parquet")]).sort_values(["node", "ts"])
A["k"] = A.ts // 900 - t0
g = (A.node != A.node.shift()) | (A.ts - A.ts.shift() > 6 * 3600)
A["ep"] = g.cumsum()
e = (
    A.groupby("ep")
    .agg(
        node=("node", "first"),
        s=("ts", "first"),
        t=("ts", "last"),
        n=("ts", "size"),
        sh=("shared", "first"),
        shm=("shared", "mean"),
        dr0=("dr", "first"),
        drm=("dr", "mean"),
        hwm=("hw", "mean"),
    )
    .reset_index()
)
e["h"] = (e.t - e.s) / 3600 + 0.25
e = e[~e.sh]
k = e.s.values // 900 - t0
q = (k > 4) & (k < T)
e = e[q].copy()
k = k[q]
e["busy1h"] = [o[n, i - 4 : i].any() for n, i in zip(e.node, k)]
e["len"] = pd.cut(
    e.h, [0, 0.3, 1, 6, 24, 96, 1e5], labels=["1 slot", "<1h", "1-6h", "6-24h", "1-4d", ">4d"], include_lowest=True
)
print(len(e))
print(
    e.groupby("len", observed=True)
    .agg(
        n=("n", "size"),
        samples=("n", "sum"),
        dr0=("dr0", "mean"),
        dr=("drm", "mean"),
        hw=("hwm", "mean"),
        busy=("busy1h", "mean"),
        nodes=("node", "nunique"),
    )
    .round(2)
)
L = e[(e.h >= 24)]
print(
    "long busy",
    len(L[L.busy1h]),
    "test part (after 2022-04)",
    (pd.to_datetime(L[L.busy1h].s, unit="s") > "2022-04-01").sum(),
    "by month",
    pd.to_datetime(L.s, unit="s").dt.to_period("M").value_counts().sort_index().tolist(),
)
e.to_parquet("ad/outages.parquet")
