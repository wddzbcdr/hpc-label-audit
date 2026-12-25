# is the job table complete? share of jobless normal samples that draw clearly more than the node's idle power, by month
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
L = []
for p in sorted(glob.glob("work/red/rack_*.parquet"))[::4]:
    d = pd.read_parquet(p, columns=["node", "ts", "lab", "pw"])
    d = d[np.isfinite(d.lab) & np.isfinite(d.pw) & (d.node != "388")]
    k = d.ts.values // 900 - t0
    q = (k >= 0) & (k < T)
    d, k = d[q], k[q]
    g = ~gap[k]
    d, k = d[g].copy(), k[g]
    n = d.node.astype(int).values
    d["busy"] = o[n, k]
    d["near"] = o[n, np.minimum(k + 1, T - 1)] | o[n, np.maximum(k - 1, 0)]
    thr = d.groupby("node").pw.transform(lambda x: x.quantile(0.05)) * 1.15
    d["hi"] = d.pw > thr
    d["m"] = d.ts.values.astype("datetime64[s]").astype("datetime64[M]")
    L.append(d.assign(an=d.lab > 0).groupby(["m", "an", "busy", "near"]).hi.agg(["sum", "size"]).reset_index())
    del d
D = pd.concat(L).groupby(["m", "an", "busy", "near"]).sum().reset_index()
f = lambda q: (lambda g: g["sum"] / g["size"])(D[q].groupby("m")[["sum", "size"]].sum())
N = ~D.an
b = D[N].groupby(["m", "busy"])["size"].sum().unstack()
print(
    pd.DataFrame(
        dict(
            busy=b[True] / (b[True] + b[False]),
            hi_busy=f(N & D.busy),
            hi_jobless=f(N & ~D.busy),
            hi_jobless_notnear=f(N & ~D.busy & ~D.near),
            hi_anom=f(D.an & ~D.busy),
            n_jobless=b[False],
        )
    )
    .round(3)
    .to_string()
)
