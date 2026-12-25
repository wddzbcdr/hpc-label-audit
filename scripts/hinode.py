import numpy as np, json, glob, pandas as pd, pyarrow.parquet as pq, re

J = json.load(open("work/occ.json"))
t0, T = J["t0"], J["T"]
O = np.load("work/occ.npy", mmap_mode="r")
gap = np.load("work/gap0.npy")
R = []
S = []
for p in sorted(glob.glob("work/red/rack_*.parquet"))[::3]:
    d = pd.read_parquet(p, columns=["node", "ts", "lab", "pw"], filters=[("lab", "==", 0)])
    d = d[np.isfinite(d.pw) & (d.node != "388")]
    for n, g in d.groupby("node"):
        k = g.ts.values // 900 - t0
        q = (k >= 0) & (k < T)
        k = k[q]
        pw = g.pw.values[q]
        h = pw > 1.15 * np.quantile(pw, 0.05)
        b = np.unpackbits(np.asarray(O[int(n)]))[:T].astype(bool)[k]
        g0 = gap[k]
        m = (k * 900 + t0 * 900).astype("datetime64[s]").astype("datetime64[M]")
        for M in np.unique(m):
            s = (m == M) & ~g0
            if s.sum() > 200:
                R.append((M, int(n), (s & ~b).sum() / s.sum(), (s & ~b & h).sum() / s.sum(), s.sum()))
        z = np.zeros(T + 1, "i1")
        z[k[h & ~b & ~g0]] = 1
        e = np.diff(np.r_[0, z])
        a = np.nonzero(e == 1)[0]
        c = np.nonzero(e == -1)[0]
        S += [(int(n), x, y - x) for x, y in zip(a, c)]
D = pd.DataFrame(R, columns=["m", "n", "nojob", "hi_nojob", "ns"])


def f(g):
    v = np.sort(g.hi_nojob.values)[::-1]
    return pd.Series(
        dict(
            nodes=len(g),
            nojob=g.nojob.mean(),
            hi_nojob=g.hi_nojob.mean(),
            nodes_gt80=(v > 0.8).mean(),
            nodes_gt20=(v > 0.2).mean(),
            nodes_zero=(v < 0.02).mean(),
            top10pct_share=v[: max(1, len(v) // 10)].sum() / max(v.sum(), 1e-9),
        )
    )


print(D.groupby("m")[["nojob", "hi_nojob"]].apply(f).round(3).to_string())
S = pd.DataFrame(S, columns=["n", "s", "len"])
S["h"] = S.len / 4
print(
    "spells",
    len(S),
    "share of time in spells longer than 24h/7d",
    round(S.h[S.h > 24].sum() / S.h.sum(), 2),
    round(S.h[S.h > 168].sum() / S.h.sum(), 2),
)
S.to_parquet("work/hispell.parquet")
D.astype({"m": str}).to_parquet("work/hinode.parquet")
x = S[S.h > 24].sort_values("h").tail(12)
print(x.assign(start=pd.to_datetime((x.s + t0) * 900, unit="s")).to_string())
