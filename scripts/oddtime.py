import numpy as np, pandas as pd, json

J = json.load(open("work/occ.json"))
t0, T = J["t0"], J["T"]
o = np.unpackbits(np.load("work/occ.npy"), axis=1)[:, :T]
act = o.sum(1) > 0
fl = o[act].mean(0)
n = act.sum()
S = pd.read_parquet("work/hispell.parquet")
h = np.zeros(T + 1)
np.add.at(h, S.s.values, 1)
np.add.at(h, (S.s + S.len).clip(upper=T).values, -1)
h = np.cumsum(h)[:T]
N = S.n.nunique()
q = pd.read_parquet("work/quality2.parquet").set_index("week")
q = q[(q.n >= 500) & (q.ev >= 100)]
W = ((np.arange(T) + t0) * 900 // 86400 + 3) // 7
g = np.where(
    q.share.reindex(W).values > 0.05, "stream fails", np.where(q.hi.reindex(W).values > 0.05, "odd", "both pass")
)
g[~np.isin(W, q.index)] = "none"
gap = np.load("work/gap0.npy")
for k in ("stream fails", "odd", "both pass"):
    m = (g == k) & ~gap
    x = h[m] / N
    b = fl[m]
    tot = x.sum()
    print(
        k,
        "slots",
        m.sum(),
        "mean job share",
        round(b.mean(), 2),
        "mean hidden share",
        round(x.mean(), 3),
        "| hidden time by job share <20%,20-60,60-90,>90:",
        [round(x[(b >= a) & (b < c)].sum() / tot, 2) for a, c in ((0, 0.2), (0.2, 0.6), (0.6, 0.9), (0.9, 1.1))],
        "| hidden time in slots where >30% nodes hidden",
        round(x[x > 0.3].sum() / tot, 2),
        "recorded+hidden",
        round((b + x).mean(), 2),
    )
wk = (
    pd.DataFrame(dict(w=W, x=h / N, b=fl))[(g == "odd") & ~gap]
    .groupby("w")
    .agg(hid=("x", "mean"), mx=("x", "max"), job=("b", "mean"))
    .sort_values("hid", ascending=False)
    .head(12)
)
wk.index = [str(pd.Timestamp((k * 7 - 3) * 86400, unit="s"))[:10] for k in wk.index]
print(wk.round(2).to_string())
