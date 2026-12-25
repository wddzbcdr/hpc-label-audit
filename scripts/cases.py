import numpy as np, pandas as pd, json, glob

J = json.load(open("work/occ.json"))
t0, T = J["t0"], J["T"]
o = np.unpackbits(np.load("work/occ.npy"), axis=1)[:, :T].astype(bool)
act = o.sum(1) > 0
fl = o[act].mean(0)
S = pd.read_parquet("work/hispell.parquet")
S["week"] = ((S.s + t0) * 900 // 86400 + 3) // 7
q = pd.read_parquet("work/quality2.parquet").set_index("week")
q = q[(q.n >= 500) & (q.ev >= 100)]
odd = q.index[(q.share <= 0.05) & (q.hi > 0.05)]
S = S[S.week.isin(odd)]
g = (
    S.groupby(["week", "s"])
    .agg(
        n=("n", "nunique"),
        nh=("h", "sum"),
        med=("h", "median"),
        q1=("h", lambda x: x.quantile(0.1)),
        q9=("h", lambda x: x.quantile(0.9)),
    )
    .reset_index()
)
g = g[g.n >= 20].sort_values("nh", ascending=False)
print(len(g), "groups >=20 nodes")
c = g.drop_duplicates("week").head(3)
need = set(S.merge(c[["week", "s"]], on=["week", "s"]).n)
Q = []
for p in glob.glob("work/red/rack_*.parquet"):
    h = pd.read_parquet(p, columns=["node", "ts", "pw"])
    h = h[h.node.isin([str(x) for x in need])]
    Q.append(
        pd.DataFrame(
            dict(node=h.node.astype(int).astype("int16"), k=(h.ts // 900 - t0).astype("int32"), pw=h.pw.astype("f4"))
        )
    )
    del h
P = pd.concat(Q)
st = sorted(glob.glob("data/jobs/slurm_stream/*"))
d = pd.read_parquet(st[0])
print(st[:2], d.dtypes.to_dict(), d.head(2).to_string())
out = []
for r in c.itertuples():
    s = S[(S.week == r.week) & (S.s == r.s)]
    N = set(s.n)
    L = int(s.len.median())
    p = P[P.node.isin(N)]
    bz = p[(p.k >= 0) & (p.k < T)]
    bz = bz[o[bz.node.values, bz.k.values]].groupby("node").pw.median()
    w = p[(p.k >= r.s) & (p.k < r.s + L)].groupby("node").pw.mean()
    b4 = p[(p.k >= r.s - 4) & (p.k < r.s)].groupby("node").pw.mean()
    af = p[(p.k >= r.s + L) & (p.k < r.s + L + 4)].groupby("node").pw.mean()
    x = dict(
        start=str(pd.Timestamp((r.s + t0) * 900, unit="s")),
        nodes=len(N),
        median_h=float(s.h.median()),
        p10_h=float(s.h.quantile(0.1)),
        p90_h=float(s.h.quantile(0.9)),
        node_hours=float(s.h.sum()),
        power_vs_busy=float((w / bz).median()),
        before=float((b4 / bz).median()),
        after=float((af / bz).median()),
        busy_share_machine=float(fl[r.s : r.s + L].mean()),
        same_end=float((s.len == s.len.mode()[0]).mean()),
        had_job_before=float(o[list(N), r.s - 1].mean()),
        had_job_after=float(np.mean([o[a, min(T - 1, b + 1)] for a, b in zip(s.n, s.s + s.len)])),
        node_min=min(N),
        node_max=max(N),
    )
    out.append(x)
    print(json.dumps(x))
json.dump(out, open("work/cases.json", "w"), indent=1)
