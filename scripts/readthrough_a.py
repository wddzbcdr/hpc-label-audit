# Checks prompted by the author's read-through: gap used to join runs, drain share definitions, unknown state, weeks per role
import pandas as pd, numpy as np, glob, json

A = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob("results/months/*.parquet"))]).sort_values(["node", "ts"])
R = {}
print(A.lab.value_counts())
R["unknown"] = {
    int(k): dict(n=len(g), iso=float((~g.shared.astype(bool)).mean()), dr=float(g.dr.mean()), hw=float(g.hw.mean()))
    for k, g in A.groupby("lab")
}
for h in (0, 0.5, 1, 2, 6, 12):
    ep = ((A.node != A.node.shift()) | (A.ts - A.ts.shift() > max(h, 0.25) * 3600)).cumsum()
    g = A.groupby(ep.values).agg(
        sh=("shared", "first"),
        d0=("dr", "first"),
        dx=("dr", "max"),
        dm=("dr", "mean"),
        s=("ts", "first"),
        t=("ts", "last"),
        u=("lab", lambda x: (x == 3).all()),
    )
    i = g[~g.sh.astype(bool)]
    I = A[~A.shared.astype(bool)]
    m = I.groupby(ep[~A.shared.astype(bool)].values).dr.mean()
    m = m[m.index.isin(i.index)]
    R[f"gap{h}"] = dict(
        events=len(g),
        isolated=len(i),
        mean_share=float(m.mean()),
        ever=float(i.dx.astype(bool).mean()),
        first=float(i.d0.astype(bool).mean()),
        all_unknown=float(i.u.mean()),
        kept2h=float(((g.t - g.s) / 3600 + 0.25 >= 2).mean()),
    )
q = pd.read_parquet("results/quality2.parquet")
k = q[(q.share <= 0.05)]
wk = k.week.values
mon = pd.to_datetime((wk * 7 - 3) * 86400, unit="s")
b = ((mon.year - 1970) * 12 + mon.month - 1) // 4
R["weeks_by_block"] = {str(x): int((b == x).sum()) for x in np.unique(b)}
R["weeks_kept"] = len(k)
json.dump(R, open("results/readthrough_a.json", "w"), indent=1)
print(json.dumps(R, indent=0))
