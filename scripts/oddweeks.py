import pandas as pd, numpy as np

S = pd.read_parquet("work/hispell.parquet")
S["week"] = (S.s + 1762000) * 0
import json

t0 = json.load(open("work/occ.json"))["t0"]
S["week"] = ((S.s + t0) * 900 // 86400 + 3) // 7
q = pd.read_parquet("work/quality2.parquet").set_index("week")
q = q[(q.n >= 500) & (q.ev >= 100)]
S = S.join(q[["share", "hi"]], on="week").dropna()
S["grp"] = np.where(S.share > 0.05, "stream fails", np.where(S.hi > 0.05, "only power fails", "both pass"))
S["c"] = S.groupby("s").n.transform("count")
print(
    S.groupby("grp")
    .apply(
        lambda g: pd.Series(
            dict(
                spells=len(g),
                med_h=g.h.median(),
                over24=(g.h[g.h > 24].sum() / g.h.sum()),
                together=(g.c[g.len >= 4] >= 5).mean(),
                nodes=g.n.nunique(),
                h=g.h.sum(),
            )
        ),
        include_groups=False,
    )
    .round(2)
    .to_string()
)
o = S[S.grp == "only power fails"].groupby(["week", "n"]).h.sum().groupby("week").agg(["size", "median", "max"])
print(o.T.round(0).to_string()[:900])
G = S.groupby("grp")
json.dump(
    {k: dict(med=float(g.h.median()), tog=float((g.c[g.len >= 4] >= 5).mean())) for k, g in G},
    open("work/oddweeks.json", "w"),
)
