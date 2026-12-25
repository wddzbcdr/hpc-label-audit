# Checks after the fourth review: week rule without the count of normal samples, distinct candidate thresholds, silence across test blocks, and which events two models share.
import json, sys, numpy as np, pandas as pd

R = {}
q = pd.read_parquet("results/quality2.parquet").reset_index()
y = lambda a: int(((q.share <= 0.05) & (q.ev >= 100) & a).sum())
R["weeks"] = dict(all_rules=y(q.n >= 500), without_500=y(q.share <= 1))
f = json.load(open("results/folds_main.json"))["folds"]
r = [x["ranks"] for x in f]
R["ranks"] = dict(calibrations=len(r), lo=min(r), hi=max(r))
for w in ("main", "short", "long"):
    d = pd.read_parquet(f"results/alerts_{w}.parquet")
    z = []
    for (s, b), g in d.groupby(["set", "bud"]):
        g = g.sort_values(["node", "t", "fold"])
        k = (g.node.diff() == 0) & (g.t.diff() < 4) & (g.fold.diff() != 0)
        z += [
            dict(set=s, target=int(b), node=int(a), minutes=int(m) * 15, kind=c)
            for a, m, c in zip(g.node[k], g.t.diff()[k], g.kind[k])
        ]
    R["silence_" + w] = z
    for B in (5, 50):
        E = {
            s: set(map(tuple, d[(d.set == s) & (d.bud == B) & (d.kind == "timely")][["node", "ev"]].astype(int).values))
            for s in "ABC"
        }
        R[f"{w}_{B}"] = dict(
            history=len(E["A"]),
            both=len(E["C"]),
            shared=len(E["A"] & E["C"]),
            both_only=len(E["C"] - E["A"]),
            history_only=len(E["A"] - E["C"]),
        )
print(json.dumps(R, indent=1))
json.dump(R, open("results/review4.json", "w"), indent=1)
