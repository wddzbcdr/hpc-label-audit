# per NODE_FAIL job on Marconi100: is ANY of its nodes labelled anomalous around the end? (a multi-node job fails when one node does)
import pandas as pd, numpy as np, glob, json

NF = pd.DataFrame(np.load("work/nodefail.npy"), columns=["n", "a", "e", "j"]).drop_duplicates()
S = set(np.load("work/shared.npy").tolist())
L = {}
for p in sorted(glob.glob("work/red/rack_*.parquet")):
    d = pd.read_parquet(p, columns=["ts", "lab", "node"])
    d = d[d.lab.notna()]
    for n, x in d[d.node.astype(str).astype(int).isin(NF.n)].groupby("node", observed=True):
        x = x.sort_values("ts")
        L[int(n)] = (x.ts.values, x.lab.values > 0)
r = []
for (j, a, e), g in NF.groupby(["j", "a", "e"]):
    c = h = b = 0
    s = int(e) // 900 * 900
    for n in g.n:
        if n not in L:
            continue
        t, y = L[n]
        i, k = np.searchsorted(t, [s - 900, s + 4500])
        if k - i < 3:
            continue
        c += 1
        h += y[i:k].any()
        b += y[np.searchsorted(t, s - 4500) : i].any()
    r.append((j, e, len(g), c, h, b, any(s + z * 900 in S for z in range(-1, 5))))
r = pd.DataFrame(r, columns=["j", "e", "nodes", "cov", "hit", "before", "sh"])
r = r[(r["cov"] == r.nodes)]
ru = r[~r.sh]
one = ru[ru.nodes == 1]
o = dict(
    jobs=len(r),
    shared=float(r.sh.mean()),
    any_hit=float((r.hit > 0).mean()),
    iso_jobs=len(ru),
    iso_any=float((ru.hit > 0).mean()),
    iso_nodes_hit=float(ru.hit.sum() / ru.nodes.sum()),
    single_iso=len(one),
    single_iso_hit=float((one.hit > 0).mean()),
    days=int((r.e // 86400).nunique()),
    iso_days=int((ru.e // 86400).nunique()),
    top3=float((r.e // 86400).value_counts()[:3].sum() / len(r)),
)
json.dump(o, open("results/nfjob.json", "w"), indent=1)
print(o)
