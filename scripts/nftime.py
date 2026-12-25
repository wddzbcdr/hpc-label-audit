# NODE_FAIL jobs: signed time from job end to the first anomalous sample of any of its nodes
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
    s = int(e) // 900 * 900
    c = 0
    D = []
    pre = []
    for n in g.n:
        if n not in L:
            continue
        t, y = L[n]
        i, k = np.searchsorted(t, [s - 3600, s + 4500])
        if np.searchsorted(t, s + 4500) - np.searchsorted(t, s - 900) < 3:
            continue
        c += 1
        D += [int(v - s) // 900 for v in t[i:k][y[i:k]]]
        pre.append(bool(y[np.searchsorted(t, s - 4500) : np.searchsorted(t, s - 900)].any()))
    r.append(
        (
            len(g),
            c,
            min(D) if D else 99,
            min([v for v in D if v >= -1], default=99),
            any(pre),
            any(s + z * 900 in S for z in range(-1, 5)),
        )
    )
r = pd.DataFrame(r, columns="nodes cov first first1 pre sh".split())
r = r[r["cov"] == r.nodes]
o = {}
for k, x in dict(
    all=r, single=r[r.nodes == 1], multi=r[r.nodes > 1], iso=r[~r.sh], iso_single=r[(~r.sh) & (r.nodes == 1)]
).items():
    o[k] = dict(
        jobs=len(x),
        same_or_adjacent=float((x.first1 <= 1).mean()),
        within30=float((x.first1 <= 2).mean()),
        within60=float((x.first1 <= 4).mean()),
        already=float(x.pre.mean()),
        dist={int(a): int(b) for a, b in x.first1.value_counts().sort_index().items()},
    )
json.dump(o, open("results/nftime.json", "w"), indent=1)
print(json.dumps(o))
