# which raw check does the public label follow, and are flagged nodes marked as drained? usage: nagios.py 21-09
import pandas as pd, numpy as np, glob, sys, json, pyarrow.parquet as pq, pyarrow.compute as pc

mth = sys.argv[1]
t = pq.read_table(
    glob.glob(f"work/raw/year_month={mth}/plugin=nagios_pub/metric=state/*.parquet")[0],
    columns=["timestamp", "value", "description", "node", "nagiosdrained", "host_group"],
)
t = t.filter(pc.or_(pc.greater(t["value"], 0), pc.equal(t["nagiosdrained"], "1")))
r = t.to_pandas()
r = r[r.host_group.str.contains("compute")]
r["ts"] = r.timestamp.astype("int64") // 1000 // 900 * 900
r["node"] = r.node.astype(str)
r["dr"] = r.nagiosdrained == "1"
L = []
for p in glob.glob("work/red/rack_*.parquet"):
    x = pd.read_parquet(p, columns=["ts", "lab", "node"])
    x = x[x.lab.notna() & (x.ts >= r.ts.min()) & (x.ts <= r.ts.max())]
    x["node"] = x.node.astype(str)
    L.append(x)
L = pd.concat(L)
pos = L[L.lab > 0]
key = set(zip(pos.node, pos.ts))
S = set(np.load("work/shared.npy").tolist())
print(
    "labelled",
    len(L),
    "anomalous",
    len(pos),
    "values",
    pos.lab.value_counts().to_dict(),
    "in shared slots",
    int(pos.ts.isin(S).sum()),
)
v = r[r.value > 0].copy()
a = v.groupby(["node", "ts", "description"]).value.max().reset_index()
allk = set(zip(L.node, L.ts))
a["k"] = list(zip(a.node, a.ts))
a = a[[k in allk for k in a.k]]
a["y"] = [k in key for k in a.k]
o = []
for lo in (1, 2):
    for d, g in a[a.value >= lo].groupby("description"):
        n = len(g)
        h = int(g.y.sum())
        o.append((lo, d, n, h / n, h / len(key), (h / (n + len(key) - h))))
print(
    pd.DataFrame(o, columns=["min", "check", "fired", "P(label|fired)", "P(fired|label)", "jaccard"])
    .sort_values("jaccard", ascending=False)
    .head(14)
    .round(3)
    .to_string()
)
dk = set(zip(r.node[r.dr], r.ts[r.dr])) & allk
sh = {k for k in key if k[1] in S}
iso = key - sh
rep = dict(
    month=mth,
    anom=len(key),
    shared=len(sh),
    drained_slots=len(dk),
    drained_of_label=len(dk & key) / len(key),
    drained_of_shared=len(dk & sh) / max(len(sh), 1),
    drained_of_isolated=len(dk & iso) / max(len(iso), 1),
    label_of_drained=len(dk & key) / max(len(dk), 1),
    base_drained=len(dk) / len(allk),
)
rep["states"] = pos.lab.value_counts().to_dict()
rep["checks"] = {f"{q[0]}|{q[1]}": dict(fired=q[2], p_label=q[3], p_fired=q[4], jaccard=q[5]) for q in o}
rep["labelled"] = len(L)
json.dump(rep, open(f"results/nagios_{mth}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in rep.items() if k != "checks"}, indent=0))
for nm, K in (("shared", sh), ("isolated", iso)):
    q = a[[k in K for k in a.k]]
    print(
        nm, (q.groupby("description").size() / max(len(K), 1)).sort_values(ascending=False).head(8).round(3).to_dict()
    )
