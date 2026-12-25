import numpy as np, pandas as pd, glob, re, json, pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score as A

Z = {re.search(r"full_(\d+)", p)[1]: np.load(p) for p in glob.glob("work/red/ruad_full_*.npz")}
nodes = list(Z)
t0 = min(z["ts"].min() for z in Z.values())
P = []
for f in sorted(glob.glob("work/raw/year_month=*/plugin=nagios_pub/metric=state/a_0.parquet")):
    if re.search(r"month=([\d-]+)", f)[1] < "22-01":
        continue
    d = pq.read_table(
        f, columns=["timestamp", "description", "node", "value"], filters=[("node", "in", nodes), ("value", ">", 0)]
    ).to_pandas()
    d["ts"] = d.timestamp.astype("datetime64[s, UTC]").astype("int64") // 900 * 900
    P.append(d[["ts", "node", "description", "value"]])
d = pd.concat(P)
d["node"] = d.node.astype(str)
d["value"] = d.value.astype(float)
c = d[d.value == 2]
print(
    "share of critical records by check",
    (c.description.astype(str).value_counts(normalize=True).head(10).round(3)).to_dict(),
)


def run(nm, q):
    k = {n: set(g.ts) for n, g in q.groupby("node")}
    Y = []
    S = []
    a = []
    for n, z in Z.items():
        m = z["ts"] >= max(t0, pd.Timestamp("2022-01-01", tz="UTC").timestamp())
        y = np.isin(z["ts"][m], list(k.get(n, ())))
        s = z["s"][m]
        Y.append(y)
        S.append(s)
        if 5 <= y.sum() < len(y) - 5:
            a.append(A(y, s))
    y = np.concatenate(Y)
    r = dict(pooled=float(A(y, np.concatenate(S))), median=float(np.median(a)), nodes=len(a), pos=float(y.mean()))
    print(nm, r)
    return r


desc = c.description.astype(str)
o = dict(
    any_critical=run("any critical", c),
    any_critical_no_sched=run("any critical, without scheduler check", c[~desc.str.contains("batchs::client::state")]),
    any_nonok=run("any state above 0", d),
)
pub = np.concatenate([z["y"] > 0 for z in Z.values()])
o["public"] = dict(pooled=float(A(pub, np.concatenate([z["s"] for z in Z.values()]))))
print(o["public"])
json.dump(o, open("results/ruadlabel.json", "w"), indent=1)
