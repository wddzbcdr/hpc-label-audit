# control for nag2: other checks firing in the 24 h before isolated onsets vs nodes that stay normal at the same time
import pandas as pd, numpy as np, glob, sys, pyarrow.parquet as pq, pyarrow.compute as pc

mth = sys.argv[1]
R = pd.read_csv(f"results/onsets_{mth}.csv", dtype={"node": str})
R = R[~R.shared]
t = pq.read_table(
    glob.glob(f"work/raw/year_month={mth}/plugin=nagios_pub/metric=state/*.parquet")[0],
    columns=["timestamp", "value", "description", "node", "host_group"],
    filters=[("value", ">", 0)],
).to_pandas()
t = t[t.host_group.str.contains("compute")]
t["ts"] = t.timestamp.astype("int64") // 1000 // 900 * 900
t["node"] = t.node.astype(str)
lab = t[t.description == "batchs::client::state"]
o = t[t.description != "batchs::client::state"]
nodes = np.array(sorted(set(t.node)))
N = 934


def pre(ts, win, ds=None):
    q = o[(o.ts >= ts - win) & (o.ts < ts)]
    return q


rows = []
for ts, g in R.groupby("ts"):
    bad = set(lab[(lab.ts >= ts - 6 * 3600) & (lab.ts <= ts + 6 * 3600)].node)
    for w in (3600, 86400):
        q = pre(ts, w)
        cs = q.groupby("description").node.agg(set)
        for d in list(cs.index) + ["ANY", "ANY_not_rvitals"]:
            s = (
                set(q.node)
                if d == "ANY"
                else set(q[q.description != "sys::rvitals"].node)
                if d == "ANY_not_rvitals"
                else cs[d]
            )
            rows.append((w // 3600, d, len(g), sum(n in s for n in g.node), N - len(bad), len(s - bad)))
r = pd.DataFrame(rows, columns=["h", "check", "n", "hit", "nc", "hc"]).groupby(["h", "check"]).sum()
tot = {w: len(R) for w in (1, 24)}
ctl = R.groupby("ts").size().size
r["onset_rate"] = r.hit / len(R)
r["n_times"] = ctl
r["control_rate"] = r.hc / (934 * ctl)
print(
    len(R),
    "onsets at",
    ctl,
    "distinct times; onsets per time",
    R.groupby("ts").size().sort_values(ascending=False).head(6).to_dict(),
)
print(r[r.hit > 5][["hit", "onset_rate", "control_rate"]].round(3).to_string())
print(pd.to_datetime(R.ts, unit="s").dt.strftime("%m-%d").value_counts().head(8).to_dict())
