# C1, C2: NODE_FAIL jobs on Adastra. Input: metadata columns of the public parquet.
import pandas as pd, numpy as np, json

d = pd.read_parquet("work/dl/adastra/meta.parquet")
d["nn"] = d.nodes.map(len)
R = {}
print(
    d.start_time.min(),
    d.end_time.max(),
    "dup jobs",
    d.job_id.duplicated().sum(),
    "nodes",
    len(set(np.concatenate(d.nodes.values))),
)
print("nn vs num_nodes_alloc agree", (d.nn == d.num_nodes_alloc).mean())
f = d[d.job_state == "NODE_FAIL"]
print(f.partition.value_counts().to_dict(), "nn", f.nn.value_counts().head(8).to_dict())
print(f.run_time.describe(), f.shared.value_counts().to_dict())
one = f[f.nn == 1].copy()
one["node"] = one.nodes.map(lambda x: x[0])
one = one.sort_values("end_time")
ev = []
last = {}
for r in one.itertuples():
    if r.node in last and (r.end_time - last[r.node]).total_seconds() < 3600:
        last[r.node] = r.end_time
        continue
    last[r.node] = r.end_time
    ev.append((r.node, r.end_time, r.partition, r.run_time, r.job_id))
E = pd.DataFrame(ev, columns=["node", "t", "part", "run", "job"])
t = E.t.values.astype("datetime64[s]").astype(int)
E["others15"] = [len(set(E.node[(abs(t - x) <= 900)]) - {n}) for x, n in zip(t, E.node)]
day = E.t.dt.date.value_counts()
print("events", len(E), "nodes", E.node.nunique(), "days", len(day))
print(day.head(10))
for k in (1, 3, 10, 20):
    print(">=%d other nodes in 15min" % k, round((E.others15 >= k).mean(), 3))
print("top3 days share", day.head(3).sum() / len(E))
x = d[["nodes", "start_time", "job_state", "end_time"]].explode("nodes")
x = x.sort_values("start_time")
G = {k: (g.start_time.values, g.job_state.values, g.end_time.values) for k, g in x.groupby("nodes")}
mx = d.end_time.max()
gap = []
for r in E.itertuples():
    s, j, e = G[r.node]
    ok = np.where(s > np.datetime64(r.t))[0]
    good = [i for i in ok if j[i] != "NODE_FAIL"]
    gap.append((s[good[0]] - np.datetime64(r.t)) / np.timedelta64(1, "h") if good else np.inf)
E["gap"] = gap
obs = (mx - E.t).dt.total_seconds() / 3600
for h in (1, 6, 24, 72):
    q = obs >= h
    print("next non-failing job within", h, "h", round((E.gap[q] <= h).mean(), 3), "n", int(q.sum()))
print("never", np.isinf(E.gap).sum())
# control: gap after normal end on the same nodes
rng = np.random.default_rng(0)
c = []
n1 = d[(d.nn == 1) & (d.job_state == "COMPLETED") & d.partition.isin(E.part.unique())]
n1 = n1[n1.nodes.map(lambda x: x[0] in set(E.node))].sample(min(2000, len(n1)), random_state=0)
for r in n1.itertuples():
    s, j, e = G[r.nodes[0]]
    i = np.searchsorted(s, np.datetime64(r.end_time))
    c.append((s[i] - np.datetime64(r.end_time)) / np.timedelta64(1, "h") if i < len(s) else np.inf)
print("control within 1h,24h", np.mean(np.array(c) <= 1), np.mean(np.array(c) <= 24))
E.to_parquet("work/ad/ev.parquet")
