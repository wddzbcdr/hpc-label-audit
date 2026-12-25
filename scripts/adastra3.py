import pandas as pd, numpy as np, pyarrow.parquet as pq, pyarrow.compute as pc

d = pd.read_parquet("work/dl/adastra/meta.parquet")
E = pd.read_parquet("work/ad/ev.parquet")
big = d[(d.job_state == "NODE_FAIL") & (d.end_time.dt.date == pd.Timestamp("2026-02-23").date())]
print(
    "users in big event",
    big.user_id.value_counts().head(5).to_dict(),
    "jobs",
    len(big),
    "nn",
    big.nn.sum() if "nn" in big else big.nodes.map(len).sum(),
)
print("start times", big.start_time.dt.floor("10min").value_counts().head(4).to_dict())
al = d[(d.partition == "mi250") & (d.start_time < "2026-02-23 15:15:50") & (d.end_time >= "2026-02-23 15:15:50")]
print(
    "running mi250 at event",
    len(al),
    al.job_state.value_counts().to_dict(),
    "ends",
    al.end_time.dt.floor("5min").value_counts().head(3).to_dict(),
)
f = pq.ParquetFile("work/dl/adastra/a.parquet")
print(f.metadata.num_row_groups, f.metadata.num_rows)
iso = set(E.job[E.others15 < 3])
bigs = set(E.job[E.others15 >= 3])
rng = np.random.default_rng(0)
i = d[d.job_id.isin(iso | bigs)]
ctl = d[(d.job_state != "NODE_FAIL") & (d.num_nodes_alloc == 1) & (d.run_time >= 1300) & (d.run_time <= 53000)]
ctl = ctl.groupby("partition").sample(3000, random_state=0)
want = np.concatenate([i.index.values, ctl.index.values])
want.sort()
out = []
off = 0
for g in range(f.metadata.num_row_groups):
    n = f.metadata.row_group(g).num_rows
    w = want[(want >= off) & (want < off + n)] - off
    if len(w):
        t = f.read_row_group(
            g, columns=["job_id", "node_power_consumption", "cpu_power_consumption", "mem_power_consumption"]
        ).take(w)
        out.append(t.to_pandas())
    off += n
P = pd.concat(out).merge(
    d[["job_id", "job_state", "partition", "run_time", "start_time", "end_time", "num_nodes_alloc", "user_id"]],
    on="job_id",
)
P["iso"] = P.job_id.isin(iso)
P["big"] = P.job_id.isin(bigs)
P.to_pickle("work/ad/p.pkl")
P["n"] = P.node_power_consumption.map(len)
print((P.run_time / P.n).describe())
q = P[P.iso].iloc[0]
print(q.node_power_consumption[:5], q.node_power_consumption[-8:])
print("nan share", np.mean([np.isnan(np.asarray(v, float)).mean() for v in P.node_power_consumption]))
