# Marconi100: per node and 15-min slot, is a job assigned? 1 = job, 2 = job that ended in NODE_FAIL
import pyarrow.parquet as pq, pandas as pd, numpy as np, glob, re, json, sys

t0 = int(pd.Timestamp("2020-04-01", tz="UTC").timestamp()) // 900
T = int(pd.Timestamp("2022-11-01", tz="UTC").timestamp()) // 900 - t0
D = np.zeros((1000, T + 1), "i4")
NF = []
st = {}
cov = {}
for f in sorted(glob.glob("work/raw/*/plugin=job_table/*/a_0.parquet")):
    d = pq.read_table(f, columns=["job_id", "start_time", "end_time", "nodes", "job_state"]).to_pandas()
    d = d[d.start_time.notna() & d.end_time.notna() & d.nodes.notna()].drop_duplicates(["job_id", "start_time"])
    a = d.start_time.astype("datetime64[s, UTC]").astype("int64").values
    e = d.end_time.astype("datetime64[s, UTC]").astype("int64").values
    m = e > a
    L = [np.array(re.findall(r"\d+", x), int) for x in d.nodes.values]
    n = np.array([len(x) for x in L])
    N = np.concatenate(L)
    r = np.repeat(np.arange(len(d)), n)
    ok = m[r] & (N < 1000)
    N, r = N[ok], r[ok]
    p = (a[r] // 900 - t0).clip(0, T)
    q = ((e[r] - 1) // 900 + 1 - t0).clip(0, T)
    np.add.at(D, (N, p), 1)
    np.add.at(D, (N, q), -1)
    y = (d.job_state.values == "NODE_FAIL")[r]
    NF.append(np.c_[N[y], a[r][y], e[r][y], d.job_id.values.astype("i8")[r][y]])
    cov[re.search(r"month=([\d-]+)", f)[1]] = [
        len(d),
        int(y.sum()),
        str(d.start_time.min())[:10],
        str(d.start_time.max())[:10],
    ]
occ = np.cumsum(D, 1)[:, :T] > 0
np.save("work/occ.npy", np.packbits(occ, axis=1))
np.save("work/nodefail.npy", np.concatenate(NF))
json.dump(dict(t0=t0, T=T), open("work/occ.json", "w"))
for k, v in cov.items():
    print(k, *v)
print(
    "nodes with jobs",
    (occ.sum(1) > 0).sum(),
    "max id",
    np.nonzero(occ.sum(1))[0].max(),
    "occupancy",
    occ[occ.sum(1) > 0].mean(),
)
print("NODE_FAIL node-jobs", sum(len(x) for x in NF))
