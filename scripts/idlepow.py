import pyarrow.parquet as pq, glob, pandas as pd, numpy as np

for f in sorted(glob.glob("work/raw/*/plugin=job_table/**/*.parquet", recursive=True))[::4]:
    d = pq.read_table(f, columns=["job_id", "start_time", "end_time", "nodes", "job_state"]).to_pandas()
    s = d.start_time.notna()
    n = d.nodes.isna() | (d.nodes.astype(str).isin(["", "None", "null", "[]"]))
    print(
        f.split("year_month=")[1][:5],
        len(d),
        "dup ids",
        round(d.job_id.duplicated().mean(), 3),
        "started",
        round(s.mean(), 3),
        "started no end",
        round((s & d.end_time.isna()).mean(), 4),
        "started no nodes",
        round((s & n).mean(), 4),
    )
T = 0
import json

J = json.load(open("work/occ.json"))
t0, T = J["t0"], J["T"]
O = np.load("work/occ.npy", mmap_mode="r")
gap = np.load("work/gap0.npy")
L = []
for p in sorted(glob.glob("work/red/rack_*.parquet"))[::6]:
    d = pd.read_parquet(p, columns=["node", "ts", "lab", "pw"], filters=[("lab", "==", 0)])
    d = d[np.isfinite(d.pw) & (d.node != "388")]
    for n, g in d.groupby("node"):
        k = g.ts.values // 900 - t0
        q = (k >= 0) & (k < T)
        k = k[q]
        b = np.unpackbits(np.asarray(O[int(n)]))[:T].astype(bool)[k]
        m = ~gap[k]
        x = pd.DataFrame(
            dict(pw=g.pw.values[q][m], b=b[m], m=g.ts.values[q][m].astype("datetime64[s]").astype("datetime64[M]"))
        )
        L.append(x.groupby(["m", "b"]).pw.quantile([0.05, 0.25, 0.5, 0.75]).unstack().reset_index().assign(n=n))
D = pd.concat(L)
print(D.groupby(["m", "b"])[[0.05, 0.25, 0.5, 0.75]].median().unstack("b").round(0).to_string())
