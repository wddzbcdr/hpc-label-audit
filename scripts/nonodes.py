import pyarrow.parquet as pq, glob, pandas as pd, numpy as np

q = pd.read_parquet("work/quality.parquet")
q["m"] = ((q.week * 7 - 3) * 86400).values.astype("datetime64[s]").astype("datetime64[M]").astype(str)
Q = q[q.n > 500].groupby("m").hi.mean()
R = []
for f in sorted(glob.glob("work/raw/*/plugin=job_table/*/a_0.parquet")):
    names = pq.ParquetFile(f).schema_arrow.names
    c = [x for x in ["num_nodes", "partition", "job_state"] if x in names]
    d = pq.read_table(f, columns=["start_time", "end_time", "nodes"] + c).to_pandas()
    d = d[d.start_time.notna() & d.end_time.notna()]
    n = d.nodes.isna() | d.nodes.astype(str).isin(["", "None", "null", "[]"])
    h = (pd.to_datetime(d.end_time, utc=True) - pd.to_datetime(d.start_time, utc=True)).dt.total_seconds() / 3600
    nn = pd.to_numeric(d.num_nodes, errors="coerce").fillna(1) if "num_nodes" in c else 1
    w = h * nn
    y = f.split("year_month=")[1][:5]
    m = "20" + y
    x = d[n]
    R.append(
        (
            m,
            round(n.mean(), 3),
            round(w[n].sum()),
            round(w[~n].sum()),
            round(w[n].sum() / w.sum(), 3),
            Q.get(m, np.nan),
            dict(x.job_state.astype(str).value_counts().head(3)) if "job_state" in c else "",
            dict(w[n].groupby(d.partition[n].astype(str)).sum().round().sort_values().tail(3))
            if "partition" in c
            else "",
        )
    )
D = pd.DataFrame(
    R, columns=["m", "jobs_no_nodes", "nodeh_no_nodes", "nodeh_ok", "share_nodeh", "hi_jobless", "states", "parts"]
)
pd.set_option("display.width", 250, "display.max_colwidth", 90)
print(D.to_string())
z = D.dropna(subset=["hi_jobless"])
print(
    "spearman nodeh share vs hi",
    z[["share_nodeh", "hi_jobless"]].corr("spearman").iloc[0, 1],
    "abs",
    z[["nodeh_no_nodes", "hi_jobless"]].corr("spearman").iloc[0, 1],
)
