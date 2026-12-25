import pyarrow.parquet as pq, glob, pandas as pd, numpy as np, json

q = pd.read_parquet("work/quality.parquet")
q["m"] = ((q.week * 7 - 3) * 86400).values.astype("datetime64[s]").astype("datetime64[M]")
Q = q[q.n > 500].groupby("m").hi.mean()
L = []
for f in sorted(glob.glob("work/raw/*/plugin=job_table/**/*.parquet", recursive=True)):
    d = pq.read_table(
        f,
        columns=["job_id", "start_time", "end_time", "submit_time"]
        if "submit_time" in pq.ParquetFile(f).schema_arrow.names
        else ["job_id", "start_time", "end_time"],
    ).to_pandas()
    d = d[d.start_time.notna()].drop_duplicates("job_id")
    d["f"] = f.split("year_month=")[1][:5]
    d["id"] = pd.to_numeric(d.job_id, errors="coerce")
    L.append(d[["id", "start_time", "end_time", "f"]])
D = pd.concat(L).dropna(subset=["id"]).drop_duplicates("id")
D["d"] = pd.to_datetime(D.start_time, utc=True).dt.tz_localize(None).dt.floor("D")
D = D.sort_values("id")
# robust id range per month: 1st to 99th percentile of ids of jobs started in the month
D["m"] = D.d.values.astype("datetime64[M]")
o = []
for m, g in D.groupby("m"):
    if len(g) < 500:
        continue
    a, b = g.id.quantile([0.02, 0.98])
    n = ((D.id >= a) & (D.id <= b)).sum()
    o.append(
        (
            m,
            len(g),
            n / (b - a + 1),
            (pd.to_datetime(g.end_time, utc=True) - pd.to_datetime(g.start_time, utc=True)).dt.total_seconds().sum()
            / 3600
            / 1e3,
        )
    )
O = pd.DataFrame(o, columns=["m", "jobs", "id_present", "khours"]).set_index("m")
O["hi_power_jobless"] = Q
print(O.round(3).to_string())
z = O.dropna()
print("spearman", z[["id_present", "hi_power_jobless"]].corr("spearman").iloc[0, 1], len(z))
O.reset_index().astype({"m": str}).to_json("work/jobids.json")
