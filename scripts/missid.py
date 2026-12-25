import pyarrow.parquet as pq, glob, pandas as pd, numpy as np

L = [
    pq.read_table(f, columns=["job_id", "array_job_id", "start_time", "submit_time", "partition", "qos"])
    .to_pandas()
    .drop_duplicates("job_id")
    for f in sorted(glob.glob("work/raw/*/plugin=job_table/*/a_0.parquet"))
]
D = pd.concat(L)
D["id"] = pd.to_numeric(D.job_id, errors="coerce")
print("rows", len(D), "numeric id", D.id.notna().mean(), "range", D.id.min(), D.id.max(), D.id.head(3).tolist())
D = D.sort_values("id")
ids = D.id.dropna().astype("i8").drop_duplicates().values
g = np.diff(ids)
print("gap sizes", pd.Series(g).value_counts().head(5).to_dict(), "big", np.sort(g)[-8:])
t = pd.to_datetime(D.submit_time, utc=True).dt.tz_localize(None)
print("submit order follows id: spearman", round(D.id.corr(t.astype("int64"), method="spearman"), 4))
print(D.groupby(t.dt.strftime("%y-%m")).id.agg(["min", "max", "count"]).iloc[::3].to_string())
print(D.partition.value_counts().head(6).to_dict(), D.qos.nunique())
