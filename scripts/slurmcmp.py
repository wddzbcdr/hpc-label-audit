import pyarrow.parquet as pq, glob, pandas as pd, numpy as np

for m in ("21-06", "21-09"):
    b = f"work/raw/year_month={m}/plugin="
    I = pq.read_table(b + "slurm_pub/metric=job_id/a_0.parquet").to_pandas()
    N = pq.read_table(b + "slurm_pub/metric=num_nodes/a_0.parquet").to_pandas()
    J = pq.read_table(
        glob.glob(b + "job_table/*/a_0.parquet")[0],
        columns=["job_id", "start_time", "end_time", "submit_time", "num_nodes", "partition", "job_state", "user_id"],
    ).to_pandas()
    J["id"] = pd.to_numeric(J.job_id)
    print(
        m,
        "pub ids",
        I.value.nunique(),
        "table",
        J.id.nunique(),
        "pub in table",
        I.value.drop_duplicates().isin(J.id).mean(),
        "num_nodes rows",
        len(N),
        "dup rows",
        N.duplicated().mean(),
    )
    print(" states pub", N.job_state.value_counts().to_dict(), "\n table", J.job_state.value_counts().to_dict())
    print(" ts range", N.timestamp.min(), N.timestamp.max(), "table end", J.end_time.min(), J.end_time.max())
    for c, n in (("timestamp", N),):
        a = N.groupby(N.timestamp.dt.tz_convert("UTC").dt.floor("D")).value.agg(["size", "sum"])
        e = pd.to_datetime(J.end_time, utc=True).dt.floor("D")
        t = J.assign(nn=pd.to_numeric(J.num_nodes)).groupby(e).nn.agg(["size", "sum"])
        print(a.join(t, rsuffix="_table", how="outer").iloc[::3].to_string())
    x = I.merge(J[["id", "end_time", "start_time", "submit_time"]], left_on="value", right_on="id")
    for c in ("end_time", "start_time", "submit_time"):
        print(
            c,
            ((x.timestamp - pd.to_datetime(x[c], utc=True)).dt.total_seconds())
            .describe()[["min", "50%", "max"]]
            .round()
            .to_dict(),
        )
