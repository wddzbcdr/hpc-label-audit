import pyarrow.parquet as pq, glob, pandas as pd, numpy as np, sys

K = ["timestamp", "partition", "user_id", "job_state", "value"]
R = []
for f in sorted(glob.glob("work/raw/*/plugin=slurm_pub/metric=num_nodes/a_0.parquet")):
    m = f.split("year_month=")[1][:5]
    N = pq.read_table(f).to_pandas()
    N["partition"] = N.partition.astype(str)
    N["user_id"] = pd.to_numeric(N.user_id).astype("i8")
    N["value"] = N.value.astype("i8")
    N["job_state"] = N.job_state.astype(str)
    J = pd.concat(
        [
            pq.read_table(g, columns=["end_time", "num_nodes", "partition", "job_state", "user_id"]).to_pandas()
            for g in glob.glob("work/raw/*/plugin=job_table/*/a_0.parquet")
            if g.split("year_month=")[1][:5] == m
        ]
    )
    J = (
        pd.DataFrame(
            dict(
                timestamp=pd.to_datetime(J.end_time, utc=True).dt.floor("s"),
                partition=J.partition.astype(str),
                user_id=pd.to_numeric(J.user_id),
                job_state=J.job_state.astype(str),
                value=pd.to_numeric(J.num_nodes),
            )
        )
        .dropna()
        .astype({"user_id": "i8", "value": "i8"})
        .drop_duplicates()
    )
    N["timestamp"] = N.timestamp.dt.floor("s")
    N = N.drop_duplicates()
    out = []
    for kk in (K, K[:1] + K[3:], ["timestamp", "value"]):
        x = N[kk].drop_duplicates().merge(J[kk].drop_duplicates(), how="outer", indicator=True)
        v = x._merge.value_counts()
        out.append(
            (
                round(v["left_only"] / (v["left_only"] + v["both"]), 3),
                round(v["right_only"] / (v["right_only"] + v["both"]), 3),
            )
        )
    x = N.merge(J, on=K, how="left", indicator=True)
    x = x[x._merge == "left_only"]
    x.to_parquet(f"work/missjobs_{m}.parquet")
    d = N.groupby("partition").value.sum()
    q = x.groupby("partition").value.sum()
    print(
        m,
        "events",
        len(N),
        "table",
        len(J),
        "(missing from table, missing from stream) by key:",
        out,
        "nodes in missing",
        int(x.value.sum()),
        "of",
        int(N.value.sum()),
        "by partition",
        (q / d).round(2).to_dict(),
        "missing size>=8",
        (x.value >= 8).mean().round(3),
        "days",
        x.groupby(x.timestamp.dt.day).value.sum().to_dict(),
        flush=True,
    )
