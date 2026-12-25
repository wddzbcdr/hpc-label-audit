# job stream vs job table: duplicate keys, two-way match, and a count-aware match
import pyarrow.parquet as pq, glob, pandas as pd, numpy as np, json

K = ["timestamp", "partition", "user_id", "job_state", "value"]
A = []
ns = set()
for f in sorted(glob.glob("work/raw/*/plugin=slurm_pub/metric=num_nodes/a_0.parquet")):
    m = f.split("year_month=")[1][:5]
    ns.add(m)
    N = pq.read_table(f).to_pandas()
    A.append(
        pd.DataFrame(
            dict(
                timestamp=N.timestamp.dt.tz_convert("UTC").dt.floor("s"),
                partition=N.partition.astype(str),
                user_id=pd.to_numeric(N.user_id).astype("i8"),
                job_state=N.job_state.astype(str),
                value=N.value.astype("i8"),
            )
        )
    )
N = pd.concat(A)
L = []
for g in glob.glob("work/raw/*/plugin=job_table/*/a_0.parquet"):
    J = pq.read_table(g, columns=["job_id", "end_time", "num_nodes", "partition", "job_state", "user_id"]).to_pandas()
    L.append(
        pd.DataFrame(
            dict(
                id=J.job_id.astype(str),
                timestamp=pd.to_datetime(J.end_time, utc=True).dt.floor("s"),
                partition=J.partition.astype(str),
                user_id=pd.to_numeric(J.user_id),
                job_state=J.job_state.astype(str),
                value=pd.to_numeric(J.num_nodes),
            )
        )
        .dropna()
        .astype({"user_id": "i8", "value": "i8"})
    )
J = pd.concat(L).drop_duplicates()
J = J[J.timestamp.dt.strftime("%y-%m").isin(ns)]
a = N.groupby(K).size().rename("s")
b = J.groupby(K).size().rename("t")
x = pd.concat([a, b], axis=1).fillna(0)
o = dict(
    months=len(ns),
    stream_rows=len(N),
    stream_keys=len(a),
    stream_dup=float(1 - len(a) / len(N)),
    table_rows=len(J),
    table_keys=len(b),
    table_dup=float(1 - len(b) / len(J)),
    stream_not_table_keys=float(((x.s > 0) & (x.t == 0)).sum() / len(a)),
    stream_not_table_count=float((x.s - x.t).clip(lower=0).sum() / len(N)),
    table_not_stream_keys=float(((x.t > 0) & (x.s == 0)).sum() / len(b)),
    table_not_stream_count=float((x.t - x.s).clip(lower=0).sum() / len(J)),
)
json.dump(o, open("results/match2.json", "w"), indent=1)
print(o)
