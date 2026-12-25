# power-free completeness of the job table, by week: completions in the Slurm stream without a matching table row
import pyarrow.parquet as pq, glob, pandas as pd, numpy as np, json

K = ["timestamp", "partition", "user_id", "job_state", "value"]
M = []
TOT = []
for f in sorted(glob.glob("work/raw/*/plugin=slurm_pub/metric=num_nodes/a_0.parquet")):
    N = pq.read_table(f).to_pandas()
    N = pd.DataFrame(
        dict(
            timestamp=N.timestamp.dt.tz_convert("UTC").dt.floor("s"),
            partition=N.partition.astype(str),
            user_id=pd.to_numeric(N.user_id).astype("i8"),
            job_state=N.job_state.astype(str),
            value=N.value.astype("i8"),
        )
    )
    N["m"] = f.split("year_month=")[1][:5]
    TOT.append(N.drop_duplicates(K))
N = pd.concat(TOT).drop_duplicates(K)
L = []
for g in glob.glob("work/raw/*/plugin=job_table/*/a_0.parquet"):
    J = pq.read_table(g, columns=["end_time", "num_nodes", "partition", "job_state", "user_id"]).to_pandas()
    L.append(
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
    )
J = pd.concat(L).drop_duplicates()
x = N.merge(J, on=K, how="left", indicator=True)
x["miss"] = x._merge == "left_only"
x["week"] = (x.timestamp.values.astype("datetime64[s]").astype("i8") // 86400 + 3) // 7
x["mn"] = x.miss * x.value
g = x.groupby("m").agg(ev=("miss", "size"), miss=("miss", "mean"), nodes=("value", "sum"), mn=("mn", "sum"))
g["node_share"] = g.mn / g.nodes
q = pd.read_parquet("work/quality.parquet").set_index("week")
w = x.groupby("week").agg(ev=("miss", "size"), miss=("miss", "mean"), nodes=("value", "sum"), mn=("mn", "sum"))
w["share"] = w.mn / w.nodes
w = w.join(q, how="outer")
w.reset_index().to_parquet("work/quality2.parquet")
print(g.round(3).to_string())
y = w[(w.n >= 500) & (w.ev >= 100)]
print("weeks", len(y), "spearman share vs high power", round(y[["share", "hi"]].corr("spearman").iloc[0, 1], 2))
print(pd.crosstab(y.share > 0.05, y.hi > 0.05))
J0 = json.load(open("work/occ.json"))
t0, T = J0["t0"], J0["T"]
W = ((np.arange(T) + t0) * 900 // 86400 + 3) // 7
gap = np.load("work/gap0.npy")
for th in (0.02, 0.05, 0.1):
    ok = w.index[(w.share <= th) & (w.ev >= 100) & (w.n >= 500)]
    np.save(f"work/gapr{int(th * 100)}.npy", gap | ~np.isin(W, ok))
    print(th, "weeks", len(ok))
both = w.index[(w.share <= 0.05) & (w.ev >= 100) & (w.n >= 500) & (w.hi <= 0.05)]
print("pass both", len(both))
print(
    "pass stream, fail power:",
    [
        (str(pd.Timestamp((k * 7 - 3) * 86400, unit="s"))[:10], round(h, 2))
        for k, h in w.loc[(w.share <= 0.05) & (w.ev >= 100) & (w.n >= 500) & (w.hi > 0.05), "hi"].items()
    ],
)
json.dump(
    dict(
        month=g.reset_index().to_dict("records"),
        weeks=len(y),
        rho=float(y[["share", "hi"]].corr("spearman").iloc[0, 1]),
        both=len(both),
    ),
    open("work/quality2.json", "w"),
)
