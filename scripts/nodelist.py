import pyarrow.parquet as pq, glob, pandas as pd, numpy as np

R = []
q = pd.read_parquet("work/quality2.parquet").set_index("week")
for f in sorted(glob.glob("work/raw/*/plugin=job_table/*/a_0.parquet")):
    d = pq.read_table(
        f, columns=["start_time", "end_time", "nodes", "num_nodes", "run_time", "partition", "req_nodes", "shared"]
    ).to_pandas()
    d = d[d.start_time.notna() & d.end_time.notna() & d.nodes.notna()]
    c = d.nodes.astype(str).str.count(r"\d+")
    n = pd.to_numeric(d.num_nodes)
    s = pd.to_datetime(d.start_time, utc=True).astype("datetime64[s, UTC]").astype("i8")
    e = pd.to_datetime(d.end_time, utc=True).astype("datetime64[s, UTC]").astype("i8")
    h = (e - s) / 3600
    rt = pd.to_numeric(d.run_time, errors="coerce") / 3600
    R.append(
        pd.DataFrame(
            dict(
                m=f.split("year_month=")[1][:5],
                week=(e // 86400 + 3) // 7,
                short=(c < n),
                nh=n * h,
                lost=(n - c).clip(lower=0) * h,
                rtgap=(rt - h).clip(lower=0) * n,
            )
        )
    )
D = pd.concat(R)
g = D.groupby("m").agg(
    jobs=("nh", "size"), short=("short", "mean"), nh=("nh", "sum"), lost=("lost", "sum"), rtgap=("rtgap", "sum")
)
g["lost_sh"] = g.lost / g.nh
g["rt_sh"] = g.rtgap / g.nh
print(g.round(4).to_string())
w = D.groupby("week")[["nh", "lost"]].sum()
q = q.join(w.lost / w.nh.rename("x") if False else (w.lost / w.nh).rename("lostsh"))
q = q[(q.n >= 500) & (q.ev >= 100) & (q.share <= 0.05)]
print(
    "stream-pass weeks: spearman lost vs high power",
    q[["lostsh", "hi"]].corr("spearman").iloc[0, 1],
    q.groupby(q.hi > 0.05).lostsh.median(),
)
