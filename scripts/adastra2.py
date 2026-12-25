import pandas as pd, numpy as np

d = pd.read_parquet("work/dl/adastra/meta.parquet")
E = pd.read_parquet("work/ad/ev.parquet")
e = E[E.t.dt.date == pd.Timestamp("2026-02-23").date()]
print(e.t.describe(), e.t.dt.floor("5min").value_counts().head(6))
a, b = pd.Timestamp("2026-02-18"), pd.Timestamp("2026-03-02")
x = d[(d.end_time > a) & (d.start_time < b)][["nodes", "start_time", "end_time", "partition"]].explode("nodes")
for p in ("mi250", "genoa"):
    y = x[x.partition == p]
    print(p, "nodes", y.nodes.nunique())
    for t in pd.date_range("2026-02-22 00:00", "2026-02-28", freq="6h"):
        print(t, y.nodes[(y.start_time <= t) & (y.end_time > t)].nunique(), end=" | ")
    print()
# all days: busy mi250 nodes at noon, look for other emptied windows
y = d[["nodes", "start_time", "end_time", "partition"]].explode("nodes")
for p in ("mi250", "genoa"):
    z = y[y.partition == p]
    T = pd.date_range("2026-02-03", "2026-05-26", freq="1h")
    s = z.start_time.values
    en = z.end_time.values
    c = np.array([((s <= t) & (en > t)).sum() for t in T.values])
    m = np.median(c)
    lo = c < 0.1 * m
    k = np.flatnonzero(np.diff(np.r_[0, lo.astype(int), 0]))
    print(p, "median busy", m)
    print([(str(T[i]), int(j - i)) for i, j in zip(k[::2], k[1::2])])
jm = d[(d.state_reason.isin(["ReqNodeNotAvail", "JobHeldAdmin"]))]
print(jm.start_time.dt.date.value_counts().head(6))
iso = E[E.others15 < 3]
print(len(iso), iso[["t", "node", "part", "run", "gap"]].to_string())
