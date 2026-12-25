# do job times and telemetry times share a clock? correlate job starts with load rises at 5 min steps
import pandas as pd, numpy as np, glob

J = pd.concat([pd.read_parquet(f) for f in glob.glob("work/lisa/s/slurm_table_cleaned.parquet/part-*")])
J = J[J.end_date > "2022-07-01"]
P = pd.concat([pd.read_parquet(f) for f in glob.glob("work/lisa/p/*.parquet")])
P["t"] = P.b.astype("datetime64[s]").astype("int64") // 300
t0 = P.t.min()
T = P.t.max() - t0 + 1
c = {k: [] for k in range(-36, 37)}
for n, g in P.groupby("node"):
    l = np.zeros(T)
    l[g.t - t0] = g.p / g.n
    j = J[J.node == n]
    if len(j) < 200:
        continue
    b = np.zeros(T + 1)
    f = lambda s: (pd.to_datetime(s).astype("datetime64[s]").astype("int64") // 300 - t0).clip(0, T).values
    np.add.at(b, f(j.start_date), 1)
    np.add.at(b, f(j.end_date), -1)
    b = (np.cumsum(b)[:T] > 0) * 1.0
    for k in c:
        c[k].append(np.corrcoef(np.roll(b, k)[50:-50], l[50:-50])[0, 1])
m = {k * 5: round(float(np.nanmean(v)), 3) for k, v in c.items()}
print(len(c[0]), {k: m[k] for k in sorted(m, key=m.get)[-6:]}, {k: m[k] for k in (-120, -60, 0, 60, 120)})
