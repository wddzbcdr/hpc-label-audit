import pandas as pd, numpy as np, glob

D = pd.concat([pd.read_parquet(p) for p in glob.glob("work/red/rack_*.parquet")], ignore_index=True)
D = D[(D.ts >= 1601000000) & (D.ts < 1636000000)].copy()
D["t"] = pd.to_datetime(D.ts, unit="s", utc=True).dt.tz_convert("Europe/Rome")
D["bad"] = D.lab > 0
D["nolab"] = D.lab.isna()
for d in [
    "2020-09-29",
    "2020-10-13",
    "2021-06-28",
    "2021-06-29",
    "2021-06-30",
    "2021-08-23",
    "2021-08-24",
    "2021-08-25",
    "2021-09-28",
    "2021-10-26",
]:
    a = pd.Timestamp(d, tz="Europe/Rome").timestamp()
    x = D[(D.ts >= a) & (D.ts < a + 86400)]
    h = x.groupby(x.t.dt.hour).agg(
        bad=("bad", "mean"), nolab=("nolab", "mean"), miss=("miss", "mean"), pw=("pw", "median")
    )
    print(d)
    print(h.loc[6:20].round(2).T.to_string())
g = pd.read_parquet("work/fleet_frac.parquet")
s = g[g["mean"] >= 0.1]
s.index = pd.to_datetime(s.index, unit="s", utc=True).tz_convert("Europe/Rome")
e = s.groupby((s.index.to_series().diff() > pd.Timedelta("12h")).cumsum().values).apply(
    lambda a: pd.Series(
        dict(start=a.index[0].strftime("%a %Y-%m-%d %H:%M"), hours=len(a) / 4, maxfrac=a["mean"].max().round(2))
    )
)
print(e.to_string())
