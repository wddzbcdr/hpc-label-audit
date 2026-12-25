import pandas as pd, numpy as np, glob, json

D = pd.concat(
    [pd.read_parquet(p, columns=["ts", "lab", "node", "pw", "miss"]) for p in glob.glob("work/red/rack_*.parquet")],
    ignore_index=True,
)
fl = D.groupby("node").pw.transform(lambda s: s.quantile(0.05))
D["idle"] = np.where(D.pw.isna(), np.nan, D.pw < fl * 1.15)
D["bad"] = np.where(D.lab.isna(), np.nan, D.lab > 0)
g = D.groupby("ts").agg(idle=("idle", "mean"), bad=("bad", "mean"), n=("lab", "count"))
g = g.reindex(np.arange(g.index.min(), g.index.max() + 1, 900))
g.to_parquet("work/fleet_ts.parquet")
ok = g.n >= 0.5 * g.n.max()
print(
    "nodes",
    D.node.nunique(),
    "baseline fleet idle share: median %.2f, 90%% %.2f, 95%% %.2f" % tuple(g.idle[ok].quantile([0.5, 0.9, 0.95])),
)
hi = g.index[ok & (g.bad >= 0.5)]
st = [t for i, t in enumerate(hi) if i == 0 or t - hi[i - 1] > 12 * 3600]
r = []
for t in st:
    p = g.idle.loc[t - 3600 : t - 900]
    w = pd.Timestamp(t, unit="s", tz="UTC").tz_convert("Europe/Rome")
    r.append(
        dict(
            start=w.strftime("%a %Y-%m-%d %H:%M"),
            hours=int((g.bad.loc[t : t + 72 * 3600] >= 0.5).sum()) / 4,
            idle_1h_before=round(p.mean(), 2),
            idle_12h_before=round(g.idle.loc[t - 13 * 3600 : t - 11 * 3600].mean(), 2),
            pct=round((g.idle[ok] < p.mean()).mean(), 3),
        )
    )
r = pd.DataFrame(r)
print(r.to_string())
print(
    "events",
    len(r),
    "already drained (idle share >=0.5) before onset:",
    (r.idle_1h_before >= 0.5).sum(),
    "of",
    r.idle_1h_before.notna().sum(),
)
# all fleet-idle plateaus vs labels
P = g.index[ok & (g.idle >= 0.8)]
s2 = [t for i, t in enumerate(P) if i == 0 or t - P[i - 1] > 12 * 3600]
q = []
for t in s2:
    w = pd.Timestamp(t, unit="s", tz="UTC").tz_convert("Europe/Rome")
    q.append(
        (
            w.strftime("%a %Y-%m-%d %H:%M"),
            int((g.idle.loc[t : t + 12 * 3600] >= 0.8).sum()) / 4,
            round(g.bad.loc[t : t + 12 * 3600].max(), 2),
        )
    )
q = pd.DataFrame(q, columns=["plateau", "hours", "max_bad_12h"])
print(q.to_string())
print(
    "plateaus",
    len(q),
    "with >=50% flagged within 12h:",
    (q.max_bad_12h >= 0.5).sum(),
    "weekday Tue:",
    q.plateau.str.startswith("Tue").sum(),
)
