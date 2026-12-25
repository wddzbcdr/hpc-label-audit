# what the data show on each candidate maintenance day Jan-Aug 2021
import pandas as pd, numpy as np, glob

a, b = [int(pd.Timestamp(x, tz="Europe/Rome").timestamp()) for x in ("2021-01-01", "2021-09-01")]
g = 0
for p in glob.glob("work/red/rack_*.parquet"):
    x = pd.read_parquet(p, columns=["ts", "lab", "node", "pw"])
    x = x[x.node.astype(str) != "388"]
    fl = x.groupby("node", observed=True).pw.transform(lambda v: v.quantile(0.05))
    x["f"] = fl
    x = x[(x.ts >= a) & (x.ts < b)]
    y = (
        pd.DataFrame(
            {"ts": x.ts, "rows": 1, "ni": x.pw.notna(), "n": x.lab.notna(), "nb": x.lab > 0, "i": x.pw < x.f * 1.15}
        )
        .groupby("ts")
        .sum()
        .astype(float)
    )
    g = y if isinstance(g, int) else g.add(y, fill_value=0)
g = g.reindex(np.arange(a, b, 900)).fillna(0)
g["h"] = pd.to_datetime(g.index, unit="s", utc=True).tz_convert("Europe/Rome")
g["idle"] = g.i / g.ni.where(g.ni > 0)
g["bad"] = g.nb / g.n.where(g.n > 0)
g["off"] = 1 - g.ni / 855
g["w"] = (g.idle >= 0.8) | (g.off >= 0.8)
for d in (
    "2021-01-26",
    "2021-02-23",
    "2021-03-23",
    "2021-03-24",
    "2021-04-27",
    "2021-05-25",
    "2021-06-29",
    "2021-08-24",
):
    q = g[g.h.dt.strftime("%Y-%m-%d") == d]
    w = q[q.w]
    print(
        d,
        "hours idle>=80%%: %.2f" % ((q.idle >= 0.8).sum() / 4),
        "no-power>=80%%: %.2f" % ((q.off >= 0.8).sum() / 4),
        "flagged>=50%%: %.2f" % ((q.bad >= 0.5).sum() / 4),
        "peak flagged %.2f" % q.bad.max(),
        "unlabelled>=80%%: %.2f" % ((q.n < 171).sum() / 4),
        "window",
        w.h.min(),
        w.h.max(),
    )
m = g[g.off >= 0.5]
print("telemetry gaps by day", m.groupby(m.h.dt.strftime("%m-%d")).size().div(4).to_dict())
g[(g.idle >= 0.8)].groupby(g.h.dt.strftime("%m-%d")).size().div(4).pipe(
    lambda s: print("idle hours by day", s.to_dict())
)
