# sensitivity of the pre-drain and idle-window counts to the idle threshold; excludes node 388
import pandas as pd, numpy as np, glob, json

MU = (1.1, 1.15, 1.25)
g = 0
for p in sorted(glob.glob("work/red/rack_*.parquet")):
    x = pd.read_parquet(p, columns=["ts", "lab", "node", "pw"])
    x = x[x.node.astype(str) != "388"]
    fl = x.groupby("node", observed=True).pw.transform(lambda v: v.quantile(0.05))
    y = (
        pd.DataFrame(
            {
                "ts": x.ts,
                "ni": x.pw.notna(),
                "n": x.lab.notna(),
                "nb": x.lab > 0,
                **{f"s{m}": x.pw < fl * m for m in MU},
            }
        )
        .groupby("ts")
        .sum()
        .astype(float)
    )
    g = y if isinstance(g, int) else g.add(y, fill_value=0)
g = g.reindex(np.arange(g.index.min(), g.index.max() + 1, 900))
ok = g.n >= 0.5 * g.n.max()
bad = g.nb / g.n


def starts(ix):
    return [t for i, t in enumerate(ix) if i == 0 or t - ix[i - 1] > 12 * 3600]


loc = lambda t: pd.Timestamp(t, unit="s", tz="UTC").tz_convert("Europe/Rome")
o = []
for th in (0.3, 0.5, 0.7):
    ev = starts(g.index[ok & (bad >= th)])
    for m in MU:
        idle = g[f"s{m}"] / g.ni
        pre = np.array([idle.loc[t - 3600 : t - 900].mean() for t in ev])
        # chance level: same clock hour and weekday, random weeks
        rng = np.random.default_rng(0)
        cand = []
        for t in ev:
            c = np.array(
                [
                    t + k * 7 * 86400
                    for k in range(-140, 141)
                    if k and g.index.min() <= t + k * 7 * 86400 <= g.index.max()
                ]
            )
            cand.append(np.array([idle.loc[u - 3600 : u - 900].mean() >= 0.5 for u in c]))
        sim = np.sum([rng.choice(c, 10000) for c in cand], 0)
        obs = int((pre >= 0.5).sum())
        pl = [t for t in starts(g.index[ok & (idle >= 0.8)]) if loc(t) >= pd.Timestamp("2020-09-25", tz="Europe/Rome")]
        f = [bad.loc[t : t + 12 * 3600].max() for t in pl]
        o.append(
            dict(
                event_share=th,
                idle_mult=m,
                events=len(ev),
                drained=obs,
                expected=round(float(sim.mean()), 1),
                p_matched=float((1 + (sim >= obs).sum()) / 10001),
                windows=len(pl),
                win_tue=sum(loc(t).weekday() == 1 for t in pl),
                win_flag50=sum(x >= 0.5 for x in f),
                win_flag10=sum(x >= 0.1 for x in f),
            )
        )
d = pd.DataFrame(o)
print(d.to_string())
d.to_csv("results/sensitivity.csv", index=False)
