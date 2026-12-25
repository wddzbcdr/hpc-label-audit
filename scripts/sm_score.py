# CC1: AUC of high GPU power, high GPU temperature and low power one minute before an XID event, by reference set and event type
import pandas as pd, numpy as np, glob, json

E = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("work/summit/ev/*.parquet"))])
E = E[E.label > 0].copy()
E["m"] = E.timestamp.values.astype("datetime64[m]").astype("int64")
hw, app = {48, 63, 74}, {13, 31, 43, 45}
E = E.sort_values(["hostname", "m"])
new = (E.hostname != E.hostname.shift()) | (E.m.diff() > 60)
E["id"] = new.cumsum()
ev = (
    E.groupby("id")
    .agg(
        hostname=("hostname", "first"),
        m=("m", "first"),
        alloc=("allocation_id", "max"),
        xids=("xid", lambda x: tuple(sorted(set(x)))),
        ts=("timestamp", "first"),
    )
    .reset_index(drop=True)
)
ev["hw"] = [bool(set(x) & hw) for x in ev["xids"]]
ev["app"] = [bool(set(x) & app) and not set(x) & hw for x in ev["xids"]]
ev["day"] = ev.ts.dt.date.astype(str)
j = ev[ev.alloc > 0].groupby("alloc").size().sort_values(ascending=False)
dy = ev.day.value_counts()
R = dict(
    days_read=len(glob.glob("work/summit/ev/*.parquet")),
    events=len(ev),
    nodes=int(ev.hostname.nunique()),
    app=float(ev.app.mean()),
    hw_n=int(ev.hw.sum()),
    hw_nodes=int(ev[ev.hw].hostname.nunique()),
    xid_first=ev["xids"].map(lambda x: x[0]).value_counts().to_dict(),
    busy=float((ev.alloc > 0).mean()),
    jobs=len(j),
    top10jobs=float(j.head(10).sum() / len(ev)),
    jobs_ge10=int((j >= 10).sum()),
    share_ge10=float(j[j >= 10].sum() / len(ev)),
    top3days=float(dy.head(3).sum() / len(ev)),
    shared5=float((ev.groupby([ev.m // 15]).hostname.transform("nunique") >= 5).mean()),
    alone=float((ev.groupby([ev.m // 15]).hostname.transform("nunique") == 1).mean()),
    hw_busy=float((ev[ev.hw].alloc > 0).mean()),
)
bad = E.groupby("hostname").m.apply(np.array).to_dict()
G = ["p0_gpu0_power", "p0_gpu1_power", "p0_gpu2_power", "p1_gpu0_power", "p1_gpu1_power", "p1_gpu2_power"]
O = []
for f in sorted(glob.glob("work/summit/rg/*.parquet")):
    d = pd.read_parquet(f)
    d["hostname"] = d.hostname.astype(str)
    d["gp"] = d[G].sum(axis=1, min_count=6)
    d["gt"] = d[[f"gpu{i}_core_temp" for i in range(6)]].mean(axis=1)
    lo, hi = d.m.min(), d.m.max()
    e = ev[(ev.m - 1 >= lo) & (ev.m - 1 <= hi)]
    for m, g in e.groupby("m"):
        x = d[d.m == m - 1].set_index("hostname")
        x = x[~x.index.duplicated()]
        near = np.array([h in bad and (abs(bad[h] - m) <= 60).any() for h in x.index])
        ref = x[~near]
        for r in g.itertuples():
            if r.hostname not in x.index:
                continue
            v = x.loc[r.hostname]
            b = dict(f=f[-15:-8], day=r.day, hw=r.hw, app=r.app, alloc=r.alloc, busy=v.alloc > 0, host=r.hostname)
            for nm, q in (
                ("all", ref),
                ("busy", ref[ref.alloc > 0]),
                ("job", ref[(ref.alloc == v.alloc) & (v.alloc > 0)]),
            ):
                for s in ("gp", "gt"):
                    w = q[s].dropna().values
                    b[f"{s}_{nm}"] = (
                        ((w < v[s]).mean() + 0.5 * (w == v[s]).mean())
                        if len(w) >= (3 if nm == "job" else 50) and np.isfinite(v[s])
                        else np.nan
                    )
            b["gpw"] = v.gp
            b["ref_busy"] = (ref.alloc > 0).mean()
            O.append(b)
O = pd.DataFrame(O)
O.to_parquet("work/summit/score.parquet")
rng = np.random.default_rng(0)


def ci(s, w):
    k = s.notna()
    s = s[k]
    w = w[k]
    if len(s) < 10:
        return None
    D = w.unique()
    a = s.groupby(w).agg(["sum", "count"]).loc[D].values
    i = rng.integers(0, len(D), (1000, len(D)))
    b = a[i].sum(1)
    b = b[:, 0] / b[:, 1]
    return [
        round(float(s.mean()), 3),
        round(float(np.quantile(b, 0.025)), 3),
        round(float(np.quantile(b, 0.975)), 3),
        len(s),
        len(D),
    ]


for t, q in (("any", O), ("app", O[O.app]), ("hw", O[O.hw])):
    R[t] = {c: ci(q[c], q.day) for c in O if c.startswith(("gp_", "gt_"))}
    # one value per job, so that one large job does not dominate
    a = q[q.alloc > 0].groupby(["alloc", "day"])[[c for c in O if c.startswith(("gp_", "gt_"))]].mean().reset_index()
    R[t + "_perjob"] = {c: ci(a[c], a.day) for c in a if c.startswith(("gp_", "gt_"))}
R["scored"] = len(O)
R["ref_busy"] = float(O.ref_busy.mean()) if len(O) else None
json.dump(R, open("work/summit/cc1.json", "w"), indent=1, default=str)
print(json.dumps(R, default=str, indent=None))
