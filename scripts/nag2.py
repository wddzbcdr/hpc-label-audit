# isolated label onsets in one raw month: is the operator-drain flag already set at the first labelled sample, and did other checks fire in the 24 h before?
import pandas as pd, numpy as np, glob, sys, json, pyarrow.parquet as pq, pyarrow.compute as pc

mth = sys.argv[1]
t = pq.read_table(
    glob.glob(f"work/raw/year_month={mth}/plugin=nagios_pub/metric=state/*.parquet")[0],
    columns=["timestamp", "value", "description", "node", "nagiosdrained", "host_group"],
)
c = t.filter(pc.equal(t["description"], "batchs::client::state")).to_pandas()
c = c[c.host_group.str.contains("compute")]
c["ts"] = c.timestamp.astype("int64") // 1000 // 900 * 900
c = c.sort_values(["node", "ts"])
c["dr"] = c.nagiosdrained == "1"
o = t.filter(pc.and_(pc.greater(t["value"], 0), pc.not_equal(t["description"], "batchs::client::state"))).to_pandas()
o["ts"] = o.timestamp.astype("int64") // 1000 // 900 * 900
og = {n: g for n, g in o.groupby("node")}
S = np.load("work/shared.npy")
R = []
for n, g in c.groupby("node"):
    b = (g.value > 0).values
    ts = g.ts.values
    q = np.where(b)[0]
    if not len(q):
        continue
    st = q[np.r_[True, np.diff(ts[q]) > 6 * 3600]]
    en = np.r_[q[np.searchsorted(q, st[1:]) - 1], q[-1]] if len(st) > 1 else [q[-1]]
    for i, e in zip(st, en):
        if ts[i] - ts[0] < 86400:
            continue
        h = og.get(n)
        p = h[(h.ts >= ts[i] - 86400) & (h.ts < ts[i])] if h is not None else None
        seg = g.iloc[i : e + 1]
        seg = seg[seg.value > 0]
        old = set(h[(h.ts < ts[i] - 86400)].description) if h is not None else set()
        R.append(
            dict(
                node=n,
                ts=ts[i],
                shared=bool(np.isin(ts[i], S)),
                hours=(ts[e] - ts[i]) / 3600 + 0.25,
                n=len(seg),
                dr_first=bool(seg.dr.iloc[0]),
                dr_any=bool(seg.dr.any()),
                dr_share=float(seg.dr.mean()),
                prev=",".join(sorted(set(p.description))) if p is not None else "",
                new=",".join(sorted(set(p.description) - old)) if p is not None else "",
                at=",".join(sorted(set(h[(h.ts == ts[i])].description))) if h is not None else "",
            )
        )
R = pd.DataFrame(R)
R.to_csv(f"results/onsets_{mth}.csv", index=False)
for s, g in R.groupby("shared"):
    print(
        "shared" if s else "isolated",
        "onsets",
        len(g),
        "nodes",
        g.node.nunique(),
        "median h",
        g.hours.median(),
        "drain flag at first sample",
        g.dr_first.mean().round(3),
        "ever",
        g.dr_any.mean().round(3),
        "other check in prior 24h",
        (g.prev != "").mean().round(3),
        "new check",
        (g.new != "").mean().round(3),
        "other check at onset",
        (g["at"] != "").mean().round(3),
    )
i = R[~R.shared]
print(i.prev.str.split(",").explode().value_counts().head(8).to_dict())
print("time split long>=6h", (i.hours >= 6).sum(), "drained ever among long", i[i.hours >= 6].dr_any.mean())
