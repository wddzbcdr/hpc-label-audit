# Drain flag by sample, by event and at the first sample, for the nodes that carry public labels.
# Event: a run of anomalous samples on one node, gaps of up to 6 h bridged; isolated if it starts outside a machine-wide slot.
import glob, json, pandas as pd

A = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob("results/months/*.parquet"))]).sort_values(["node", "ts"])
A["ep"] = ((A.node != A.node.shift()) | (A.ts - A.ts.shift() > 6 * 3600)).cumsum()
I = A[~A.shared.astype(bool)]
g = A.groupby("ep").agg(sh=("shared", "first"), dr0=("dr", "first"))
g = g[~g.sh.astype(bool)]
m = I[I.ep.isin(g.index)].groupby("ep")[["dr", "hw"]].mean()
r = dict(
    samples=len(I),
    by_sample=float(I.dr.mean()),
    hw_sample=float(I.hw.mean()),
    both=float((I.dr & I.hw).mean()),
    events=len(g),
    by_event=float(m.dr.mean()),
    hw_event=float(m.hw.mean()),
    first=float(g.dr0.astype(bool).mean()),
    samples_of_events=int(I.ep.isin(g.index).sum()),
)
json.dump(r, open("results/drain_events.json", "w"), indent=1)
print(r)
