# The two-hour rule of the Google trace study applied to the Marconi100 label (all events, machine-wide included)
import pandas as pd, glob, json

A = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob("results/months/*.parquet"))]).sort_values(["node", "ts"])
A["ep"] = ((A.node != A.node.shift()) | (A.ts - A.ts.shift() > 6 * 3600)).cumsum()
e = (
    A.groupby("ep")
    .agg(
        s=("ts", "first"),
        t=("ts", "last"),
        n=("ts", "size"),
        sh=("shared", "first"),
        dr=("dr", "max"),
        hw=("hw", "max"),
    )
    .reset_index()
)
e["h"] = (e.t - e.s) / 3600 + 0.25
e["sh"] = e.sh.astype(bool)
e["dr"] = e.dr.astype(bool)
e["hw"] = e.hw.astype(bool)
r = {"events": len(e), "samples": int(e.n.sum())}
for name, q in (("kept", e.h >= 2), ("dropped", e.h < 2)):
    x = e[q]
    i = x[~x.sh]
    r[name] = {
        "events": len(x),
        "event_share": len(x) / len(e),
        "sample_share": float(x.n.sum() / e.n.sum()),
        "machine_wide": float(x.sh.mean()),
        "drained": float(x.dr.mean()),
        "either": float((x.sh | x.dr).mean()),
        "hw": float(x.hw.mean()),
        "isolated": len(i),
        "isolated_drained": float(i.dr.mean()),
        "isolated_hw": float(i.hw.mean()),
        "iso_drained_or_hw_neither": float((~(i.dr | i.hw)).mean()),
    }
json.dump(r, open("results/dur2h.json", "w"), indent=1)
print(json.dumps(r, indent=1))
