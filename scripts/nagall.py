# per raw month: public label vs scheduler check, operator-drain flag, hardware checks; writes one json per month and the annotated anomalous samples
import pandas as pd, numpy as np, sys, json, os, glob, pyarrow.parquet as pq

S = np.load("work/shared.npy")
OUT = "results/months/"
os.makedirs(OUT, exist_ok=True)
HW = [
    "sys::rvitals",
    "bmc::events",
    "nvidia::memory::replace",
    "nvidia::memory::retirement",
    "memory::phys::total",
    "net::ib::status",
    "dev::raid::status",
]


def lo(p):
    d = pd.read_parquet(p, columns=["ts", "lab", "node"])
    d = d[d.lab.notna()]
    return pd.DataFrame(
        dict(
            ts=d.ts.values.astype("i4"),
            lab=d.lab.values.astype("i1"),
            node=d.node.astype(str).astype(int).values.astype("i2"),
        )
    )


LAB = pd.concat([lo(p) for p in sorted(glob.glob("work/red/rack_*.parquet")) if "other" not in p], ignore_index=True)
LAB = LAB[LAB.node != 388]
for m in sys.argv[1:]:
    f = f"work/raw/year_month={m}/plugin=nagios_pub/metric=state/a_0.parquet"
    if not os.path.exists(f):
        print(m, "no file")
        continue
    C = ["timestamp", "value", "description", "node", "nagiosdrained"]
    c = pq.read_table(f, columns=C, filters=[("description", "=", "batchs::client::state")]).to_pandas()
    o = pq.read_table(f, columns=C, filters=[("value", ">", 0)]).to_pandas()
    o = o[o.description != "batchs::client::state"]
    c, o = [d[d.node.astype(str).str.isdigit()].copy() for d in (c, o)]
    for d in (c, o):
        d["ts"] = d.timestamp.astype("datetime64[s, UTC]").astype("int64") // 900 * 900
        d["node"] = d.node.astype(str).astype(int)
    c = c.sort_values("value").drop_duplicates(["node", "ts"], keep="last")
    c["dr"] = c.nagiosdrained.astype(str) == "1"
    L = LAB[(LAB.ts >= c.ts.min()) & (LAB.ts <= c.ts.max())]
    j = L.merge(c[["node", "ts", "value", "dr"]], on=["node", "ts"], how="left")
    y = j.lab > 0
    r = j.value > 0
    sh = j.ts.isin(S)
    j["dr"] = j.dr.fillna(False).astype(bool)
    a = j[y].copy()
    a["shared"] = sh[y]
    q = o[o.node.isin(set(L.node))]
    k = q.merge(j[["node", "ts", "lab"]], on=["node", "ts"])
    ch = {}
    for d, g in k.drop_duplicates(["node", "ts", "description"]).groupby("description"):
        ch[d] = dict(fired=len(g), lab=int((g.lab > 0).sum()))
    hw = k[k.description.isin(HW)].drop_duplicates(["node", "ts"])[["node", "ts"]]
    a = a.merge(hw.assign(hw=True), on=["node", "ts"], how="left")
    a["hw"] = a.hw.fillna(False).astype(bool)
    anyc = k.drop_duplicates(["node", "ts"])[["node", "ts"]]
    a = a.merge(anyc.assign(other=True), on=["node", "ts"], how="left")
    a["other"] = a.other.fillna(False).astype(bool)
    x = dict(
        month=m,
        n=len(j),
        matched=int(j.value.notna().sum()),
        anom=int(y.sum()),
        both=int((y & r).sum()),
        lab_only=int((y & ~r).sum()),
        chk_only=int((~y & r).sum()),
        drained=int(j.dr.sum()),
        dr_lab=int((j.dr & y).sum()),
        shared=int(a.shared.sum()),
        dr_shared=int((a.dr & a.shared).sum()),
        dr_iso=int((a.dr & ~a.shared).sum()),
        hw_iso=int((a.hw & ~a.shared).sum()),
        hw_shared=int((a.hw & a.shared).sum()),
        other_iso=int((a.other & ~a.shared).sum()),
        checks=ch,
    )
    json.dump(x, open(OUT + m + ".json", "w"))
    a[["node", "ts", "lab", "dr", "shared", "hw", "other"]].to_parquet(OUT + m + ".parquet", index=False)
    i = max(x["anom"] - x["shared"], 1)
    print(
        m,
        "n",
        x["n"],
        "matched %.3f" % (x["matched"] / max(x["n"], 1)),
        "anom",
        x["anom"],
        "labonly",
        x["lab_only"],
        "chkonly",
        x["chk_only"],
        "| iso drained %.2f" % (x["dr_iso"] / i),
        "iso hw %.2f" % (x["hw_iso"] / i),
        "| shared drained %.2f" % (x["dr_shared"] / max(x["shared"], 1)),
        flush=True,
    )
