# per month: isolated label onsets (gap > 6 h), drain flag at the first sample, and whether another check on the same node was already firing in the previous 1 h / 6 h, against all currently normal samples
import pandas as pd, numpy as np, sys, json, os, pyarrow.parquet as pq

S = np.load("work/shared.npy")
OUT = "results/months846/"
os.makedirs(OUT, exist_ok=True)
import glob

LN = set(map(int, json.load(open("work/tarindex.json"))))  # nodes that carry public labels
for m in sys.argv[1:]:
    f = f"work/raw/year_month={m}/plugin=nagios_pub/metric=state/a_0.parquet"
    if not os.path.exists(f):
        f = f"data/nagios/{m}.parquet"
    if not os.path.exists(f):
        print(m, "no file")
        continue
    C = ["timestamp", "value", "description", "node", "nagiosdrained", "host_group"]
    c = pq.read_table(f, columns=C, filters=[("description", "=", "batchs::client::state")]).to_pandas()
    o = pq.read_table(f, columns=C, filters=[("value", ">", 0)]).to_pandas()
    o = o[o.description != "batchs::client::state"]
    c, o = [
        d[d.host_group.astype(str).str.contains("compute") & d.node.astype(str).str.isdigit()].copy() for d in (c, o)
    ]
    for d in (c, o):
        d["ts"] = d.timestamp.astype("datetime64[s, UTC]").astype("int64") // 900 * 900
        d["node"] = d.node.astype(str).astype(int)
    c = (
        c[(c.node != 388) & c.node.isin(LN)]
        .sort_values("value")
        .drop_duplicates(["node", "ts"], keep="last")
        .sort_values(["node", "ts"])
    )
    b = (c.value > 0).values
    N = c.node.values.astype("i8")
    T = c.ts.values.astype("i8")
    K = N * 10**10 + T
    a = np.where(b)[0]
    on = a[(np.diff(N[a], prepend=-1) != 0) | (np.diff(T[a], prepend=0) > 6 * 3600)]
    first = pd.Series(T).groupby(N).transform("min").values
    on = on[T[on] - first[on] > 6 * 3600]
    sh = np.isin(T[on], S)
    iso = on[~sh]
    nxt = np.full(len(c), 2**61)
    j = np.searchsorted(K[iso], K)
    ok = j < len(iso)
    nxt[ok] = K[iso][j[ok]] - K[ok]
    pr = np.r_[-(10**9), T[:-1]]
    pr[np.r_[True, N[1:] != N[:-1]]] = -(10**9)
    r = dict(
        month=m,
        isolated=len(iso),
        drain_first=int((c.nagiosdrained.astype(str).values[iso] == "1").sum()),
        normal=int((~b).sum()),
    )
    for nm, q in (("any", o), ("no_rvitals", o[o.description != "sys::rvitals"])):
        k = np.unique(q.node.values.astype("i8") * 10**10 + q.ts.values.astype("i8"))
        for w in (1, 6):

            def had(ix):
                lo = np.searchsorted(k, K[ix] - w * 3600, "left")
                hi = np.searchsorted(k, K[ix], "left")
                return hi > lo

            r[f"{nm}_on_{w}"] = int(had(iso).sum())
            z = np.where(~b)[0]
            h = had(z + 0)
            r[f"{nm}_ctl_{w}"] = int(h.sum())
    json.dump(r, open(OUT + m + ".onset.json", "w"))
    print(
        m,
        "iso onsets",
        len(iso),
        "drain at first %.2f" % (r["drain_first"] / max(len(iso), 1)),
        *[
            f"{nm}{w}h {r[f'{nm}_on_{w}'] / max(len(iso), 1):.3f} vs {r[f'{nm}_ctl_{w}'] / r['normal']:.4f}"
            for nm in ("any", "no_rvitals")
            for w in (1, 6)
        ],
        flush=True,
    )
