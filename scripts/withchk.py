# Planned before running: on currently normal test samples, compare three 1 h / 6 h predictors of isolated onsets: board sensors (as antic_full), other Nagios checks only, both. Same split and model.
import sys, tarfile, io, json, time, glob, re, numpy as np, pandas as pd, pyarrow.parquet as pq, warnings

warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score as A
from sklearn.ensemble import HistGradientBoostingClassifier as H

S = np.load("work/shared.npy")
CUT = pd.Timestamp("2022-03-27", tz="UTC").timestamp()
CK = [
    "alive::ping",
    "ssh::daemon",
    "batchs::client",
    "sys::gpfs::status",
    "filesys::eurofusion::mount",
    "filesys::shared::mount",
    "filesys::local::mount",
    "filesys::local::avail",
    "memory::phys::total",
    "net::ib::status",
    "nvidia::configuration",
    "nvidia::memory::replace",
    "nvidia::memory::retirement",
    "bmc::events",
    "sys::rvitals",
    "sys::sssd::events",
]
for k in sys.argv[1:]:
    t0 = time.time()
    P = []
    with tarfile.open(f"work/all/{k}.tar") as tf:
        ms = [m for m in tf if m.name.endswith(".parquet")]
        nodes = [m.name.split("/")[-1][:-8] for m in ms]
        al = []
        for f in sorted(glob.glob("work/raw/year_month=*/plugin=nagios_pub/metric=state/a_0.parquet")):
            q = pq.read_table(
                f,
                columns=["timestamp", "description", "node"],
                filters=[("node", "in", nodes), ("value", ">", 0), ("description", "in", CK)],
            ).to_pandas()
            al.append(q)
        al = pd.concat(al)
        al["ts"] = al.timestamp.astype("datetime64[s, UTC]").astype("int64") // 900 * 900
        al["node"] = al.node.astype(str)
        al = {n: g for n, g in al.groupby("node")}
        for m, n in zip(ms, nodes):
            d = pq.read_table(io.BytesIO(tf.extractfile(m).read())).to_pandas()
            f = [c for c in d if c not in ("timestamp", "value")]
            d[f] = d[f].astype("f4")
            d = d[d.value.notna()].sort_values("timestamp")
            if not len(d):
                continue
            ts = d.timestamp.astype("datetime64[s, UTC]").astype("int64").values
            b = (d.value.astype(float) > 0).values
            w = np.where(b)[0]
            j = np.searchsorted(w, np.arange(len(d)), "right")
            nx = np.full(len(d), np.inf)
            sh = np.zeros(len(d), bool)
            o = j < len(w)
            if len(w):
                nx[o] = ts[w[j[o]]] - ts[o]
                sh[o] = np.isin(ts[w[j[o]]], S)
            te = ts >= CUT
            keep = ~b & (te | (np.arange(len(d)) % 8 == 0) | (nx <= 6 * 3600) & (np.arange(len(d)) % 2 == 0))
            d = d.loc[keep, f]
            t = ts[keep]
            g = al.get(n)
            for i, c in enumerate(CK):
                z = np.sort(g.ts.values[g.description.values == c]) if g is not None else np.array([], int)
                for wn, win in (("n", 0), ("h", 3600), ("d", 86400)):
                    d[f"~{i}{wn}"] = (
                        np.searchsorted(z, t + 899, "right") - np.searchsorted(z, t - win, "left")
                    ).astype("f4")
            d["_ts"] = t
            d["_nx"] = nx[keep]
            d["_sh"] = sh[keep]
            P.append(d)
    cols = [c for c in P[0] if c[0] != "_"]
    M = pd.concat([p[["_ts", "_nx", "_sh"]] for p in P])
    Z = np.empty((len(M), len(cols)), "f4")
    i = 0
    while P:
        p = P.pop(0)
        Z[i : i + len(p)] = p.reindex(columns=cols).values
        i += len(p)
        del p
    ic = np.array([c[0] == "~" for c in cols])
    T = M._ts.values
    te = T >= CUT
    for h in (1, 6):
        y = M._nx.values <= h * 3600
        sh = y & M._sh.values
        tr = T < CUT - h * 3600
        un = te & ~sh
        if not 0 < y[un].sum():
            continue
        r = dict(rack=k, h=h, npos=int(y[un].sum()))
        for nm, co in (("sensors", ~ic), ("checks", ic), ("both", ic | True)):
            s = (
                H(max_iter=120, learning_rate=0.08, random_state=0)
                .fit(Z[np.ix_(tr, co)], y[tr])
                .predict_proba(Z[np.ix_(un, co)])[:, 1]
            )
            th = np.quantile(s[~y[un]], 0.99)
            r[nm] = float(A(y[un], s))
            r[nm + "_rec1"] = float((s[y[un]] > th).mean())
        nr = np.array([c[0] == "~" and c[-1] == "h" and not c.startswith("~14") for c in cols])
        a = Z[np.ix_(un, nr)].sum(1) > 0
        r["rule_rec"] = float(a[y[un]].mean())
        r["rule_fpr"] = float(a[~y[un]].mean())
        r["sec"] = round(time.time() - t0)
        open("work/withchk.jsonl", "a").write(json.dumps(r) + "\n")
        print(r, flush=True)
