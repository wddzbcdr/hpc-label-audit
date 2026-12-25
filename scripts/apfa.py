# AA2: average precision and false alarms, threshold from the previous test block's normal scores (past data only)
import numpy as np, json, glob, pandas as pd
from sklearn.metrics import average_precision_score as AP

J = json.load(open("work/occ.json"))
t0, T = J["t0"], J["T"]
S = np.load("work/shared.npy")
gap = np.load("work/gapr5.npy")
occ = np.load("work/occ.npy", mmap_mode="r")
PW = {}
for p in glob.glob("work/red/rack_*.parquet"):
    d = pd.read_parquet(p, columns=["node", "ts", "pw"])
    d = d[d.node != "388"]
    for n, h in d.groupby("node"):
        h = h.sort_values("ts")
        PW[int(n)] = (h.ts.values, h.pw.values)
R = {}
for nm in ("rf", "pw"):
    per = {v: [] for v in ("all", "jobless", "jobless_unshared")}
    tot = dict(fp=0, neg=0, tp=0, pos=0, fpj=0, negj=0, tpiso=0, posiso=0)
    for p in glob.glob("work/roll/*.npz") + glob.glob("work/rollall/*.npz"):
        z = np.load(p)
        n = int(p.split("/")[-1][:-4])
        ts, y, idle = z["ts"], z["y"], z["idle"]
        s = z["rf"]
        f = np.isfinite(s)
        if nm == "pw":
            r = PW[n]
            s = -r[1][np.searchsorted(r[0], ts)]
            f = f & np.isfinite(s)
        g = ~gap[ts // 900 - t0]
        b = ts.astype("datetime64[s]").astype("datetime64[M]").astype(int) // 4
        sh = np.isin(ts, S)
        for v, m in (("all", f & g), ("jobless", f & g & idle), ("jobless_unshared", f & g & idle & ~sh)):
            for q in np.unique(b[m]):
                k = m & (b == q)
                if y[k].sum() >= 5 and (~y[k]).sum() >= 50:
                    per[v].append((n, AP(y[k], s[k]), y[k].mean()))
        ub = np.unique(b[f])
        for a, q in zip(ub[:-1], ub[1:]):
            c = f & (b == a) & ~y
            if c.sum() < 500:
                continue
            th = np.quantile(s[c], 0.99)
            k = f & g & (b == q)
            h = s > th
            for key, mm in (
                ("fp", k & ~y & h),
                ("neg", k & ~y),
                ("tp", k & y & h),
                ("pos", k & y),
                ("fpj", k & ~y & idle & h),
                ("negj", k & ~y & idle),
                ("tpiso", k & y & ~sh & h),
                ("posiso", k & y & ~sh),
            ):
                tot[key] += int(mm.sum())
    o = {
        v: dict(
            ap=float(np.median([x[1] for x in a])),
            base=float(np.median([x[2] for x in a])),
            ap_mean=float(np.mean([x[1] for x in a])),
            base_mean=float(np.mean([x[2] for x in a])),
            n=len(a),
            nodes=len({x[0] for x in a}),
        )
        for v, a in per.items()
    }
    o["alarm"] = dict(
        tot,
        fpr=tot["fp"] / tot["neg"],
        recall=tot["tp"] / tot["pos"],
        recall_iso=tot["tpiso"] / tot["posiso"],
        precision=tot["tp"] / (tot["tp"] + tot["fp"]),
        fa_per_day_1000=tot["fp"] / tot["neg"] * 96 * 1000,
    )
    R[nm] = o
    print(nm, json.dumps(o, indent=0), flush=True)
json.dump(R, open("work/apfa.json", "w"), indent=1)
