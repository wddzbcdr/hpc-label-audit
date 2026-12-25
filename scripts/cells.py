# Four-cell AUC decomposition by job status of the positive and the negative sample, inside node and test block. 0 = no recorded job, 1 = job; positive first.
import numpy as np, pandas as pd, json, glob

J = json.load(open("work/occ.json"))
t0 = J["t0"]
gap = np.load("work/gapr5.npy")
S = np.load("work/shared.npy")
PW = {}
for p in glob.glob("work/red/rack_*.parquet"):
    d = pd.read_parquet(p, columns=["node", "ts", "pw"])
    d = d[d.node != "388"]
    for n, h in d.groupby("node"):
        h = h.sort_values("ts")
        PW[int(n)] = (h.ts.values, h.pw.values.astype("f4"))
R = {"rf": [], "pw": []}
iso_nodes = {"rf": [], "pw": []}


def U(s, Y):
    n1 = int(Y.sum())
    n0 = len(Y) - n1
    return (0.0, 0) if not n1 or not n0 else (float(pd.Series(s).rank().values[Y].sum() - n1 * (n1 + 1) / 2), n1 * n0)


for p in glob.glob("work/roll/*.npz") + glob.glob("work/rollall/*.npz"):
    z = np.load(p)
    n = int(p.split("/")[-1][:-4])
    ts, y, idle = z["ts"], z["y"], z["idle"]
    r = PW[n]
    b = ts.astype("datetime64[s]").astype("datetime64[M]").astype(int) // 4
    g = np.isfinite(z["rf"]) & ~gap[ts // 900 - t0]
    sh = np.isin(ts, S)
    for nm, s in (("rf", z["rf"]), ("pw", -r[1][np.searchsorted(r[0], ts)])):
        A = {k: [0.0, 0] for k in ("00", "01", "10", "11", "all", "j", "ji", "a2")}
        f = g & np.isfinite(s)
        for q in np.unique(b[f]):
            m = f & (b == q)
            for i in (0, 1):
                for j in (0, 1):
                    k = m & np.where(y, idle == (i == 0), idle == (j == 0))
                    u, v = U(s[k], y[k])
                    a = A[f"{i}{j}"]
                    a[0] += u
                    a[1] += v
            for nm2, k in (("all", m), ("j", m & idle), ("ji", m & idle & ~sh)):
                u, v = U(s[k], y[k])
                A[nm2][0] += u
                A[nm2][1] += v
        k = f
        ok = y[k].sum() >= 5 and (~y[k]).sum() >= 50 and A["all"][1] > 0
        if ok:
            m = f & idle
            mi = m & ~sh
            W = A["all"][1]
            R[nm].append(
                dict(
                    node=n,
                    auc=A["all"][0] / W,
                    **{"w" + c: A[c][1] / W for c in ("00", "01", "10", "11")},
                    **{"a" + c: A[c][0] / A[c][1] if A[c][1] else np.nan for c in ("00", "01", "10", "11")},
                    **{"c" + c: (A[c][0] - 0.5 * A[c][1]) / W for c in ("00", "01", "10", "11")},
                    jobless=A["j"][0] / A["j"][1] if A["j"][1] else np.nan,
                    iso=A["ji"][0] / A["ji"][1] if A["ji"][1] and y[mi].sum() >= 5 and (~y[mi]).sum() >= 45 else np.nan,
                )
            )
O = {}
for nm, r in R.items():
    d = pd.DataFrame(r)
    assert np.allclose(d.auc, 0.5 + d[["c00", "c01", "c10", "c11"]].sum(axis=1))
    s = d[d.iso.notna()]
    O[nm] = dict(
        nodes=len(d),
        mean={k: round(float(v), 3) for k, v in d.drop(columns="node").mean().items()},
        median={k: round(float(v), 3) for k, v in d.drop(columns="node").median().items()},
        same_nodes=dict(
            n=len(s),
            all=round(float(s.auc.median()), 3),
            jobless=round(float(s.jobless.median()), 3),
            iso=round(float(s.iso.median()), 3),
        ),
    )
    print(nm, json.dumps(O[nm]))
json.dump(O, open("work/cells.json", "w"), indent=1)
