# Rolling detection: intervals from resampling 1, 2 and 4 week calendar blocks, and the range when any one week is left out
import numpy as np, json, glob, pandas as pd

J = json.load(open("work/occ.json"))
t0 = J["t0"]
gap = np.load("work/gapr5.npy")
PW = {}
for p in glob.glob("work/red/rack_*.parquet"):
    d = pd.read_parquet(p, columns=["node", "ts", "pw"])
    d = d[d.node != "388"]
    for n, h in d.groupby("node"):
        h = h.sort_values("ts")
        PW[int(n)] = (h.ts.values, h.pw.values)
Fs = sorted(glob.glob("work/roll/*.npz") + glob.glob("work/rollall/*.npz"))
Q = []
weeks = set()
for p in Fs:
    z = np.load(p)
    n = int(p.split("/")[-1][:-4])
    ts = z["ts"]
    f = np.isfinite(z["rf"]) & ~gap[ts // 900 - t0]
    r = PW[n]
    pw = -r[1][np.searchsorted(r[0], ts)]
    ts = ts[f]
    w = (ts // 86400 + 3) // 7
    b = ts.astype("datetime64[s]").astype("datetime64[M]").astype(int) // 4
    weeks |= set(w.tolist())
    for nm, s in (("rf", z["rf"][f]), ("pw", pw[f])):
        for v in ("all", "idle"):
            m = np.isfinite(s) & (z["idle"][f] if v == "idle" else True)
            y = z["y"][f][m]
            if not 5 <= y.sum() <= len(y) - 50:
                continue
            e = np.unique(np.quantile(s[m], np.linspace(0, 1, 801)))
            k = np.searchsorted(e, s[m])
            L = []
            for q in np.unique(b[m]):
                g = b[m] == q
                Y = y[g].astype(bool)
                if not Y.any() or Y.all():
                    continue
                uw, i = np.unique(w[m][g], return_inverse=True)
                K = len(e) + 1
                P = np.zeros((len(uw), K))
                N = P.copy()
                np.add.at(P, (i[Y], k[g][Y]), 1)
                np.add.at(N, (i[~Y], k[g][~Y]), 1)
                L.append((uw, P @ (np.cumsum(N, 1) - N / 2).T, P.sum(1), N.sum(1)))
            if L:
                Q.append((nm + "_" + v, L))
aw = np.array(sorted(weeks))
H = len(aw)
rng = np.random.default_rng(0)
B = 300
C = [np.ones(H)] + [np.arange(H) != i for i in range(H)]
for g in (1, 2, 4):
    c = aw // g
    u = np.unique(c)
    for _ in range(B):
        x = dict(zip(*np.unique(rng.choice(u, len(u)), return_counts=True)))
        C.append(np.array([x.get(i, 0) for i in c]))
C = np.array(C, float)
R = {}
for nm, L in Q:
    num = den = 0
    for uw, U, p, n in L:
        c = C[:, np.searchsorted(aw, uw)]
        num = num + np.einsum("ri,ij,rj->r", c, U, c)
        den = den + (c @ p) * (c @ n)
    with np.errstate(all="ignore"):
        R.setdefault(nm, []).append(num / den)
o = {"weeks": H}
for nm, r in R.items():
    m = np.nanmedian(np.array(r), 0)
    o[nm] = dict(
        point=float(m[0]),
        loo=[float(m[1 : H + 1].min()), float(m[1 : H + 1].max())],
        nodes=len(r),
        **{
            f"ci{g}": [float(v) for v in np.quantile(m[1 + H + i * B : 1 + H + (i + 1) * B], [0.025, 0.975])]
            for i, g in enumerate((1, 2, 4))
        },
    )
json.dump(o, open("results/weekblock.json", "w"), indent=1)
print(json.dumps(o))
