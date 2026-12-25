# SR1: sensors chosen from past rows only (new) against sensors chosen from the whole period (old): coverage, and AUC on the samples both score.
import numpy as np, json, glob, os, pandas as pd

J = json.load(open("work/occ.json"))
t0, T = J["t0"], J["T"]
gap = np.load("work/gapr5.npy")
S = np.load("work/shared.npy")
rng = np.random.default_rng(0)
R = {}
cov = {}
sel = []


def pool(s, y, b, w, aw):
    u = 0
    d = 0
    for q in np.unique(b):
        k = b == q
        Y = y[k]
        if not Y.any() or Y.all():
            continue
        n1 = int(Y.sum())
        n0 = len(Y) - n1
        u += pd.Series(s[k]).rank().values[Y].sum() - n1 * (n1 + 1) / 2
        d += n1 * n0
    return u / d if d else np.nan


D = {v: [] for v in ("all", "idle", "iso")}
c = dict(
    pos=0, neg=0, pos_new=0, neg_new=0, pos_old=0, neg_old=0, pos_idle=0, pos_idle_new=0, neg_idle=0, neg_idle_new=0
)
fs = sorted(glob.glob("work/strict/roll/*.npz") + glob.glob("work/strict/rollall/*.npz"))
for f in fs:
    n = os.path.basename(f)
    z = np.load(f)
    if not len(z["y"]):
        continue  # node without labels
    o = np.load(f.replace("/strict", ""))
    ts, y, idle = z["ts"], z["y"], z["idle"]
    a = np.full(len(ts), np.nan, "f4")
    i = np.searchsorted(ts, o["ts"])
    assert (ts[i] == o["ts"]).all() and (y[i] == o["y"]).all()
    a[i] = o["rf"]
    s = z["rf"]
    b = ts.astype("datetime64[s]").astype("datetime64[M]").astype(int) // 4
    g = (b >= 153) & ~gap[ts // 900 - t0]
    fn = np.isfinite(s) & g
    fo = np.isfinite(a) & g
    for k, m in (("pos", y), ("neg", ~y)):
        c[k] += int((g & m).sum())
        c[k + "_new"] += int((fn & m).sum())
        c[k + "_old"] += int((fo & m).sum())
        c[k + "_idle"] += int((g & m & idle).sum())
        c[k + "_idle_new"] += int((fn & m & idle).sum())
    sh = np.isin(ts, S)
    m0 = fn & fo
    for v, m in (("all", m0), ("idle", m0 & idle), ("iso", m0 & idle & ~sh)):
        if 5 <= y[m].sum() <= m.sum() - 50:
            D[v].append((int(n[:-4]), pool(a[m], y[m], b[m], 0, 0), pool(s[m], y[m], b[m], 0, 0)))
for v, r in D.items():
    r = np.array(r)
    d = r[:, 2] - r[:, 1]
    R[v] = dict(
        nodes=len(r),
        old=float(np.nanmedian(r[:, 1])),
        new=float(np.nanmedian(r[:, 2])),
        diff=float(np.nanmedian(d)),
        diff_q=[float(x) for x in np.nanquantile(d, [0.05, 0.95])],
        same=float(np.mean(d == 0)),
    )
L = [x for f in glob.glob("work/strict/log/*.json") for x in json.load(open(f))]
L = np.array([x for x in L if x[1] >= 153])
R["selection"] = dict(
    node_blocks=len(L),
    changed=float(((L[:, 3] + L[:, 4]) > 0).mean()),
    nodes_changed=float(np.mean([((L[L[:, 0] == n][:, 3:]).sum() > 0) for n in np.unique(L[:, 0])])),
    none=int((L[:, 2] == 0).sum()),
)
R["coverage"] = dict(
    c,
    **{k + "_unscored": 1 - c[k + "_new"] / c[k] for k in ("pos", "neg", "pos_idle", "neg_idle")},
    **{k + "_unscored_old": 1 - c[k + "_old"] / c[k] for k in ("pos", "neg")},
)
R["files"] = len(fs)
json.dump(R, open("work/strict/strictcmp.json", "w"), indent=1)
print(json.dumps(R, indent=0))
