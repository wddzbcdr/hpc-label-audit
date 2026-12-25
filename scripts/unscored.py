# SR14: samples of the test weeks without a forest score, by label and job status, and the four-cell share when all of them are ranked highest or lowest in their node and block
import numpy as np, json

W = "work/"
J = json.load(open(W + "occ.json"))
t0, T = J["t0"], J["T"]
z = np.load("results/cache_main.npz")
nodes = z["nodes"]
b = lambda k: np.unpackbits(z[k], axis=1)[:, :T].astype(bool)
OB, BA = b("observed"), b("anomalous")
blk = z["block"][:T]
gap = np.load(W + "gapr5.npy")
O = np.load(W + "occ.npy", mmap_mode="r")
cnt = {}
C = {k: [] for k in ("scored", "high", "low")}
ok0 = ~gap & np.isin(blk, range(153, 159))


def cells(s, y, idle, q):
    win = np.zeros((2, 2))
    pr = np.zeros((2, 2))
    for v in np.unique(q):
        for a in (0, 1):
            p = s[(q == v) & y & (idle == (a == 0))]
            if not len(p):
                continue
            for c in (0, 1):
                n = np.sort(s[(q == v) & ~y & (idle == (c == 0))])
                if len(n):
                    win[a, c] += ((np.searchsorted(n, p, "left") + np.searchsorted(n, p, "right")) / 2).sum()
                    pr[a, c] += len(p) * len(n)
    return (win - 0.5 * pr) / pr.sum() if pr.sum() else None


for i, n in enumerate(nodes):
    r = np.load(W + f"roll{'' if n % 3 == 0 else 'all'}/{n}.npz")
    s = np.full(T, np.nan, "f4")
    s[r["ts"] // 900 - t0] = r["rf"]
    k = np.flatnonzero(OB[i] & ok0)
    s = s[k]
    y = BA[i][k]
    idle = ~np.unpackbits(np.asarray(O[n]))[:T].astype(bool)[k]
    q = blk[k]
    f = np.isfinite(s)
    # blocks with no model at all, against rows with a missing sensor
    has = np.array([f[q == v].any() for v in range(153, 159)])[q - 153]
    for a, A in (("anomalous", y), ("normal", ~y)):
        for c, D in (("no_job", idle), ("job", ~idle)):
            m = A & D
            x = cnt.setdefault(f"{a}_{c}", [0, 0, 0])
            x[0] += int(m.sum())
            x[1] += int((m & ~f & has).sum())
            x[2] += int((m & ~has).sum())
    if 5 <= y[f].sum() <= f.sum() - 50:
        for w, u, g in (("scored", s[f], f), ("high", np.where(f, s, 9), None), ("low", np.where(f, s, -9), None)):
            g = np.ones(len(s), bool) if g is None else g
            x = cells(u, y[g], idle[g], q[g])
            if x is not None:
                C[w].append(x)
R = dict(
    counts={
        k: dict(samples=v[0], missing_reading=v[1], no_model=v[2], unscored=(v[1] + v[2]) / v[0])
        for k, v in cnt.items()
    }
)
for w, x in C.items():
    m = np.mean(x, 0)
    R[w] = dict(
        nodes=len(x), mean_auc=float(0.5 + m.sum()), share=float(m[0, 1] / m.sum()), parts=m.ravel().round(4).tolist()
    )
print(json.dumps(R, indent=1))
json.dump(R, open(W + "strict/unscored.json", "w"), indent=1)
