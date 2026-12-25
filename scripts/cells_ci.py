# SR5: uncertainty of the four-cell split. Whole calendar weeks are resampled for all nodes at once. Also by year, rack, without the largest week or day, without shared slots, and the job-absence baseline on the same samples.
import numpy as np, json, glob
from concurrent.futures import ProcessPoolExecutor

t0 = json.load(open("work/occ.json"))["t0"]
gap = np.load("work/gapr5.npy")
S = np.load("work/shared.npy")
wk = lambda t: (t // 86400 + 3) // 7
C4 = ("00", "01", "10", "11")


def load(p):
    z = np.load(p)
    ts = z["ts"]
    g = np.isfinite(z["rf"]) & ~gap[ts // 900 - t0]
    return ts[g], z["y"][g], z["idle"][g], z["rf"][g]


def one(p):  # per block and cell: wins and pairs by (week of the anomalous, week of the normal sample)
    ts, y, idle, s = load(p)
    n = int(p.split("/")[-1][:-4])
    w = wk(ts)
    b = ts.astype("datetime64[s]").astype("datetime64[M]").astype(int) // 4
    sh = np.isin(ts, S)
    dd = ts // 86400
    out = []
    if y.sum() < 5 or (~y).sum() < 50:
        return n, None
    for q in np.unique(b):
        m = b == q
        uw = np.unique(w[m])
        k = len(uw)
        I = np.searchsorted(uw, w)
        for v in ("all", "iso", "noday"):
            for c in C4:
                a = np.flatnonzero(
                    m
                    & y
                    & (idle == (c[0] == "0"))
                    & (~sh if v == "iso" else True)
                    & (~np.isin(dd, DAY) if v == "noday" else True)
                )
                e = np.flatnonzero(m & ~y & (idle == (c[1] == "0")))
                N = np.outer(np.bincount(I[a], minlength=k), np.bincount(I[e], minlength=k)).astype(float)
                U = np.zeros((k, k))
                if N.sum():
                    for j in range(k):
                        x = np.sort(s[e[I[e] == j]])
                        if len(x):
                            U[:, j] = np.bincount(
                                I[a],
                                (np.searchsorted(x, s[a], "left") + np.searchsorted(x, s[a], "right")) / 2,
                                minlength=k,
                            )
                out.append((v, c, uw, U, N))
    return n, out


def days(p):
    ts, y, _, _ = load(p)
    u, c = np.unique(ts[y] // 86400, return_counts=True)
    return dict(zip(u.tolist(), c.tolist()))


def init(d):
    global DAY
    DAY = d


if __name__ == "__main__":
    F = sorted(glob.glob("work/roll/*.npz") + glob.glob("work/rollall/*.npz"))
    with ProcessPoolExecutor(3) as ex:
        D = {}
        for d in ex.map(days, F, chunksize=20):
            for a, c in d.items():
                D[a] = D.get(a, 0) + c
    top = max(D, key=D.get)
    with ProcessPoolExecutor(3, initializer=init, initargs=([top],)) as ex:
        Z = [z for z in ex.map(one, F, chunksize=8) if z[1]]
    W = np.unique(np.concatenate([o[2] for _, z in Z for o in z]))
    H = len(W)
    rng = np.random.default_rng(0)
    B = 2000
    boot = np.array([np.bincount(rng.integers(0, H, H), minlength=H) for _ in range(B)])
    yr = (W * 7 - 3).astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
    ws = np.zeros(H)
    dayw = int((top + 3) // 7)
    wt = [np.ones(H)]
    nm = ["main"]
    for y_ in np.unique(yr):
        wt.append((yr == y_) * 1.0)
        nm.append(f"year_{y_}")
    wt.append((W != dayw) * 1.0)
    nm.append("no_top_week")
    loo = [(W != x) * 1.0 for x in W]
    Ck = np.vstack([wt, loo, boot])
    nk = len(wt)

    def calc(v, Ck):
        A = np.full((len(Z), len(Ck), 8), np.nan)
        for i, (n, z) in enumerate(Z):
            u = np.zeros((len(Ck), 4))
            p = np.zeros((len(Ck), 4))
            for vv, c, uw, U, N in z:
                if vv != v or not N.sum():
                    continue
                q = Ck[:, np.searchsorted(W, uw)]
                j = C4.index(c)
                u[:, j] += ((q @ U) * q).sum(1)
                p[:, j] += ((q @ N) * q).sum(1)
            t = p.sum(1)
            k = t > 0
            A[i, k, :4] = (u[k] - 0.5 * p[k]) / t[k, None]
            A[i, k, 4:] = p[k] / t[k, None]
        return A

    A = calc("all", Ck)
    nodes = np.array([n for n, _ in Z])
    rk = nodes // 20

    def summ(A):
        m = np.nanmean(A, 0)
        d = m[:, :4].sum(1)
        return m, d, m[:, 1] / d

    m, d, r = summ(A)
    bo = slice(nk + H, None)
    q = lambda x: [float(v) for v in np.nanquantile(x, [0.025, 0.975])]
    ab = 0.5 + (A[..., 5] - A[..., 6]) / 2
    au = 0.5 + A[..., :4].sum(-1)
    jm = np.nanmean(ab, 0)
    jd = np.nanmedian(ab, 0)
    am = np.nanmedian(au, 0)
    R = dict(
        nodes=len(Z),
        weeks=H,
        top_day=str(np.datetime64(int(top), "D")),
        top_day_samples=D[top],
        contrib={c: [float(m[0, i]), *q(m[bo, i])] for i, c in enumerate(C4)},
        ratio=[float(r[0]), *q(r[bo])],
        denominator=[float(d[0]), *q(d[bo])],
        boot_small=int((d[bo] < 0.02).sum()),
        boot_negative=int((d[bo] <= 0).sum()),
        by={
            k: dict(ratio=float(r[i]), auc=float(0.5 + d[i]), nodes=int(np.isfinite(A[:, i, 0]).sum()))
            for i, k in enumerate(nm)
        },
        leave_week=[float(r[nk : nk + H].min()), float(r[nk : nk + H].max())],
        job_absence=dict(
            mean=[float(jm[0]), *q(jm[bo])],
            median=[float(jd[0]), *q(jd[bo])],
            rf_mean=[float(0.5 + d[0]), *q(0.5 + d[bo])],
            rf_median=[float(am[0]), *q(am[bo])],
            diff_mean=[float(0.5 + d[0] - jm[0]), *q(0.5 + d[bo] - jm[bo])],
            diff_median=[float(np.nanmedian(au[:, 0] - ab[:, 0])), *q(np.nanmedian(au[:, bo] - ab[:, bo], 0))],
        ),
    )
    lr = [float((lambda x: x[1] / x[:4].sum())(np.nanmean(A[rk != x, 0], 0))) for x in np.unique(rk)]
    R["leave_rack"] = [min(lr), max(lr)]
    R["node_ratio_note"] = "ratio of node means"
    for v in ("iso", "noday"):
        a = calc(v, np.vstack([np.ones(H), boot[:1000]]))
        m2, d2, r2 = summ(a)
        R[v] = dict(
            ratio=[float(r2[0]), *q(r2[1:])],
            auc=float(0.5 + d2[0]),
            nodes=int(np.isfinite(a[:, 0, 0]).sum()),
            contrib=[float(x) for x in m2[0, :4]],
            small=int((d2[1:] < 0.02).sum()),
        )
    json.dump(R, open("work/cells_ci.json", "w"), indent=1)
    print(json.dumps(R, indent=0))
