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
    L = []
    for n, z in Z:
        for v, c, uw, U, N in z:
            if v != "all":
                continue
            i, j = np.nonzero(N)
            L.append(
                np.stack([np.full(len(i), n), np.full(len(i), C4.index(c)), uw[i], uw[j], 2 * U[i, j], N[i, j]], 1)
            )
    L = np.concatenate(L)
    assert (L == np.round(L)).all()
    np.savez_compressed(
        "work/cache_pairs.npz",
        node=L[:, 0].astype("i2"),
        cell=L[:, 1].astype("i1"),
        week_anomalous=L[:, 2].astype("i2"),
        week_normal=L[:, 3].astype("i2"),
        wins_x2=L[:, 4].astype("i4"),
        pairs=L[:, 5].astype("i4"),
    )
    print(len(L))
