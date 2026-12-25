# SR17, stage 1: the training rows of the main replay (same rows, same random draw) with the recent trend of each sensor added
import sys

sys.path.insert(0, "scripts")
from replay_lib import *


def trend(X, idx):  # change over 1, 3 and 6 hours and standard deviation over 3 hours; nothing after slot idx
    D = [X[idx] - np.where((idx - k >= 0)[:, None], X[np.maximum(idx - k, 0)], np.nan) for k in (4, 12, 24)]
    f = np.isfinite(X)
    m = np.where(f, X, 0).astype("f8")
    c = np.nanmean(X, 0) if f.any() else np.zeros(X.shape[1])
    c = np.where(np.isfinite(c), c, 0)
    m = np.where(f, m - c, 0)
    z = np.zeros((1, X.shape[1]))
    s1 = np.concatenate([z, np.cumsum(m, 0)])
    s2 = np.concatenate([z, np.cumsum(m * m, 0)])
    n = np.concatenate([z, np.cumsum(f, 0)])
    lo = np.maximum(idx - 11, 0)
    k = n[idx + 1] - n[lo]
    with np.errstate(all="ignore"):
        sd = np.where(
            k >= 6, np.sqrt(np.maximum((s2[idx + 1] - s2[lo]) / k - ((s1[idx + 1] - s1[lo]) / k) ** 2, 0)), np.nan
        )
    return np.concatenate([*D, sd.astype("f4")], 1).astype("f4")


if __name__ == "__main__":
    os.makedirs("work/rep/tr1", exist_ok=True)
    for r in sys.argv[1:]:
        if os.path.exists(f"work/rep/tr1/{r}.npz"):
            continue
        O = []
        g = np.random.default_rng(49 if r == "other" else int(r))
        for n, raw in nodes(r):
            X, y, o, bad, ev, el, fo = load(n, raw)
            k = np.flatnonzero(ev)
            nx = np.full(T, 10**7)
            j = np.searchsorted(k, np.arange(T), "right")
            q = j < len(k)
            nx[q] = k[j[q]] - np.arange(T)[q] - 1
            use = el & fo
            w = np.flatnonzero(use & ((nx <= 8) | (g.random(T) < 0.015)))
            O.append((np.full(len(w), n, "i2"), w.astype("i4"), trend(X, w)))
        z = np.load(f"work/rep/s1/{r}.npz")
        nn = np.concatenate([a[0] for a in O])
        tt_ = np.concatenate([a[1] for a in O])
        assert (z["n"] == nn).all() and (z["t"] == tt_).all()
        np.savez(f"work/rep/tr1/{r}.npz", D=np.concatenate([a[2] for a in O]))
        print(r, len(nn), flush=True)
