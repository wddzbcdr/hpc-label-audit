# Alert replay, shared parts: grids, events, features. Slot t is known at its end, so an event starting in slot k has lead (k-t-1)*15 min.
import tarfile, io, os, json, numpy as np, pandas as pd, pyarrow.parquet as pq

J = json.load(open("work/occ.json"))
t0, T = J["t0"], J["T"]
gap = np.load("work/gapr5.npy")
S = np.load("work/shared.npy") // 900 - t0
OCC = np.load("work/occ.npy", mmap_mode="r")
OC = np.unpackbits(np.load("work/occ.npy"), axis=1)[:, :T]
act = OC.any(1)
FL = OC[act].mean(0, dtype="f8").astype("f4")
del OC
sh = np.zeros(T, bool)
sh[S[(S >= 0) & (S < T)]] = 1
tt = (np.arange(T) + t0) * 900
BLK = tt.astype("datetime64[s]").astype("datetime64[M]").astype(int) // 4
WK = (tt // 86400 + 3) // 7
how = ((tt // 3600 + 9) % 168).astype("f4")  # 1970-01-01 was a Thursday; UTC hour of week, one hour ahead
COLS = None


def cols():
    global COLS
    if COLS is None:
        COLS = json.load(open("work/rep/colsx.json"))
    return COLS


def nodes(rack):
    with tarfile.open(f"work/all/{rack}.tar") as tf:
        for m in tf:
            if m.name.endswith(".parquet") and os.path.basename(m.name) != "388.parquet":
                yield int(os.path.basename(m.name)[:-8]), tf.extractfile(m).read()


def cs(a):
    return np.concatenate([[0], np.cumsum(a, dtype="f8")])


def back(a, w):
    c = cs(a)
    i = np.arange(len(a))
    return c[i + 1] - c[np.maximum(i + 1 - w, 0)]


def load(n, raw):
    C = cols()
    have = set(pq.ParquetFile(io.BytesIO(raw)).schema_arrow.names)
    d = pq.read_table(io.BytesIO(raw), columns=["timestamp", "value"] + [c for c in C if c in have]).to_pandas()
    k = d.timestamp.astype("datetime64[s, UTC]").astype("int64").values // 900 - t0
    g = (k >= 0) & (k < T)
    d = d[g]
    k = k[g]
    y = np.full(T, np.nan, "f4")
    v = d.value.astype(float).values
    y[k] = np.where(np.isfinite(v), v > 0, np.nan)
    X = np.full((T, len(C)), np.nan, "f4")
    X[k] = d.reindex(columns=C).values.astype("f4")
    o = np.unpackbits(np.asarray(OCC[n]))[:T].astype(bool)
    bad = y == 1
    nrm = y == 0
    clean = back(nrm, 24) == 24  # slots t-23..t all observed and normal
    ev = np.zeros(T, bool)
    ev[24:] = bad[24:] & clean[23:-1]
    # follow-up: labels observed for the next 9 slots
    ob = np.isfinite(y)
    fo = np.zeros(T, bool)
    c = cs(ob)
    i = np.arange(T - 9)
    fo[: T - 9] = (c[i + 10] - c[i + 1]) == 9
    el = clean & o & ~gap
    return X, y, o, bad, ev, el, fo


def feats(X, o, bad, idx):
    a = np.isnan(X[:, 0])
    m = np.where(np.isfinite(X), X, 0).astype("f8")
    f = np.isfinite(X)
    cm = np.vstack([np.zeros(X.shape[1]), np.cumsum(m, 0)])
    cn = np.vstack([np.zeros(X.shape[1], "i4"), np.cumsum(f, 0, dtype="i4")])
    lo = np.maximum(idx - 672, 0)
    num = cm[idx] - cm[lo]
    den = cn[idx] - cn[lo]
    with np.errstate(all="ignore"):
        mu = np.where(den >= 96, num / den, np.nan)
    B = np.concatenate([X[idx], (X[idx] - mu).astype("f4")], 1)
    i = np.arange(T)
    st = np.r_[o[0], o[1:] & ~o[:-1]]
    ls = np.maximum.accumulate(np.where(st, i, -1))
    lb = np.maximum.accumulate(np.where(bad, i, -(10**6)))
    A = np.stack(
        [
            how[idx],
            (how[idx] // 24),
            FL[idx],
            FL[idx] - FL[np.maximum(idx - 4, 0)],
            FL[idx] - FL[np.maximum(idx - 96, 0)],
            (idx - ls[idx]),
            back(st, 96)[idx],
            back(o, 96)[idx],
            np.minimum(idx - lb[idx], 10**5),
            back(bad, 2880)[idx],
        ],
        1,
    ).astype("f4")
    return A, B


NA = 10
