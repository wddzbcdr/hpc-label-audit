# Rolling origin with a strict time boundary: for each test block the sensors are chosen from the missing rate of the rows before that block only.
# Blocks of four calendar months; train on everything before the block (at least two blocks), test on the block. Forest (rf), forest trained on unallocated samples (mt, every third node), mean |z| (zm), PCA error (pc).
import sys, tarfile, io, os, json, time, numpy as np, pyarrow.parquet as pq, warnings

warnings.filterwarnings("ignore")
from sklearn.ensemble import RandomForestClassifier as RF
from sklearn.decomposition import PCA

k = sys.argv[1]
W = "work/"
D = W + "strict/"
J = json.load(open(W + "occ.json"))
t0, T = J["t0"], J["T"]
O = np.load(W + "occ.npy", mmap_mode="r")
st = time.time()
cnt = 0
log = []


def fit(X, y, r):
    q = np.flatnonzero(y)
    w = np.flatnonzero(~y)
    if len(q) < 20 or len(w) < 200:
        return None
    q = q if len(q) <= 4000 else np.sort(r.choice(q, 4000, False))
    w = w if len(w) <= 8000 else np.sort(r.choice(w, 8000, False))
    i = np.r_[q, w]
    return RF(60, min_samples_leaf=3, max_features="sqrt", class_weight="balanced", random_state=0).fit(X[i], y[i])


with tarfile.open(W + f"all/{k}.tar") as tf:
    for m in tf:
        if not m.name.endswith(".parquet"):
            continue
        n = int(os.path.basename(m.name)[:-8])
        if n == 388:
            continue
        d = (
            pq.read_table(io.BytesIO(tf.extractfile(m).read()))
            .to_pandas()
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
        f = np.array([c for c in d if c not in ("timestamp", "value")])
        X = d[list(f)].values.astype("float32")
        ms = np.isnan(X)
        lab = d.value.astype(float).values
        ts = d.timestamp.astype("datetime64[s, UTC]").astype("int64").values
        full = ms.mean(0) < 0.5
        ba = ts.astype("datetime64[s]").astype("datetime64[M]").astype(int) // 4
        ix = ts // 900 - t0
        ok = np.isfinite(lab) & (ix >= 0) & (ix < T)
        sel = {q: (ms[ba < q].mean(0) < 0.5) for q in np.unique(ba)[1:]}
        X = X[ok]
        ms = ms[ok]
        y = lab[ok] > 0
        ts = ts[ok]
        ix = ix[ok]
        b = ba[ok]
        idle = ~np.unpackbits(np.asarray(O[n]))[:T].astype(bool)[ix]
        ub = np.unique(b)
        r = np.random.default_rng(0)
        S = {a: np.full(len(y), np.nan, "f4") for a in ("rf", "mt", "zm", "pc")}
        for q in ub[2:]:
            g = sel[q]
            log.append((n, int(q), int(g.sum()), int((g & ~full).sum()), int((full & ~g).sum())))
            if not g.any():
                continue
            c = ~ms[:, g].any(1)
            tr = (b < q) & c
            te = (b == q) & c
            if not te.any():
                continue
            Q = X[te][:, g]
            A = X[tr][:, g]
            ya = y[tr]
            M = fit(A, ya, r)
            if M is not None:
                S["rf"][te] = M.predict_proba(Q)[:, 1]
            if n % 3 == 0:
                M = fit(A[idle[tr]], ya[idle[tr]], r)
                if M is not None:
                    S["mt"][te] = M.predict_proba(Q)[:, 1]
            if (~ya).sum() >= 500:
                R = A[~ya]
                R = R[:: max(1, len(R) // 12000)]
                mu = R.mean(0)
                sd = R.std(0) + 1e-3
                B = np.clip((R - mu) / sd, -10, 10)
                Z = np.clip((Q - mu) / sd, -10, 10)
                P = PCA(min(20, B.shape[1] - 1), svd_solver="covariance_eigh").fit(B)
                S["zm"][te] = np.abs(Z).mean(1)
                S["pc"][te] = ((Z - P.inverse_transform(P.transform(Z))) ** 2).mean(1)
        s = "" if n % 3 == 0 else "all"
        np.savez_compressed(D + f"roll{s}/{n}.npz", ts=ts, y=y, rf=S["rf"], mt=S["mt"], idle=idle)
        np.savez_compressed(D + f"rollu{s}/{n}.npz", ts=ts, y=y, zm=S["zm"], pc=S["pc"])
        cnt += 1
json.dump(log, open(D + f"log/{k}.json", "w"))
print(k, cnt, round(time.time() - st), flush=True)
