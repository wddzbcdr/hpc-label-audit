# E3: rolling origin. Blocks of four calendar months; train on everything before the block (at least two blocks), test on the block. Every third node, same nodes as weekall.py.
import sys, tarfile, io, os, json, time, numpy as np, pyarrow.parquet as pq, warnings

warnings.filterwarnings("ignore")
from sklearn.ensemble import RandomForestClassifier as RF

k = sys.argv[1]
J = json.load(open("work/occ.json"))
t0, T = J["t0"], J["T"]
O = np.load("work/occ.npy", mmap_mode="r")
st = time.time()
cnt = 0
gap = np.load("work/gapr5.npy")  # machine-wide job-table gaps and weeks failing the 5% rule


def fit(X, y, r):
    q = np.flatnonzero(y)
    w = np.flatnonzero(~y)
    if len(q) < 20 or len(w) < 200:
        return None
    q = q if len(q) <= 4000 else np.sort(r.choice(q, 4000, False))
    w = w if len(w) <= 8000 else np.sort(r.choice(w, 8000, False))
    i = np.r_[q, w]
    return RF(60, min_samples_leaf=3, max_features="sqrt", class_weight="balanced", random_state=0).fit(X[i], y[i])


os.makedirs("work/rollm", exist_ok=True)
with tarfile.open(f"work/all/{k}.tar") as tf:
    for m in tf:
        if not m.name.endswith(".parquet"):
            continue
        n = int(os.path.basename(m.name)[:-8])
        if n == 388 or n % 3:
            continue
        d = (
            pq.read_table(io.BytesIO(tf.extractfile(m).read()))
            .to_pandas()
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
        f = [c for c in d if c not in ("timestamp", "value")]
        X = d[f].astype("float32")
        ms = X.isna()
        lab = d.value.astype(float).values
        ts = d.timestamp.astype("datetime64[s, UTC]").astype("int64").values
        g = [c for c in f if ms[c].mean() < 0.5]
        ok = np.isfinite(lab) & ~ms[g].any(axis=1).values if g else np.zeros(len(d), bool)
        ix = ts // 900 - t0
        ok &= (ix >= 0) & (ix < T)
        if ok.sum() < 5000:
            continue
        X = X.loc[ok, g].values
        y = lab[ok] > 0
        ts = ts[ok]
        ix = ix[ok]
        idle = ~np.unpackbits(np.asarray(O[n]))[:T].astype(bool)[ix]
        b = ts.astype("datetime64[s]").astype("datetime64[M]").astype(int) // 4
        ub = np.unique(b)
        r = np.random.default_rng(0)
        a = np.full(len(y), np.nan, "f4")
        mt = a.copy()
        for q in ub[2:]:
            tr = b < q
            te = b == q
            ng = ~gap[ix]
            M = fit(X[tr & idle & ng], y[tr & idle & ng], r)
            if M is not None:
                mt[te] = M.predict_proba(X[te])[:, 1]
        np.savez_compressed(f"work/rollm/{n}.npz", ts=ts, y=y, mt=mt, idle=idle)
        cnt += 1
print(k, cnt, round(time.time() - st), flush=True)
