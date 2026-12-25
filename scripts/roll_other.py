# SR13: gradient boosting (gb) and logistic regression (lr) in the rolling test of rollstrict.py: same rows, sensor choice, blocks and sample limits. Scores only where the forest has one and the week is kept.
import sys, tarfile, io, os, json, time, numpy as np, pyarrow.parquet as pq, warnings

warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingClassifier as GB
from sklearn.linear_model import LogisticRegression as LR

W = "work/"
J = json.load(open(W + "occ.json"))
t0, T = J["t0"], J["T"]
gap = np.load(W + "gapr5.npy")
OUT = W + "strict/rollother/"
os.makedirs(OUT, exist_ok=True)
for k in sys.argv[1:]:
    st = time.time()
    with tarfile.open(W + f"all/{k}.tar") as tf:
        for m in tf:
            if not m.name.endswith(".parquet"):
                continue
            n = int(os.path.basename(m.name)[:-8])
            old = W + f"roll{'' if n % 3 == 0 else 'all'}/{n}.npz"
            if n == 388 or not os.path.exists(old) or os.path.exists(OUT + f"{n}.npz"):
                continue
            d = (
                pq.read_table(io.BytesIO(tf.extractfile(m).read()))
                .to_pandas()
                .sort_values("timestamp")
                .reset_index(drop=True)
            )
            f = [c for c in d if c not in ("timestamp", "value")]
            X = d[f].values.astype("float32")
            ms = np.isnan(X)
            lab = d.value.astype(float).values
            ts = d.timestamp.astype("datetime64[s, UTC]").astype("int64").values
            ba = ts.astype("datetime64[s]").astype("datetime64[M]").astype(int) // 4
            ix = ts // 900 - t0
            ok = np.isfinite(lab) & (ix >= 0) & (ix < T)
            sel = {q: ms[ba < q].mean(0) < 0.5 for q in np.unique(ba)[1:]}
            X = X[ok]
            ms = ms[ok]
            y = lab[ok] > 0
            ts = ts[ok]
            b = ba[ok]
            z = np.load(old)
            v = z["ts"][np.isfinite(z["rf"])]
            want = np.zeros(len(ts), bool)
            j = np.searchsorted(ts, v)
            assert (ts[j] == v).all()
            want[j] = True
            want &= ~gap[ts // 900 - t0]
            S = {a: np.full(len(y), np.nan, "f4") for a in ("gb", "lr")}
            r = np.random.default_rng(0)
            for q in np.unique(b)[2:]:
                te = (b == q) & want
                if not te.any():
                    continue
                g = sel[q]
                tr = np.flatnonzero((b < q) & ~ms[:, g].any(1))
                p = tr[y[tr]]
                w = tr[~y[tr]]
                p = p if len(p) <= 4000 else np.sort(r.choice(p, 4000, False))
                w = w if len(w) <= 8000 else np.sort(r.choice(w, 8000, False))
                i = np.r_[p, w]
                A = X[i][:, g]
                Q = X[te][:, g]
                S["gb"][te] = (
                    GB(
                        max_iter=100,
                        learning_rate=0.1,
                        max_leaf_nodes=31,
                        min_samples_leaf=20,
                        early_stopping=False,
                        class_weight="balanced",
                        random_state=0,
                    )
                    .fit(A, y[i])
                    .predict_proba(Q)[:, 1]
                )
                mu = A.mean(0, dtype="f8")
                sd = A.std(0, dtype="f8")
                sd = np.where(sd > 1e-9, sd, 1)
                c = lambda V: np.clip((V - mu) / sd, -10, 10)
                S["lr"][te] = LR(C=0.1, class_weight="balanced", max_iter=300).fit(c(A), y[i]).decision_function(c(Q))
            np.savez_compressed(OUT + f"{n}.npz", ts=ts[want], y=y[want], gb=S["gb"][want], lr=S["lr"][want])
    print(k, round(time.time() - st), flush=True)
