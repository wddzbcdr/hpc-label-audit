# AA1: what carries the rolling forest's remaining skill on jobless samples? Every ninth node; permute or keep one sensor group.
import sys, tarfile, io, os, json, re, numpy as np, pandas as pd, pyarrow.parquet as pq, warnings

warnings.filterwarnings("ignore")
from sklearn.ensemble import RandomForestClassifier as RF

J = json.load(open("work/occ.json"))
t0, T = J["t0"], J["T"]
O = np.load("work/occ.npy", mmap_mode="r")
gap = np.load("work/gapr5.npy")
grp = lambda c: (
    "fan"
    if re.match(r"fan\d", c)
    else "voltage"
    if "volta" in c
    else "temperature"
    if c.endswith("temp") or "ambient" in c or "_temp_" in c or c.startswith(("gv100", "pcie"))
    else "power"
    if "power" in c or "curre" in c
    else "other"
)


def fit(X, y, r):
    q = np.flatnonzero(y)
    w = np.flatnonzero(~y)
    if len(q) < 20 or len(w) < 200:
        return None
    q = q if len(q) <= 4000 else np.sort(r.choice(q, 4000, False))
    w = w if len(w) <= 8000 else np.sort(r.choice(w, 8000, False))
    i = np.r_[q, w]
    return RF(60, min_samples_leaf=3, max_features="sqrt", class_weight="balanced", random_state=0).fit(X[i], y[i])


def pairs(s, y):
    n1 = y.sum()
    n0 = len(y) - n1
    return pd.Series(s).rank().values[y].sum() - n1 * (n1 + 1) / 2, n1 * n0


for k in sys.argv[1:]:
    if os.path.exists(f"work/attr/{k}.json"):
        continue
    out = []
    with tarfile.open(f"work/all/{k}.tar") as tf:
        for m in tf:
            if not m.name.endswith(".parquet"):
                continue
            n = int(os.path.basename(m.name)[:-8])
            if n == 388 or n % 9:
                continue
            d = (
                pq.read_table(io.BytesIO(tf.extractfile(m).read()))
                .to_pandas()
                .sort_values("timestamp")
                .reset_index(drop=True)
            )
            f = [c for c in d if c not in ("timestamp", "value", "__index_level_0__")]
            X = d[f].astype("float32")
            ms = X.isna()
            lab = d.value.astype(float).values
            ts = d.timestamp.astype("datetime64[s, UTC]").astype("int64").values
            g = [c for c in f if ms[c].mean() < 0.5]
            if not g:
                continue
            ok = np.isfinite(lab) & ~ms[g].any(axis=1).values
            ix = ts // 900 - t0
            ok &= (ix >= 0) & (ix < T)
            if ok.sum() < 5000:
                continue
            X = X.loc[ok, g].values
            y = lab[ok] > 0
            ts = ts[ok]
            ix = ix[ok]
            idle = ~np.unpackbits(np.asarray(O[n]))[:T].astype(bool)[ix] & ~gap[ix]
            G = np.array([grp(c) for c in g])
            b = ts.astype("datetime64[s]").astype("datetime64[M]").astype(int) // 4
            r = np.random.default_rng(0)
            A = {}
            cnt = {q: int((G == q).sum()) for q in np.unique(G)}
            for q in np.unique(b)[2:]:
                te = (b == q) & idle
                Y = y[te]
                M = fit(X[b < q], y[b < q], r)
                if M is None or not Y.any() or Y.all():
                    continue
                Z = X[te]

                def add(nm, s):
                    u, v = pairs(s, Y)
                    a = A.setdefault(nm, [0, 0])
                    a[0] += u
                    a[1] += v

                add("full", M.predict_proba(Z)[:, 1])
                for h in cnt:
                    c = np.flatnonzero(G == h)
                    W = Z.copy()
                    W[:, c] = Z[r.permutation(len(Z))][:, c]
                    add("perm_" + h, M.predict_proba(W)[:, 1])
                    Q = fit(X[b < q][:, c], y[b < q], r)
                    add("only_" + h, Q.predict_proba(Z[:, c])[:, 1])
                A["pos"] = A.get("pos", 0) + int(Y.sum())
            if A:
                out.append(dict(node=n, groups=cnt, pos=A.pop("pos"), **{a: float(v[0] / v[1]) for a, v in A.items()}))
    json.dump(out, open(f"work/attr/{k}.json", "w"))
