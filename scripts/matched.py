import sys, tarfile, io, os, json, time, numpy as np, pyarrow.parquet as pq, warnings

warnings.filterwarnings("ignore")
from sklearn.ensemble import RandomForestClassifier as RF, HistGradientBoostingClassifier as GB
from sklearn.metrics import roc_auc_score as A

k = sys.argv[1]
J = json.load(open("work/occ.json"))
t0, T = J["t0"], J["T"]
O = np.unpackbits(np.load("work/occ.npy"), axis=1)[:, :T].astype(bool)
S = np.load("work/shared.npy")
fl = O.mean(0)
d = np.diff(np.r_[0, (fl < 0.01).astype(int), 0])
gap = np.zeros(T, bool)
for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
    if b - a >= 144:
        gap[max(0, a - 96) : b + 96] = 1
N = []
st = time.time()
with tarfile.open(f"work/all/{k}.tar") as tf:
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
        f = [c for c in d if c not in ("timestamp", "value")]
        X = d[f].astype("float32")
        ms = X.isna()
        lab = d.value.astype(float).values
        ts = d.timestamp.astype("datetime64[s, UTC]").astype("int64").values
        g = [c for c in f if ms[c].mean() < 0.5]
        ok = np.isfinite(lab) & ~ms[g].any(axis=1).values if g else np.zeros(len(d), bool)
        if ok.sum() < 5000:
            continue
        X = X.loc[ok, g].values
        y = lab[ok] > 0
        ts = ts[ok]
        c = int(len(y) * 0.8)
        u = ~y[:c]
        mu = X[:c][u].mean(0)
        sd = X[:c][u].std(0) + 1e-3
        X = np.clip((X - mu) / sd, -10, 10).astype("f4")
        i = ts // 900 - t0
        keep = (i >= 0) & (i < T)
        keep[keep] &= ~gap[i[keep]]
        tr = np.arange(len(y)) < c
        idle = np.zeros(len(y), bool)
        idle[keep] = ~O[n, i[keep]]
        sh = np.isin(ts, S)
        N.append(
            dict(
                n=n,
                cols=g,
                X=X[keep & (idle | ~tr)],
                y=y[keep & (idle | ~tr)],
                tr=tr[keep & (idle | ~tr)],
                idle=idle[keep & (idle | ~tr)],
                sh=sh[keep & (idle | ~tr)],
            )
        )


def au(y, s, w):
    y = y[w]
    return float(A(y, s[w])) if 5 <= y.sum() <= len(y) - 50 else None


def sc(z, s, nm, r):
    te = ~z["tr"]
    y = z["y"][te]
    i = z["idle"][te]
    h = z["sh"][te]
    jl = i
    r.update(
        {
            nm + "_all": au(y, s, np.ones(len(y), bool)),
            nm + "_idle": au(y, s, jl),
            nm + "_iso": au(y, s, jl & ~h),
            nm + "_busyneg": None,
        }
    )


cols = [c for c in N[0]["cols"] if all(c in z["cols"] for z in N)]
XX = []
YY = []
R = []
for z in N:
    r = dict(node=z["n"], rack=k)
    t = z["tr"]
    q = np.flatnonzero(t & z["y"])
    w = np.flatnonzero(t & ~z["y"])
    r.update(ptr=len(q), ntr=len(w))
    q = q if len(q) < 6000 else q[:: len(q) // 6000 + 1]
    w = w if len(w) < 14000 else w[:: len(w) // 14000 + 1]
    if len(q) >= 20 and len(w) >= 200:
        i = np.r_[q, w]
        m = RF(60, min_samples_leaf=3, max_features="sqrt", class_weight="balanced", random_state=0).fit(
            z["X"][i], z["y"][i]
        )
        sc(z, m.predict_proba(z["X"][~t])[:, 1], "matched", r)
    j = [z["cols"].index(c) for c in cols]
    i = np.r_[q[:: max(1, len(q) // 2000)], w[:: max(1, len(w) // 4000)]]
    XX.append(z["X"][i][:, j])
    YY.append(z["y"][i])
    R.append(r)
g = GB(max_iter=120, learning_rate=0.08, min_samples_leaf=50, random_state=0, early_stopping=False).fit(
    np.concatenate(XX), np.concatenate(YY)
)
for z, r in zip(N, R):
    j = [z["cols"].index(c) for c in cols]
    sc(z, g.predict_proba(z["X"][~z["tr"]][:, j])[:, 1], "rack", r)
    r["sec"] = round(time.time() - st)
open("work/matched.jsonl", "a").write("".join(json.dumps(r) + "\n" for r in R))
print(
    k,
    len(R),
    round(time.time() - st),
    {
        c: round(float(np.nanmedian([np.nan if r.get(c) is None else r[c] for r in R])), 2)
        for c in ("matched_idle", "matched_iso", "rack_idle", "rack_iso", "rack_all")
    },
    flush=True,
)
