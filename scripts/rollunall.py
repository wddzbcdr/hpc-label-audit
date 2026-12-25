# rolling test for the untrained-on-labels scores: mean |z| and PCA error, fitted on past normal samples; also forest feature importance
import sys, tarfile, io, os, json, time, numpy as np, pyarrow.parquet as pq, warnings

warnings.filterwarnings("ignore")
from sklearn.decomposition import PCA

k = sys.argv[1]
J = json.load(open("work/occ.json"))
t0, T = J["t0"], J["T"]
st = time.time()
cnt = 0
os.makedirs("work/rolluall", exist_ok=True)
with tarfile.open(f"work/all/{k}.tar") as tf:
    for m in tf:
        if not m.name.endswith(".parquet"):
            continue
        n = int(os.path.basename(m.name)[:-8])
        if n == 388 or n % 3 == 0:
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
        b = ts.astype("datetime64[s]").astype("datetime64[M]").astype(int) // 4
        ub = np.unique(b)
        zm = np.full(len(y), np.nan, "f4")
        pc = zm.copy()
        for q in ub[2:]:
            tr = (b < q) & ~y
            te = b == q
            if tr.sum() < 500:
                continue
            R = X[tr][:: max(1, tr.sum() // 12000)]
            mu = R.mean(0)
            sd = R.std(0) + 1e-3
            B = np.clip((R - mu) / sd, -10, 10)
            Z = np.clip((X[te] - mu) / sd, -10, 10)
            P = PCA(20, svd_solver="covariance_eigh").fit(B)
            zm[te] = np.abs(Z).mean(1)
            pc[te] = ((Z - P.inverse_transform(P.transform(Z))) ** 2).mean(1)
        np.savez_compressed(f"work/rolluall/{n}.npz", ts=ts, y=y, zm=zm, pc=pc)
        cnt += 1
print(k, cnt, round(time.time() - st), flush=True)
