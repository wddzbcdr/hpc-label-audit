# per rack tar -> per-node results + reduced columns. Usage: reduce.py k.tar
import sys, tarfile, io, os, json, numpy as np, pandas as pd, pyarrow.parquet as pq, warnings

warnings.filterwarnings("ignore")
os.environ["OMP_NUM_THREADS"] = "1"
from sklearn.metrics import roc_auc_score as A
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier

T = sys.argv[1]
out = []
keep = []


def ep(ts, ix, g=6 * 3600):
    if len(ix) == 0:
        return []
    s = ts[ix]
    c = np.where(np.diff(s) > g)[0] + 1
    return np.split(ix, c)


def auc(y, s):
    return float(A(y, s)) if 0 < y.sum() < len(y) else None


def det(name, s, y, ts, r):
    r[name + "_auc"] = auc(y, s)
    if y.sum() == 0:
        return
    n = s[y == 0]
    rng = np.random.default_rng(0)
    j = rng.random(len(s)) * 1e-9
    th = np.quantile((s + j)[y == 0], 0.99)
    al = (s + j) > th
    E = ep(ts, np.where(y)[0])
    r[name + "_hit"] = sum(bool(al[e].any()) for e in E)
    r[name + "_on"] = sum(bool(al[e[0]]) for e in E)
    r["ep_test"] = len(E)


with tarfile.open("work/all/" + T) as tf:
    for m in tf:
        if not m.name.endswith(".parquet"):
            continue
        node = os.path.basename(m.name)[:-8]
        r = dict(node=node, rack=T[:-4])
        d = pq.read_table(io.BytesIO(tf.extractfile(m).read())).to_pandas()
        d = d.sort_values("timestamp").reset_index(drop=True)
        f = [c for c in d.columns if c not in ("timestamp", "value")]
        d[f] = d[f].astype("float32")
        miss = d[f].isna()
        lab = d.value.astype("float").values
        ts = d.timestamp.astype("datetime64[s, UTC]").astype("int64").values
        pw = d.total_power_avg.values if "total_power_avg" in d else np.full(len(d), np.nan)
        allm = miss.all(axis=1).values
        anym = miss.any(axis=1).values
        keep.append(
            pd.DataFrame(
                dict(node=node, ts=ts, lab=lab, pw=pw, amb=d.ambient_avg if "ambient_avg" in d else np.nan, miss=allm)
            )
        )
        r.update(
            rows=len(d),
            nfeat=len(f),
            nlab=int(np.isfinite(lab).sum()),
            npos=int((lab > 0).sum()),
            npos2=int((lab == 2).sum()),
            pos_miss=int(((lab > 0) & allm).sum()),
            neg_miss=int(((lab == 0) & allm).sum()),
        )
        # drop columns missing >50% then dropna, as published protocol
        g = [c for c in f if miss[c].mean() < 0.5]
        r["nfeat_used"] = len(g)
        ok = np.isfinite(lab) & ~miss[g].any(axis=1).values if g else np.zeros(len(d), bool)
        if ok.sum() > 5000 and "total_power_avg" in g:
            X = d.loc[ok, g].values
            y = (lab[ok] > 0).astype(int)
            t = ts[ok]
            p = pw[ok]
            c = int(len(y) * 0.8)
            r["pos_train"] = int(y[:c].sum())
            r["pos_test"] = int(y[c:].sum())
            r["pw_auc_all"] = auc(y, -p)
            th = np.quantile(p, 0.2) * 1.05
            r["idle_thr"] = float(th)
            idle = p < th
            r["idle_pos"] = float(idle[y == 1].mean()) if y.any() else None
            r["idle_neg"] = float(idle[y == 0].mean())
            r["pw_auc_idle"] = auc(y[idle], -p[idle])
            yt = y[c:]
            tt = t[c:]
            if 0 < yt.sum() < len(yt):
                n = y[:c] == 0
                mu = X[:c][n].mean(0)
                sd = X[:c][n].std(0) + 1e-3
                B = np.clip((X - mu) / sd, -10, 10)
                tr = B[:c][n]
                tr = tr[:: max(1, len(tr) // 12000)]
                P = PCA(20, svd_solver="covariance_eigh").fit(tr)
                Z = B[c:]
                e = ((Z - P.inverse_transform(P.transform(Z))) ** 2).mean(1)
                det("power", -p[c:].astype(float), yt, tt, r)
                det("pca", e.astype(float), yt, tt, r)
                det("zmean", np.abs(Z).mean(1).astype(float), yt, tt, r)
                if y[:c].sum() >= 20:
                    q = np.where(y[:c] == 1)[0]
                    w = np.where(y[:c] == 0)[0][::5]
                    q = q if len(q) < 6000 else q[:: len(q) // 6000 + 1]
                    ii = np.r_[q, w]
                    rf = RandomForestClassifier(
                        n_estimators=60,
                        min_samples_leaf=3,
                        max_features="sqrt",
                        class_weight="balanced",
                        random_state=0,
                    ).fit(B[ii], y[ii])
                    s = rf.predict_proba(Z)[:, 1]
                    det("rf", s, yt, tt, r)
                    np.savez_compressed(
                        f"work/red/{node}.npz",
                        ts=tt,
                        y=yt,
                        pw=p[c:],
                        pca=e.astype("f4"),
                        rf=s.astype("f4"),
                        zm=np.abs(Z).mean(1).astype("f4"),
                    )
                else:
                    np.savez_compressed(
                        f"work/red/{node}.npz",
                        ts=tt,
                        y=yt,
                        pw=p[c:],
                        pca=e.astype("f4"),
                        zm=np.abs(Z).mean(1).astype("f4"),
                    )
        out.append(r)
pd.concat(keep).to_parquet(f"work/red/rack_{T[:-4]}.parquet")
json.dump(out, open(f"work/red/rack_{T[:-4]}.json", "w"))
print(T, len(out))
