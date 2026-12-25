import pandas as pd, numpy as np, json, warnings

warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

d = pd.read_parquet("work/m100/388.parquet").sort_values("timestamp").reset_index(drop=True)
f = [c for c in d.columns if c not in ("timestamp", "value")]
d["miss"] = d[f].isna().all(axis=1)
lab = d.value.astype("float")


# episodes: bad samples whose neighbours are <=6h apart
def episodes(ts, b, gap="6h"):
    idx = np.where(b)[0]
    if len(idx) == 0:
        return np.full(len(b), -1)
    e = np.full(len(b), -1)
    k = 0
    e[idx[0]] = 0
    for a, c in zip(idx[:-1], idx[1:]):
        if ts[c] - ts[a] > pd.Timedelta(gap):
            k += 1
        e[c] = k
    return e


def ev(name, s, y, ts, out, fpr=0.01):
    s = np.asarray(s, float)
    y = np.asarray(y, int)
    thr = np.quantile(s[y == 0], 1 - fpr)
    al = s > thr
    e = episodes(ts, y > 0)
    n = e.max() + 1
    hit = sum(al[e == k].any() for k in range(n))
    on = sum(al[np.where(e == k)[0][0]] for k in range(n))
    out.append(
        dict(
            det=name,
            auc=round(roc_auc_score(y, s), 3),
            ap=round(average_precision_score(y, s), 3),
            episodes=int(n),
            hit=int(hit),
            onset=int(on),
            pos=int(y.sum()),
            realfpr=round(al[y == 0].mean(), 4),
        )
    )


def suite(tr, te, title, impute=False):
    out = []
    ytr = (lab[tr] > 0).astype(int).values
    yte = (lab[te] > 0).astype(int).values
    X = d[f]
    med = X.loc[tr].median()
    sc = StandardScaler().fit(X.loc[tr].fillna(med))
    A = sc.transform(X.loc[tr].fillna(med))
    B = np.clip(sc.transform(X.loc[te].fillna(med)), -10, 10)
    A = np.clip(A, -10, 10)
    ts = d.timestamp[te].reset_index(drop=True)
    P = "total_power_avg"
    ev("low node power (1 sensor)", -X.loc[te, P].fillna(-1 if impute else med[P]), yte, ts, out)
    ev("low power std (1 sensor)", -X.loc[te, "total_power_std"].fillna(0), yte, ts, out)
    if impute:
        ev(
            "telemetry missing flag",
            d.loc[te, "miss"].astype(int) + 1e-6 * np.random.default_rng(0).random(len(te)),
            yte,
            ts,
            out,
        )
    prev = lab.fillna(0).gt(0).shift(1).fillna(False).astype(int)
    ev("label persistence (oracle, t-1)", prev[te], yte, ts, out)
    n = ytr == 0
    p = PCA(20, random_state=0).fit(A[n])
    ev("PCA recon", ((B - p.inverse_transform(p.transform(B))) ** 2).mean(1), yte, ts, out)
    for sd in range(3):
        ev(
            f"IsolationForest s{sd}",
            -IsolationForest(n_estimators=200, random_state=sd, n_jobs=4).fit(A).score_samples(B),
            yte,
            ts,
            out,
        )
    if ytr.sum():
        for sd in range(3):
            r = RandomForestClassifier(
                n_estimators=200, min_samples_leaf=3, class_weight="balanced", n_jobs=4, random_state=sd
            ).fit(A, ytr)
            ev(f"RandomForest supervised s{sd}", r.predict_proba(B)[:, 1], yte, ts, out)
    print("\n##", title, "train", len(tr), "test", len(te))
    print(pd.DataFrame(out).to_string(index=False))
    return out


R = {}
ok = np.where(lab.notna() & ~d[f].isna().any(axis=1))[0]
c = int(len(ok) * 0.8)
R["chron_dropna"] = suite(ok[:c], ok[c:], "published protocol: dropna + chronological 80/20")
rng = np.random.default_rng(0)
q = rng.permutation(ok)
R["random_dropna"] = suite(np.sort(q[:c]), np.sort(q[c:]), "random split")
ok2 = np.where(lab.notna())[0]
c2 = int(len(ok2) * 0.8)
R["chron_keep"] = suite(ok2[:c2], ok2[c2:], "keep missing rows, chronological", True)
json.dump(R, open("work/pilotA.json", "w"), indent=1)
b = lab > 0
print(
    "positives dropped by dropna",
    (b & d[f].isna().any(axis=1)).sum(),
    b.sum(),
    "normals",
    ((lab == 0) & d[f].isna().any(axis=1)).sum(),
    (lab == 0).sum(),
)
e = episodes(d.timestamp, b.values)
print("episodes(6h)", e.max() + 1)
