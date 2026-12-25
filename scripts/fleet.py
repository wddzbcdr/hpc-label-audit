import pandas as pd, numpy as np, glob, json, sys
from sklearn.metrics import roc_auc_score as A
from scipy.stats import binomtest

rng = np.random.default_rng(0)
r = pd.concat([pd.read_json(p) for p in glob.glob("work/red/rack_*.json")], ignore_index=True)
r["node"] = r.node.astype(str)
r = r[r.node != "388"]
O = {}
print(
    "racks",
    r.rack.nunique(),
    "nodes",
    len(r),
    "with test anomalies",
    r.power_auc.notna().sum() if "power_auc" in r else 0,
)
print(
    "anomaly rate %.4f; missing telemetry: anomalous %.3f vs normal %.3f"
    % (r.npos.sum() / r.nlab.sum(), r.pos_miss.sum() / r.npos.sum(), r.neg_miss.sum() / (r.nlab - r.npos).sum())
)


def ci(x):
    x = x.dropna().values
    b = [np.median(rng.choice(x, len(x))) for _ in range(2000)]
    return "%.3f [%.3f,%.3f] n=%d" % (np.median(x), *np.quantile(b, [0.025, 0.975]), len(x))


for k in ["power", "pca", "zmean", "rf"]:
    if k + "_auc" in r:
        q = r[r[k + "_auc"].notna()]
        print(
            k,
            "median node AUC",
            ci(q[k + "_auc"]),
            "share<0.5 %.2f" % (q[k + "_auc"] < 0.5).mean(),
            "| ep recall@1%%FPR %.3f onset %.3f (episodes %d)"
            % (q[k + "_hit"].sum() / q.ep_test.sum(), q[k + "_on"].sum() / q.ep_test.sum(), q.ep_test.sum()),
        )
print("idle share: anomalous", ci(r.idle_pos), " normal", ci(r.idle_neg))
print("power AUC all", ci(r.pw_auc_all), " idle-matched", ci(r.pw_auc_idle))
D = pd.concat([pd.read_parquet(p) for p in glob.glob("work/red/rack_*.parquet")], ignore_index=True)
D["node"] = D.node.astype(str)
D = D[(D.node != "388") & D.lab.notna()]
D["bad"] = D.lab > 0
g = D.groupby("ts").bad.agg(["mean", "sum", "size"])
g = g[g["size"] >= 0.5 * g["size"].max()]
fr = D.ts.map(g["mean"])
for th in (0.05, 0.1, 0.2, 0.5):
    print(
        "anomalous samples in slots with >=%d%% nodes flagged: %.3f (slots %.4f of time)"
        % (th * 100, (fr[D.bad] >= th).mean(), (g["mean"] >= th).mean())
    )
dt = pd.to_datetime(g.index, unit="s", utc=True).tz_convert("Europe/Rome")
days = pd.Series(g["mean"].values >= 0.1, index=dt).groupby(dt.date).any()
wd = pd.Series([d.weekday() for d in days[days].index])
print(
    "fleet-event days",
    len(wd),
    "weekday counts Mon..Sun",
    np.bincount(wd, minlength=7).tolist(),
    "Tue p=%.2g" % binomtest(int((wd == 1).sum()), len(wd), 1 / 7, alternative="greater").pvalue,
)
print([str(d) for d in days[days].index])
# start-days only (collapse runs of consecutive event days)
ed = list(days[days].index)
st = [d for i, d in enumerate(ed) if i == 0 or (d - ed[i - 1]).days > 1]
w = [d.weekday() for d in st]
print(
    "event starts",
    len(st),
    np.bincount(w, minlength=7).tolist(),
    "Tue p=%.2g" % binomtest(w.count(1), len(w), 1 / 7, alternative="greater").pvalue,
)
# pooled + excluding fleet slots
fl = set(g.index[g["mean"] >= 0.1])
P = []
for p in glob.glob("work/red/*.npz"):
    z = np.load(p)
    n = p.split("/")[-1][:-4]
    if n == "388":
        continue
    d = pd.DataFrame({k: z[k] for k in z.files})
    d["node"] = n
    d["fl"] = d.ts.isin(fl)
    P.append(d)
P = pd.concat(P)
P["power"] = -P.pw
P = P.rename(columns={"zm": "zmean"})


def norm(x, k):
    return x.groupby("node")[k].rank(pct=True)


for nm, x in (("all test", P), ("without fleet-wide slots", P[~P.fl])):
    for k in ("power", "pca", "zmean", "rf"):
        if k in x:
            q = x[x[k].notna()]
            if 0 < q.y.sum() < len(q):
                per = [A(a.y, a[k]) for _, a in q.groupby("node") if 0 < a.y.sum() < len(a)]
                print(
                    nm,
                    k,
                    "pooled AUC %.3f; pooled within-node rank AUC %.3f; median node AUC %.3f (n=%d, pos=%d)"
                    % (A(q.y, q[k]), A(q.y, norm(q, k)), np.median(per), len(per), q.y.sum()),
                )
