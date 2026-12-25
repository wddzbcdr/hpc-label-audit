# A9: is the low-power score still useful once idleness is defined by jobs (scheduler job table), not by power?
import pandas as pd, numpy as np, glob, json
from sklearn.metrics import roc_auc_score as A

J = json.load(open("work/occ.json"))
t0, T = J["t0"], J["T"]
O = np.unpackbits(np.load("work/occ.npy"), axis=1)[:, :T].astype(bool)
S = np.load("work/shared.npy")
fl = O.mean(0)
z = np.r_[0, (fl < 0.01).astype(int), 0]
d = np.diff(z)
gap = np.zeros(T, bool)
G = []
for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
    if b - a >= 36 * 4:
        gap[max(0, a - 96) : b + 96] = 1
        G.append((str(pd.Timestamp((a + t0) * 900, unit="s")), round((b - a) / 96, 1)))
print("gaps (days)", G)
R = []
C = []
rng = np.random.default_rng(0)
tot = np.zeros((2, 2))
tsh = np.zeros((2, 2))
NF = np.load("work/nodefail.npy")
nfn = pd.DataFrame(NF, columns=["n", "a", "e", "j"])
nfl = []
ons = []
for p in sorted(glob.glob("work/red/rack_*.parquet")):
    D = pd.read_parquet(p, columns=["ts", "lab", "node", "pw"])
    D = D[D.lab.notna() & (D.node.astype(str) != "388")].sort_values(["node", "ts"])
    rn = [int(x) for x in D.node.astype(str).unique()]
    for n, x in D.groupby("node", observed=True):
        n = int(n)
        k = x.ts.values // 900 - t0
        y = x.lab.values > 0
        q = x.pw.values
        m = np.isnan(q)
        s = np.where(m, 1e9, -np.nan_to_num(q))
        c = np.arange(len(x)) >= int(len(x) * 0.8)
        g = ~gap[k]
        o = O[n, k]
        sh = np.isin(x.ts.values, S)
        v = g & ~m
        if v.sum() > 1000:
            u = rng.choice([r for r in rn if r != n] or [n])
            C.append((np.corrcoef(q[v], o[v])[0, 1], np.corrcoef(q[v], O[u, k][v])[0, 1]))
        np.add.at(tot, (y[g].astype(int), o[g].astype(int)), 1)
        w = g & ~sh
        np.add.at(tsh, (y[w].astype(int), o[w].astype(int)), 1)
        r = dict(node=n)
        for nm, w in (("test", c & g), ("full", g)):
            for vn, W in (("all", w), ("idle", w & (~o)), ("busy", w & (y | o))):
                Y = y[W]
                r[f"{nm}_{vn}"] = A(Y, s[W]) if 5 <= Y.sum() <= len(Y) - 50 else np.nan
            W = w & (~o) & ~sh
            Y = y[W]
            r[f"{nm}_idle_iso"] = A(Y, s[W]) if 5 <= Y.sum() <= len(Y) - 50 else np.nan
        R.append(r)
        tv = x.ts.values
        w = np.nonzero(y)[0]
        on = w[(np.diff(tv[w], prepend=0) > 21600) & (tv[w] - tv[0] > 21600)]  # same rule as nagons.py
        for i in on:
            if g[i] and not sh[i]:
                ons.append((n, int(x.ts.values[i]), bool(O[n, k[i] - 1]), bool(O[n, k[i]])))
        f = nfn[nfn.n == n]
        for e in np.unique(f.e.values // 900):
            i = np.searchsorted(k, e - t0)
            if i < len(k) and k[i] - (e - t0) <= 1:
                w = slice(max(0, i - 1), i + 5)
                nfl.append((n, int(e * 900), bool(y[w].any()), bool(y[i - 1]) if i else False, bool(sh[w].any())))
C = np.array(C)
R = pd.DataFrame(R)
out = dict(
    corr_own=float(np.nanmedian(C[:, 0])),
    corr_other=float(np.nanmedian(C[:, 1])),
    corr_better=float((C[:, 0] > C[:, 1]).mean()),
    gaps=G,
)
for c in R.columns[1:]:
    v = R[c].dropna().values
    b = np.median(rng.choice(v, (2000, len(v))), 1)
    out[c] = [float(np.median(v)), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975)), len(v)]
out["job_on_anom"], out["job_on_normal"] = float(tot[1, 1] / tot[1].sum()), float(tot[0, 1] / tot[0].sum())
out["job_on_anom_iso"] = float(tsh[1, 1] / tsh[1].sum())
o = pd.DataFrame(ons, columns=["n", "ts", "before", "at"])
o.to_parquet("work/iso_on.parquet")
out["iso_onsets"] = len(o)
out["iso_job_before"] = float(o.before.mean())
f = pd.DataFrame(nfl, columns=["n", "ts", "lab", "lab_before", "sh"])
out["nf_events"] = len(f)
out["nf_labelled_1h"] = float(f.lab.mean())
out["nf_shared"] = float(f.sh.mean())
out["nf_labelled_iso"] = float(f.lab[~f.sh].mean())
fk = {(a, b // 3600) for a, b in zip(f.n, f.ts)}
out["onset_with_nf_1h"] = float(np.mean([any((a, b // 3600 + z) in fk for z in (-1, 0, 1)) for a, b in zip(o.n, o.ts)]))
json.dump(out, open("results/jobidle.json", "w"), indent=1)
print(json.dumps(out, indent=0))
