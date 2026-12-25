# Second machine: does the untrained rule (low power, missing telemetry last) find the scheduler's NODE_FAIL?
import pandas as pd, numpy as np, glob, json, re, sys
from sklearn.metrics import roc_auc_score as auc

OUT = "results/lisa.json"
J = pd.concat(
    [pd.read_parquet(f) for f in glob.glob("work/lisa/s/slurm_table_cleaned.parquet/part-*")], ignore_index=True
)
P = pd.concat(
    [
        pd.read_parquet(f).astype(dict(p="f4", load="f4")).drop(columns="load")
        for f in glob.glob("work/lisa/p/*.parquet")
    ],
    ignore_index=True,
)


def expand(s):
    o = []
    for q in re.findall(r"[^,\[]+(?:\[[^\]]*\])?", s):
        m = re.match(r"(.*)\[(.*)\]$", q.strip())
        if not m:
            o.append(q.strip())
            continue
        for r in m[2].split(","):
            a, _, b = r.partition("-")
            o += [m[1] + str(k).zfill(len(a)) for k in range(int(a), int(b or a) + 1)]
    return o


J = J[J.node.notna() & (J.end_date > "2022-06-30 18")].copy()
J["node"] = J.node.map(expand)
J = J.explode("node")
P["node"] = P.node.astype("category")
P = P[P.b < "2022-11-01"].copy()
P["node"] = P.node.astype(str) if len(P) < 1 else P.node
P["t"] = P.b.astype("datetime64[s]").astype("int64") // 300
t0 = int(P.t.min())
N = sorted(P.node.unique())
ix = {n: i for i, n in enumerate(N)}
T = int(P.t.max()) - t0 + 1
i = P.node.map(ix).astype(int).values
t = P.t.values - t0


def grid(v, ty="f4"):
    g = np.full((len(N), T), np.nan, ty)
    g[i, t] = v
    return g


pw = grid(np.where(P.pn > 0, P.p / P.pn.clip(lower=1), np.nan))
up = grid(P.up / P.n)
bt = grid(P.boot.values, "f8")
seen = ~np.isnan(up)
first = seen.argmax(1)
last = T - 1 - seen[:, ::-1].argmax(1)
ar = np.arange(T)
life = (ar >= first[:, None]) & (ar <= last[:, None])
miss = life & (~seen | (up < 0.5) | np.isnan(pw))
gap = (miss.sum(0) / life.sum(0)) > 0.5
G0 = gap.sum() / 12
life &= ~gap
miss &= ~gap
med = np.nanmedian(pw, 1, keepdims=True)
score = np.where(miss | ~life, 1e3, -pw / med)
ts = lambda s: pd.to_datetime(s).astype("datetime64[s]").astype("int64").values // 300 - t0
J["a"], J["e"] = ts(J.start_date), ts(J.end_date)
un = J[~J.node.isin(ix)]
print(un.node.str.extract(r"^(r\d+|[a-z]+)")[0].value_counts().head(12).to_dict(), un.state.value_counts().to_dict())
ex = J[J.node.isin(ix)]
ni = ex.node.map(ix).values
b = np.zeros((len(N), T + 1), "i4")
np.add.at(b, (ni, ex.a.clip(0, T).values), 1)
np.add.at(b, (ni, (ex.e + 1).clip(0, T).values), -1)
busy = np.cumsum(b, 1)[:, :T] > 0
f = ex[(ex.state == "NODE_FAIL") & (ex.numnodes == 1)].groupby(["node", "e"]).size().reset_index()
f = f[(f.e >= 0) & (f.e < T)].sort_values(["node", "e"])
# one event per node and hour: requeued jobs fail again on the same node
f = f[~((f.node == f.node.shift()) & (f.e - f.e.shift() <= 12))]
fi = f.node.map(ix).values
fe = f.e.values
v = life[fi, fe]
fi, fe = fi[v], fe[v]
shared = np.array([len(set(fi[abs(fe - x) <= 3])) for x in fe]) >= 0.1 * len(N)
R = dict(
    fleet_gap_hours=float(G0),
    files=len(glob.glob("work/lisa/p/*.parquet")),
    nodes=len(N),
    days=round(T / 288, 1),
    missing=float(miss.sum() / life.sum()),
    events=len(fe),
    shared=int(shared.sum()),
    fail_nodes=len(set(fi)),
    busy=float(busy[life].mean()),
    jobs_unmatched=float(len(un) / len(J)),
)
# first job that starts strictly after the failure (in seconds) and does not itself end in NODE_FAIL
ex = ex.assign(
    sa=pd.to_datetime(ex.start_date).astype("datetime64[s]").astype("int64"),
    se=pd.to_datetime(ex.end_date).astype("datetime64[s]").astype("int64"),
)
gd = ex[(ex.state != "NODE_FAIL") & (ex.se - ex.sa >= 60)]
starts = {n: np.sort(g.sa.values) for n, g in gd.groupby("node")}
le = ex[ex.state == "NODE_FAIL"].groupby(["node", "e"]).se.max()


def nj(n, e):
    s = le[(N[n], e)]
    a = starts.get(N[n], np.array([]))
    k = np.searchsorted(a, s, "right")
    return (a[k] - s) / 60 if k < len(a) else np.inf


nxt = np.array([nj(n, e) for n, e in zip(fi, fe)], float)


def reb(n, e):
    a = bt[n, max(0, e - 6) : e + 1]
    c = bt[n, e + 1 : e + 289]
    a = a[~np.isnan(a)]
    c = c[~np.isnan(c)]
    return np.nan if not len(a) or not len(c) else float(c.max() - a.max() > 15000)


rb = np.array([reb(n, e) for n, e in zip(fi, fe)])
rng = np.random.default_rng(0)
r, c = np.nonzero(life)
k = rng.choice(len(r), 200000, False)
r, c = r[k], c[k]
isf = np.zeros((len(N), T), bool)
for x, y in zip(fi, fe):
    isf[x, max(0, y - 288) : y + 289] = 1
ok = ~isf[r, c]
bg = score[r[ok], c[ok]]
bb = busy[r[ok], c[ok]]
R["rule_miss_normal"] = float((bg == 1e3).mean())
th = np.quantile(bg, 0.99)
for nm, m in (("shared", shared), ("isolated", ~shared), ("all", shared | True)):
    R[nm + "_next_job_min"] = (
        [float(x) for x in np.quantile(np.minimum(nxt[m], 1e6), (0.25, 0.5, 0.75))] if m.any() else None
    )
    R[nm + "_next_1h"] = float((nxt[m] <= 60).mean())
    R[nm + "_next_24h"] = float((nxt[m] <= 1440).mean())
    R[nm + "_reboot24h"] = [float(np.nanmean(rb[m])), int((~np.isnan(rb[m])).sum())]
    for lag in (-72, -12, -3, 1, 3, 12, 72):
        q = fe[m] + lag
        v = (q >= 0) & (q < T)
        v[v] &= life[fi[m][v], q[v]]
        if v.sum() < 8:
            continue
        s = score[fi[m][v], q[v]]
        g = fi[m][v]
        h = bg if lag > 0 else bg[bb]
        au = lambda s: auc(np.r_[np.ones(len(s)), np.zeros(len(h))], np.r_[s, h])
        u = np.unique(g)
        w = {x: s[g == x] for x in u}
        B = [au(np.concatenate([w[x] for x in rng.choice(u, len(u))])) for _ in range(60)]
        R[f"{nm}_{lag * 5}min"] = dict(
            auc=round(au(s), 3),
            ci=[round(float(x), 3) for x in np.quantile(B, (0.025, 0.975))],
            n=int(v.sum()),
            missing=round(float((s == 1e3).mean()), 3),
            rec1=round(float((s > th).mean()), 3),
        )
idle = (~busy & life).sum(0) / life.sum(0)
R["median_idle_share"] = float(np.median(idle))
lo = np.where(life & ~miss, pw < 1.15 * np.nanpercentile(pw, 5, 1, keepdims=True), False)
li = lo.sum(0) / (life & ~miss).sum(0)
dn = miss.sum(0) / life.sum(0)


def win(w, mn):
    d = np.diff(np.r_[0, w.astype(int), 0])
    return [(x, y) for x, y in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]) if y - x >= mn]


fm = lambda x: str(pd.Timestamp(int(x + t0) * 300, unit="s"))[:16]
R["nojob90_windows"] = [
    (
        fm(x),
        round((y - x) / 12, 1),
        round(float(li[x:y].mean()), 2),
        round(float(dn[x:y].mean()), 2),
        int(((fe >= x - 12) & (fe <= y + 12)).sum()),
    )
    for x, y in win(idle > 0.9, 12)
]
json.dump(R, open(OUT, "w"), indent=1)
for k, v in R.items():
    print(k, v)
q = (
    pd.DataFrame(dict(d=[fm(x)[:10] for x in fe], n=fi, s=shared, nx=nxt <= 60, n24=nxt <= 1440, rb=rb))
    .groupby("d")
    .agg(
        ev=("n", "size"),
        nodes=("n", "nunique"),
        sh=("s", "sum"),
        nx=("nx", "mean"),
        n24=("n24", "mean"),
        rb=("rb", "mean"),
    )
)
R["top3_days"] = float(q.ev.sort_values(ascending=False)[:3].sum() / q.ev.sum())
R["fail_days"] = len(q)
R["shared_groups"] = len(np.unique(fe[shared] // 12)) if shared.any() else 0
json.dump(R, open(OUT, "w"), indent=1)
print(R["top3_days"], R["fail_days"])
print(q[q.ev >= 4].round(2).to_string())
