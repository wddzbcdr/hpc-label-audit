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

bad = np.zeros((len(N), T), bool)
use = 0
for n, e, x in zip(fi, fe, nxt):
    if x <= 7 * 1440:
        bad[n, e + 1 : e + 1 + max(1, int(x // 5))] = 1
        use += 1
sv = 0
sec = ex[(ex.state != "NODE_FAIL")]
gs = {n: (g.sa.values, g.se.values) for n, g in sec.groupby("node")}
for n, e in zip(fi, fe):
    a, b = gs.get(N[n], (np.array([]),) * 2)
    q = le[(N[n], e)]
    sv += bool(((a < q - 60) & (b > q + 300)).any())
W = bad & busy
fj = ex[ex.state == "NODE_FAIL"]
c2 = np.zeros((len(N), T + 1), "i4")
nj2 = fj.node.map(ix).values
np.add.at(c2, (nj2, fj.a.clip(0, T).values), 1)
np.add.at(c2, (nj2, (fj.e + 1).clip(0, T).values), -1)
fb = np.cumsum(c2, 1)[:, :T] > 0
ALL = bad & life
normal = life & ~ALL
if 1:
    bad = bad & ~busy
bad &= life
idle = normal & ~busy
pn = []
pi = []
ph = []
for n in range(len(N)):
    y = bad[n]
    if y.sum() < 6:
        continue
    a = score[n][y]
    for L, g in ((pn, normal[n]), (pi, idle[n])):
        L.append(auc(np.r_[np.ones(len(a)), np.zeros(g.sum())], np.r_[a, score[n][g]]) if g.sum() >= 50 else np.nan)
rng = np.random.default_rng(0)


def md(v):
    v = np.array(v)
    v = v[~np.isnan(v)]
    b = np.median(rng.choice(v, (2000, len(v))), 1)
    return [float(np.median(v)), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975)), len(v)]


O = dict(
    other_job_survived=sv / len(fe),
    busy_with_failing_job=float((W & fb).sum() / W.sum()),
    events_used=use,
    bad_share=float(bad.sum() / life.sum()),
    bad_busy=float(busy[bad].mean()),
    miss_bad=float((score[bad] == 1e3).mean()),
    miss_normal=float((score[normal] == 1e3).mean()),
    all=md(pn),
    idle_only=md(pi),
    idle_normal=float(idle.sum() / normal.sum()),
)
sh = bad.sum(0) / life.sum(0).clip(1)
O["bad_in_shared"] = float((bad & (sh >= 0.1)).sum() / bad.sum())
O["shared_time"] = float((sh >= 0.1).mean())
json.dump(O, open("results/lisa_state.json", "w"), indent=1)
print(json.dumps(O, indent=1))
