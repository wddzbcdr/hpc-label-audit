# Graph model with a real clock in the alert replay, next to sets A, B, C and random alerts: same racks, slots, limit period (27 Mar to 30 Apr 2022) and test block (May to August 2022)
# Arguments: none = all racks; 17 = every third rack; s1 or s2 = another random seed (graafe_t3.py)
import sys

MODE = sys.argv[1] if len(sys.argv) > 1 else ""
ALL = MODE != "17"
DIR = "gscore" + ("_" + MODE if MODE[:1] == "s" else "")
sys.path.insert(0, "scripts")
from replay_core import *

S0 = Replay("main", follow=True)
n, t, P, b, key, lo, hi = S0.n, S0.t, S0.P, S0.b, S0.key, S0.lo, S0.hi
ELIG = {(int(a), int(k)): bool(s) for a, k, s in S0.el[:, :3]}
G = {}
for f in [g for g in glob.glob(f"work/{DIR}/*.npz") if ALL or int(g.split("/")[-1][:-4]) % 3 == 0]:
    z = np.load(f)
    for j, a in enumerate(z["nodes"]):
        G[int(a)] = (int(z["k0"]), z["time"][:, j], z["noval" if "noval" in z else "time"][:, j])
R = dict(
    racks=len([g for g in glob.glob(f"work/{DIR}/*.npz") if ALL or int(g.split("/")[-1][:-4]) % 3 == 0]), nodes=len(G)
)
k0 = next(iter(G.values()))[0]
u = np.isin(n, list(G)) & (t >= k0) & np.isin(b, (156, 157))
g = np.full((len(t), 2), np.nan, "f4")
for a in G:
    i = np.flatnonzero(u & (n == a))
    q = t[i] - k0
    g[i, 0] = G[a][1][q]
    g[i, 1] = G[a][2][q]
va = u & (b == 156)
te = u & (b == 157)
SC = {
    "A": (P[:, 3], P[:, 0]),
    "B": (P[:, 4], P[:, 1]),
    "C": (P[:, 5], P[:, 2]),
    "graph": (g[:, 0], g[:, 0]),
    "graph_noval": (g[:, 1], g[:, 1]),
}
ok = np.isfinite(g).all(1) & np.isfinite(SC["A"][0] * 0 + 1)
va &= (t <= S0.end[156] - 9) & np.isfinite(g).all(1) & np.isfinite(P[:, 3:6]).all(1)
te &= np.isfinite(g).all(1) & np.isfinite(P[:, :3]).all(1)
ks = np.sort(key[te])
seen = lambda c: bool((ks[np.minimum(np.searchsorted(ks, c), len(ks) - 1)] == c).any())
el = [
    (a, k, s)
    for (a, k), s in ELIG.items()
    if a in G and BLK[k - lo - 1] == 157 and seen(a * T + np.arange(k - 1 - hi, k - lo))
]
R.update(val_nd=float(va.sum() / 96), nd=float(te.sum() / 96), events=len(el), shared=int(sum(s for *_, s in el)))
rng = np.random.default_rng(0)
ek = np.array(sorted(a * T + k for a, k, _ in el))
kk = key[te]
j = np.searchsorted(ek, kk + 1 + lo)
pool = np.where((j < len(ek)) & (ek[np.minimum(j, len(ek) - 1)] <= kk + 1 + hi), j, -1)
wk_ = np.unique(WK[t[te]])
for nm, (sv, s) in SC.items():
    for B in (5, 10, 50):
        th, _, _ = S0.pick(sv, va, B)
        ix, d, e = S0.run(te & (s > th))
        A_ = [(n[i], t[i], KIND[x], int(y)) for i, x, y in zip(ix, d, e)]
        kd = collections.Counter(x[2] for x in A_)
        hit = kd["timely"]
        hd = collections.Counter(str(np.datetime64(int((x[3] + t0) * 900), "s"))[:10] for x in A_ if x[2] == "timely")
        wide = sum(bool(sh[x[3]]) for x in A_ if x[2] == "timely")
        ti = np.flatnonzero(te)
        ch = [S0.random(ti, len(A_), rng)[0] for _ in range(1000)]
        R[f"{nm}_{B}"] = dict(
            alerts=len(A_),
            timely=hit,
            days=len(hd),
            top_day=max(hd.values(), default=0),
            machine_wide=wide,
            late=kd["late"],
            false1000=round((kd["late"] + kd["unmatched"]) / R["nd"] * 1000, 1),
            recall=round(hit / max(len(el), 1), 4),
            chance=float(np.mean(ch)),
            chance95=[float(v) for v in np.quantile(ch, [0.025, 0.975])],
        )
json.dump(R, open("work/rep/v3/replay_g%s.json" % ("_" + MODE if MODE else ""), "w"), indent=1)
print(json.dumps(R))
