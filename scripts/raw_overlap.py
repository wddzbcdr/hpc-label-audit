# SR18, exploratory: which isolated events of the raw-metric models follow a rise of the retired-page counters
import os, sys, json, glob

FD = os.environ.get("FOLD", "2")
sys.path.insert(0, "scripts")
from replay_core import *

D = "work/rep/raw" + ("" if FD == "1" else FD)
sl = lambda s: int(np.datetime64(s, "s").astype("i8")) // 900 - t0
V0, V1, E1 = [
    sl(x)
    for x in (("2022-03-27", "2022-05-01", "2022-09-01") if FD == "1" else ("2022-06-01", "2022-07-01", "2022-09-01"))
]
J = sl("2022-01-01")
S = Replay("main", follow=True)
Z = [np.load(f) for f in sorted(glob.glob(f"{D}/score_*.npz"))]
k = np.concatenate([z["n"].astype("i8") * T + z["t"] for z in Z])
P = np.concatenate([z["P"] for z in Z])
o = np.argsort(k)
k, P = k[o], P[o]
i = np.minimum(np.searchsorted(k, S.key), len(k) - 1)
hit = k[i] == S.key
u = (S.t >= V0) & (S.t < E1) & hit
va, te = u & (S.t < V1 - 9), u & (S.t >= V1)
LN = sorted(map(int, json.load(open("work/tarindex.json"))))
rises = {}
for q in ("sbe", "dbe"):
    for g in range(4):
        P_ = [np.load(f"work/rawm/22-{m:02d}/Gpu{g}_retired_pages_{q}.npz")["mx"] for m in range(2, 9)]
        a = np.concatenate(P_, 1)
        for r in np.flatnonzero(np.nanmax(a, 1) > np.nanmin(a, 1)):
            w = np.flatnonzero(np.isfinite(a[r]))
            for j in np.flatnonzero(np.diff(a[r][w]) > 0):
                rises.setdefault(LN[r], []).append(int(w[j + 1]) + sl("2022-02-01"))
shared = {(int(a), int(b)): bool(c) for a, b, c in S.el[:, :3]}
R = {}
names = [(s, m) for s in "ABRTC" for m in ("trees", "linear")]
for j, (s, m) in enumerate(names):
    v = np.full(len(S.key), np.nan, "f4")
    v[hit] = P[i[hit], j]
    for B in (5, 50):
        ix, d, e = S.run(te & (v > S.pick(v, va, B)[0]))
        H = [(int(S.n[a]), int(b)) for a, b, c in zip(ix, e, d) if c == 1]
        iso = [h for h in H if not shared[h]]
        R[f"{s}_{m}_{B}"] = dict(
            timely=len(H),
            isolated=len(iso),
            after_page=sum(any(0 < b - t <= 12 for t in rises.get(n, [])) for n, b in iso),
            isolated_slots=len({b for _, b in iso}),
            isolated_top_day=max(collections.Counter((b + t0) // 96 for _, b in iso).values(), default=0),
        )
L = [(int(n), int(b)) for n, b, s in S.el[:, :3] if V1 <= b - S.lo - 1 < E1 and not s]
R["events_after_page"] = sum(any(0 < b - t <= 12 for t in rises.get(n, [])) for n, b in L)
json.dump(R, open(f"work/rep/v3/raw_overlap{FD}.json", "w"), indent=1)
print({a: b for a, b in R.items() if not isinstance(b, dict) or b["isolated"]})
