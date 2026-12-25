# SR20: a rule without training. Alert when the number of retired memory pages of any GPU rises; same replay rules as the main replay.
import sys, json, os, calendar

sys.path.insert(0, "scripts")
import replay_core
from replay_core import *

# usage: counter_rule.py [short|long]   other lead windows: 15 to 75 or 60 to 120 minutes
W = sys.argv[1] if len(sys.argv) > 1 else "main"
replay_core.WIN["main"] = {"main": (2, 6), "short": (1, 5), "long": (4, 8)}[W]

LN = sorted(map(int, json.load(open("work/tarindex.json"))))
MONTHS = ["22-%02d" % m for m in range(2, 10)]
slot = lambda s: int(np.datetime64(s, "s").astype("i8")) // 900 - t0
J = slot("2022-02-01")
S = Replay("main", follow=True)


def rises_of(names, change=False):
    """Slots of each node in which one of the counters differs from its last reading (a rise, or any change)."""
    up = None
    for k in names:
        for g in range(4):
            P = []
            for m in MONTHS:
                f = f"work/rawm/{m}/Gpu{g}_{k}.npz"
                ns = calendar.monthrange(2000 + int(m[:2]), int(m[3:]))[1] * 96
                P.append(np.load(f)["mx"].astype("f4") if os.path.exists(f) else np.full((len(LN), ns), np.nan, "f4"))
            a = np.concatenate(P, 1)
            fin = np.isfinite(a)
            last = np.maximum.accumulate(np.where(fin, np.arange(a.shape[1]), -1), 1)
            prev = np.concatenate([np.full((len(a), 1), -1), last[:, :-1]], 1)
            old = np.take_along_axis(a, np.maximum(prev, 0), 1)
            x = fin & (prev >= 0) & ((a != old) if change else (a > old))
            up = x if up is None else up | x
    return up


COUNTERS = {
    "pages": rises_of(("retired_pages_sbe", "retired_pages_dbe")),
    "corrected": rises_of(("ecc_sbe_volatile_total",)),
    "xid": rises_of(("xid_errors",), change=True),
}
row = {n: i for i, n in enumerate(LN)}
use = np.isin(LN, np.unique(S.n))
R = {}
sr = np.array([row[int(n)] for n in np.unique(S.n)])
pos = np.full(2000, -1)
pos[np.unique(S.n).astype(int)] = sr
for name, counter, a, b in (
    ("march_august", "pages", "2022-03-01", "2022-09-01"),
    ("september", "pages", "2022-09-01", "2022-10-01"),
    ("corrected_march_august", "corrected", "2022-03-01", "2022-09-01"),
    ("xid_march_august", "xid", "2022-03-01", "2022-09-01"),
):
    up = COUNTERS[counter]
    A, B = slot(a), slot(b)
    q = (S.t >= A) & (S.t < B)
    m = np.zeros(len(S.t), bool)
    i = np.flatnonzero(q)
    m[i] = up[pos[S.n[i].astype(int)], S.t[i] - J]
    ix, d, e = S.run(m)
    el = S.el[(S.el[:, 1] - S.lo - 1 >= A) & (S.el[:, 1] < B)]
    sh = {(int(n), int(t)): bool(s) for n, t, s in el[:, :3]}
    rises = [(LN[r], int(t) + J) for r, t in zip(*np.nonzero(up & use[:, None])) if A <= t + J < B]
    off = []
    for n, t in rises:
        z = S.el[S.el[:, 0] == n, 1] - t
        z = z[z > 0]
        off.append(int(z.min()) * 15 if len(z) else None)
    nd = q.sum() / 96
    R[name] = dict(
        node_days=float(nd),
        events=len(el),
        isolated=int(sum(not v for v in sh.values())),
        rises=len(rises),
        minutes_to_event=off if len(off) < 50 else None,
        alerts=len(ix),
        timely=int((d == 1).sum()),
        timely_isolated=int(sum(not sh.get((int(S.n[p]), int(t)), True) for p, t, c in zip(ix, e, d) if c == 1)),
        outcomes={str(c): int((d == c).sum()) for c in np.unique(d)},
        false=int(np.isin(d, (0, 3)).sum()),
        false_rate=float(np.isin(d, (0, 3)).sum() / nd * 1000),
        followed_two_hours=int(sum(o is not None and o <= 120 for o in off)),
    )
    print(name, R[name], flush=True)
json.dump(R, open("work/rep/v3/counter_rule" + ("" if W == "main" else "_" + W) + ".json", "w"), indent=1)
