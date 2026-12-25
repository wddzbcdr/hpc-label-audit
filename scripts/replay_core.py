# Alert replay, shared by all versions: loading, events, the replay rules, the threshold rule and the random baseline.
# Eligibility (follow=True, plan SR4): only what is known at the slot counts. An alert whose window holds a missing label and no event is undetermined (kind 4), not false.
# Rules: 60 min of silence per node after an alert; each alert claims one event, each event counts once.
import sys, glob, json, collections

sys.path.insert(0, "scripts")
from replay_lib import *
from numba import njit

KIND = np.array(["unmatched", "timely", "repeat", "late", "open"])
WIN = {"main": (2, 6), "short": (1, 5), "long": (4, 8)}
BUD = (1, 5, 10, 50)
FOLDS = range(153, 159)


@njit(cache=True)
def _run(N, X, O, es, ee, ek, lo, hi):
    m = len(N)
    keep = np.zeros(m, np.bool_)
    kd = np.zeros(m, np.int8)
    ev = np.full(m, -1, np.int64)
    cl = np.zeros(len(ek), np.bool_)
    pn = -1
    last = -99
    for i in range(m):
        a = N[i]
        x = X[i]
        if a != pn:
            pn = a
            last = -99
        if x - last < 4:
            continue
        last = x
        keep[i] = True
        if O[i]:
            kd[i] = 4
        for j in range(es[a], ee[a]):
            L = ek[j] - x - 1
            if L >= lo and L <= hi:
                if cl[j]:
                    kd[i] = 2
                else:
                    cl[j] = True
                    kd[i] = 1
                ev[i] = ek[j]
                break
            if L >= 0 and L < lo:
                kd[i] = 3
                ev[i] = ek[j]
                break
    return keep, kd, ev


class Replay:
    def __init__(s, win, src="s3", ref=0, follow=False, strict=False, holes=None):
        s.win = win
        s.lo, s.hi = WIN[win]
        Z = [np.load(f) for f in sorted(glob.glob(f"work/rep/{src}/{win}_*.npz"))]
        n = np.concatenate([z["n"] for z in Z]).astype("i8")
        t = np.concatenate([z["t"] for z in Z]).astype("i8")
        P = np.concatenate([z["P"] for z in Z])
        op = np.zeros(len(n), bool)
        s.strict = strict
        s.follow = follow
        if follow:
            F = [np.load(f) for f in sorted(glob.glob(f"work/rep/{'fu' if src == 's3' else 'fux'}/*.npz"))]
            w = ("main", "short", "long").index(win)
            un = np.concatenate([z["n"] for z in F]).astype("i8")
            ut = np.concatenate([z["t"] for z in F]).astype("i8")
            uo = []
            s.ob = {}
            for z in F:
                ob = np.unpackbits(z["ob"], axis=1)[:, :T].astype(bool)
                bd = np.unpackbits(z["bad"], axis=1)[:, :T].astype(bool)
                for a, x, y in zip(z["nodes"], ob, bd):
                    s.ob[int(a)] = (x, y)
                ix = {int(a): i for i, a in enumerate(z["nodes"])}
                c = np.cumsum(np.pad(ob, ((0, 0), (1, 0))), 1, dtype="i4")
                r = np.array([ix[int(a)] for a in z["n"]], int)
                tz = z["t"].astype("i8")
                uo.append(c[r, np.minimum(tz + 2 + s.hi, T)] - c[r, np.minimum(tz + 1, T)] != s.hi + 1)
            n = np.concatenate([n, un])
            t = np.concatenate([t, ut])
            P = np.concatenate([P, np.concatenate([z["P"][:, w] for z in F])])
            op = np.concatenate([op, *uo])
        o = np.argsort(n * T + t, kind="stable")
        s.n, s.t, s.P, s.op = n[o], t[o], P[o], op[o]
        s.b = BLK[s.t]
        s.key = s.n * T + s.t
        E = np.concatenate([np.load(f)["E"] for f in sorted(glob.glob("work/rep/s1/*.npz"))]).astype("i8")
        E = np.concatenate([E[:, :3], s.hole(holes)]) if holes else E[:, :3]
        E = E[np.lexsort((E[:, 1], E[:, 0]))]
        s.E = E
        A = np.arange(int(max(E[:, 0].max(), n.max())) + 1)
        s.es = np.searchsorted(E[:, 0], A, "left")
        s.ee = np.searchsorted(E[:, 0], A, "right")
        s.ek = E[:, 1].copy()
        s.end = {q: np.flatnonzero(BLK == q)[-1] for q in np.unique(BLK)}
        s.ref = ref
        q = E[E[:, 1] > 8]
        s.el = q[s.can(q[:, 0], q[:, 1])]

    def hole(
        s, how
    ):  # outages that begin behind up to 8 missing labels, seen from a scorable slot; start = first missing ('first') or first labelled anomalous slot ('last')
        R = []
        for a, (x, y) in s.ob.items():
            i = np.flatnonzero(x)
            d = np.diff(i)
            j = np.flatnonzero((d > 1) & (d <= 9) & y[i[1:]])
            k = i[j]
            c = a * T + k
            z = s.key[np.minimum(np.searchsorted(s.key, c), len(s.key) - 1)] == c
            p = (k + 1 if how == "first" else i[j + 1])[z]
            R.append(np.stack([np.full(len(p), a), p, sh[p]], 1))
        return np.concatenate(R).astype("i8")

    def can(s, a, k):  # event has a scorable slot in its lead window
        l = np.searchsorted(s.key, a * T + k - 1 - s.hi, "left")
        return np.searchsorted(s.key, a * T + k - 1 - s.lo, "right") > l

    def run(s, m):  # m: mask of slots above the threshold
        i = np.flatnonzero(m)
        k, d, e = _run(s.n[i], s.t[i], s.op[i], s.es, s.ee, s.ek, s.lo, s.hi)
        return i[k], d[k], e[k]

    def false(s, m):
        d = s.run(m)[1]
        return int(((d == 0) | (d == 3) | (s.strict & (d == 4))).sum())

    def fidx(s, i):
        k, d, e = _run(s.n[i], s.t[i], s.op[i], s.es, s.ee, s.ek, s.lo, s.hi)
        d = d[k]
        return int(((d == 0) | (d == 3) | (s.strict & (d == 4))).sum())

    def val(s, q, sv):
        return (
            (s.b == q - 1) & np.isfinite(sv) & (s.t <= s.end[q - 1] - 9)
        )  # outcome window and follow-up end inside the validation block

    def pick(s, sv, v, B, n=400):  # lowest of n fixed candidate thresholds that keeps false alerts within the target
        A = B * v.sum() / 96 / 1000
        i = np.flatnonzero(v)
        z = sv[i]
        mx = int(min(len(z) - 1, max(A * 60, 2)))
        o = np.sort(np.partition(z, len(z) - mx - 1)[len(z) - mx - 1 :])[::-1]
        R = np.unique(np.round(np.geomspace(1, mx, n)).astype(int))
        c = z > o[mx]
        i = i[c]
        z = z[c]
        f = np.array([s.fidx(i[z > o[r]]) for r in R])
        g = np.flatnonzero(f <= A)
        if not len(g):
            return float(o[0]), 0, dict(ranks=len(R), nonmono=int((np.diff(f) < 0).sum()))
        return (
            float(o[R[g[-1]]]),
            int(f[g[-1]]),
            dict(
                ranks=len(R),
                nonmono=int((np.diff(f) < 0).sum()),
                first_break=int(R[np.flatnonzero(f > A)[0]]) if (f > A).any() else -1,
                rank=int(R[g[-1]]),
            ),
        )

    def random(s, i, m, rng):  # random scores, same rules, about m alerts: number of events caught in time
        o = rng.choice(len(i), min(len(i), int(m * 1.5) + 20), False)
        c = min(m, len(o))
        for _ in range(6):
            j = np.sort(i[o[:c]])
            k, d, e = _run(s.n[j], s.t[j], s.op[j], s.es, s.ee, s.ek, s.lo, s.hi)
            g = m - int(k.sum())
            if g == 0 or c >= len(o) and g > 0:
                break
            c = max(0, min(len(o), c + g))
        return int((d[k] == 1).sum()), int(k.sum())
