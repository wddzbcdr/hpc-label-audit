# SR18: models with the finer raw metrics. raw_model.py rows RACK... | train SET MODEL | score RACK... | replay. FOLD=2 selects the second fold (train to May, threshold in June, test July and August)
import sys, os, json, glob, pickle, time

sys.path.insert(0, "scripts")
from trend1 import *
import raw_feats as RF
from alt_models import make
from sklearn.ensemble import HistGradientBoostingClassifier as H

FD = os.environ.get("FOLD", "1")
D = "work/rep/raw" + ("" if FD == "1" else FD)
os.makedirs(D, exist_ok=True)
sl = lambda s: int(np.datetime64(s, "s").astype("i8")) // 900 - t0
J1, V0, V1, E1 = [
    sl(x)
    for x in (
        ("2022-01-01", "2022-03-27", "2022-05-01", "2022-09-01")
        if FD == "1"
        else ("2022-01-01", "2022-06-01", "2022-07-01", "2022-09-01")
    )
]
LN = sorted(map(int, json.load(open("work/tarindex.json"))))
POS = {n: i for i, n in enumerate(LN)}
SETS = dict(A=("A",), B=("B",), R=("R",), T=("B", "D", "R"), C=("A", "B", "D", "R"))
MOD = ("trees", "linear")


def rack(r):
    L = [(n, raw) for n, raw in nodes(r) if n in POS]
    G = RF.grid([POS[n] for n, _ in L])
    for i, (n, raw) in enumerate(L):
        yield n, i, G, raw


def parts(X, o, bad, w, G, i):
    A, B = feats(X, o, bad, w)
    return dict(A=A, B=B, D=trend(X, w), R=RF.feats(G, i, w - J1))


mode = sys.argv[1]
if (
    mode == "rows"
):  # training rows for both folds: every slot with an event 30 to 90 minutes ahead, and 5% of the slots without one in the next two hours
    for r in sys.argv[2:]:
        DO = [
            (d, v)
            for d, v in (("work/rep/raw", sl("2022-03-27")), ("work/rep/raw2", sl("2022-06-01")))
            if not os.path.exists(f"{d}/rows_{r}.npz")
        ]
        if not DO:
            continue
        O = [[] for _ in DO]
        gs = [np.random.default_rng(100 + int(r)) for _ in DO]
        for n, i, G, raw in rack(r):
            X, y, o, bad, ev, el, fo = load(n, raw)
            k = np.flatnonzero(ev)
            s = np.arange(T)
            nx = np.full(T, 10**7)
            j = np.searchsorted(k, s, "right")
            q = j < len(k)
            nx[q] = k[j[q]] - s[q] - 1
            for (d, v), g, o_ in zip(DO, gs, O):
                w = np.flatnonzero(
                    el & fo & (s >= J1) & (s < v - 96) & (((nx >= 2) & (nx <= 6)) | ((nx > 8) & (g.random(T) < 0.05)))
                )
                if len(w):
                    o_.append((nx[w] <= 6, np.full(len(w), n), w, parts(X, o, bad, w, G, i)))
        for (d, v), o_ in zip(DO, O):
            if o_:
                np.savez(
                    f"{d}/rows_{r}.npz",
                    y=np.concatenate([a[0] for a in o_]),
                    n=np.concatenate([a[1] for a in o_]),
                    t=np.concatenate([a[2] for a in o_]),
                    **{c: np.concatenate([a[3][c] for a in o_]) for c in "ABDR"},
                )
                print("rows", r, d, sum(len(a[0]) for a in o_), int(sum(a[0].sum() for a in o_)), flush=True)


class Lin(type(make("R"))):  # the logistic regression of the main text, fitted in single precision to save memory
    def _prepare(self, X):
        g = ~np.isfinite(X)
        Z = np.empty((len(X), X.shape[1] + len(self.flags)), "f4")
        Z[:, X.shape[1] :] = g[:, self.flags]
        for j in range(X.shape[1]):
            Z[:, j] = np.clip((np.where(g[:, j], self.mean[j], X[:, j]) - self.mean[j]) / self.std[j], -5, 5)
        return Z

    def fit(self, X, y):
        m = []
        v = []
        fl = []
        for j in range(X.shape[1]):
            c = X[:, j].astype("f8")
            c = c[np.isfinite(c)]
            m.append(c.mean() if len(c) else 0)
            v.append(c.std() if len(c) else 0)
            fl.append(len(c) < len(X))
        self.mean = np.array(m)
        q = np.array(v)
        self.std = np.where(np.isfinite(q) & (q > 1e-9), q, 1)
        self.flags = np.flatnonzero(fl)
        from sklearn.linear_model import LogisticRegression as LR

        self.model = LR(C=self.C, class_weight="balanced", max_iter=500).fit(self._prepare(X), y)
        return self


if mode == "train" and os.environ.get("GO") == "1":
    s, m = sys.argv[2:4]
    fs = sorted(glob.glob(f"{D}/rows_*.npz"))
    y = np.concatenate([np.load(f)["y"] for f in fs])
    st = time.time()
    X = None
    a = 0
    for f in fs:
        z = np.load(f)
        q = np.concatenate([z[c] for c in SETS[s]], 1)
        if X is None:
            X = np.empty((len(y), q.shape[1]), "f4")
        X[a : a + len(q)] = q
        a += len(q)
    X[~np.isfinite(X)] = np.nan
    M = (
        Lin(0.1)
        if m == "linear"
        else H(
            max_iter=150,
            learning_rate=0.07,
            max_leaf_nodes=31,
            min_samples_leaf=60,
            l2_regularization=1,
            max_features=0.3,
            early_stopping=False,
            class_weight="balanced",
            random_state=0,
        )
    )
    M.fit(X, y)
    if m == "linear":
        M = dict(mean=M.mean, std=M.std, flags=M.flags, model=M.model, C=M.C)
    pickle.dump(M, open(f"{D}/m_{s}_{m}.pkl", "wb"))
    print("train", s, m, X.shape, int(y.sum()), round(time.time() - st), flush=True)
if mode == "score":  # one pass writes the scores of both folds
    FO = ("work/rep/raw", "work/rep/raw2")
    M = {(d, s, m): pickle.load(open(f"{d}/m_{s}_{m}.pkl", "rb")) for d in FO for s in SETS for m in MOD}
    for q, x in list(M.items()):
        if q[2] == "trees":
            x._n_threads = 1
        else:
            M[q] = Lin(x["C"])
            M[q].__dict__.update(x)
    for r in sys.argv[2:]:
        O = []
        for n, i, G, raw in rack(r):
            X, y, o, bad, ev, el, fo = load(n, raw)
            s_ = np.arange(T)
            w = np.flatnonzero(el & (s_ >= sl("2022-03-27")) & (s_ < E1))
            if not len(w):
                continue
            F = parts(X, o, bad, w, G, i)
            P = {d: [] for d in FO}
            for s in SETS:
                Q = np.concatenate([F[c] for c in SETS[s]], 1)
                Q[~np.isfinite(Q)] = np.nan
                for m in MOD:
                    for d in FO:
                        x = M[d, s, m]
                        P[d].append(
                            x.predict_proba(Q)[:, 1].astype("f4")
                            if m == "trees"
                            else x.model.decision_function(x._prepare(Q)).astype("f4")
                        )
            O.append((np.full(len(w), n, "i2"), w.astype("i4"), *[np.stack(P[d], 1) for d in FO]))
        for q, d in enumerate(FO):
            if O:
                np.savez(
                    f"{d}/score_{r}.npz",
                    n=np.concatenate([a[0] for a in O]),
                    t=np.concatenate([a[1] for a in O]),
                    P=np.concatenate([a[2 + q] for a in O]),
                )
        print("score", r, sum(len(a[0]) for a in O), flush=True)
if mode == "replay":
    from replay_core import *

    S = Replay("main", follow=True)
    Z = [np.load(f) for f in sorted(glob.glob(f"{D}/score_*.npz"))]
    k = np.concatenate([z["n"].astype("i8") * T + z["t"] for z in Z])
    P = np.concatenate([z["P"] for z in Z])
    o = np.argsort(k)
    k, P = k[o], P[o]
    i = np.searchsorted(k, S.key)
    i = np.minimum(i, len(k) - 1)
    hit = k[i] == S.key
    Q = np.full((len(S.key), P.shape[1]), np.nan, "f4")
    Q[hit] = P[i[hit]]
    u = (S.t >= V0) & (S.t < E1)
    print("slots in the replay", int(u.sum()), "with a score", int((u & hit).sum()))
    va = u & hit & (S.t <= V1 - 1 - 9) & (S.t < V1)
    te = u & hit & (S.t >= V1)
    tk = S.key[te]
    el = S.el
    el = el[(el[:, 1] - S.lo - 1 >= V1) & (el[:, 1] - S.lo - 1 < E1)]
    c = el[:, 0] * T + el[:, 1]
    el = el[np.searchsorted(tk, c - 1 - S.lo, "right") > np.searchsorted(tk, c - 1 - S.hi, "left")]
    shm = {(int(a), int(b)): bool(x) for a, b, x in el[:, :3]}
    nd = te.sum() / 96
    rng = np.random.default_rng(0)
    R = dict(nd=float(nd), val_nd=float(va.sum() / 96), events=len(el), shared=int(el[:, 2].sum()))
    ti = np.flatnonzero(te)
    uw = np.unique(WK[S.t[te]])
    HT = {}
    for j, (s, m) in enumerate((s, m) for s in SETS for m in MOD):
        for B in (5, 50):
            th, _, _ = S.pick(Q[:, j], va, B)
            ix, d, e = S.run(te & (Q[:, j] > th))
            h = d == 1
            w = np.array([shm[int(S.n[a]), int(b)] for a, b in zip(ix[h], e[h])], bool)
            dd = (e[h] + t0) // 96
            x = []
            for _ in range(300):
                a = S.random(ti, len(ix), rng)[0]
                x.append(a)
            th2, _, _ = S.pick(Q[:, j], te, B)
            d2 = S.run(te & (Q[:, j] > th2))[1]
            R[f"{s}_{m}_{B}"] = dict(
                alerts=len(ix),
                timely=int(h.sum()),
                isolated=int((~w).sum()),
                days=int(len(np.unique(dd))),
                top_day=int(np.unique(dd, return_counts=True)[1].max()) if h.any() else 0,
                false=float(np.isin(d, (0, 3)).sum() / nd * 1000),
                chance=float(np.mean(x)),
                chance95=[float(v) for v in np.quantile(x, [0.025, 0.975])],
                same_block=int((d2 == 1).sum()),
            )
    json.dump(R, open("work/rep/v3/raw_replay" + ("" if FD == "1" else FD) + ".json", "w"), indent=1)
    for k_, v in R.items():
        print(k_, v)
