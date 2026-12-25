# GRAAFE rerun with a real clock. row: as the released code (row-index graphs, 80/20 rows, scaler on all rows, label over the next kept rows).
# time / time_noval: one UTC grid, inputs of one slot only, label = any anomaly in the next h real slots (all observed), scaler and split from training time only. All are scored on the same node-times and the same real-time label.
import os, shutil, sys, tarfile, io, json, time, numpy as np, pyarrow.parquet as pq, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score as AUC

torch.set_num_threads(1)
J = json.load(open("work/occ.json"))
t0, TT = J["t0"], J["T"]
O = np.load("work/occ.npy", mmap_mode="r")
S = np.load("work/shared.npy") // 900 - t0
gap = np.load("work/gap0.npy")
gr = np.load("work/gapr5.npy")
SH = np.zeros(TT, bool)
SH[S[(S >= 0) & (S < TT)]] = 1
CUT = int(pd.Timestamp("2022-03-27").timestamp()) // 900 - t0


class G(nn.Module):
    def __init__(s, f, n):
        super().__init__()
        a = torch.eye(n) + torch.diag(torch.ones(n - 1), 1) + torch.diag(torch.ones(n - 1), -1)
        d = a.sum(1) ** -0.5
        s.a = d[:, None] * a * d[None]
        s.l = nn.ModuleList(
            [nn.Linear(f, 300, bias=False), nn.Linear(300, 100, bias=False), nn.Linear(100, 16, bias=False)]
        )
        s.b = nn.ParameterList([nn.Parameter(torch.zeros(k)) for k in (300, 100, 16)])
        [nn.init.xavier_uniform_(l.weight) for l in s.l]
        s.f = nn.Linear(16, 16)
        s.g = nn.Linear(16, 1)

    def forward(s, x):
        for l, b in zip(s.l, s.b):
            x = torch.relu(torch.matmul(s.a, l(x)) + b)
        return s.g(s.f(x))[..., 0]


def run(get, na, nb, nf, N):
    torch.manual_seed(0)
    net = G(nf, N)
    opt = torch.optim.SGD(net.parameters(), 0.01)
    L = nn.BCEWithLogitsLoss(reduction="none")
    last = 100
    trig = 0
    for e in range(30):
        for k in range(0, na, 16):
            X, Y, M = get(0, k, min(16, na - k))
            if not M.any():
                continue
            opt.zero_grad()
            l = (L(net(X), Y) * M).sum() / M.sum()
            l.backward()
            opt.step()
        l = float(l.detach())
        if l > last:
            trig += 1
            if trig >= 2:
                break
        else:
            trig = 0
        last = l
    with torch.no_grad():
        return np.concatenate([net(get(1, k, min(512, nb - k))[0]).numpy() for k in range(0, nb, 512)]), e + 1


for rack in sys.argv[2:]:
    h = int(sys.argv[1])
    R = []
    ID = []
    LAB = []
    st = time.time()
    TD = f"work/gtmp_{rack}"
    shutil.rmtree(TD, ignore_errors=True)
    os.makedirs(TD)  # arrays live on disk, only batches are in memory
    with tarfile.open(f"work/all/{rack}.tar") as tf:
        for m in sorted(
            (m for m in tf.getmembers() if m.name.endswith(".parquet")), key=lambda m: int(m.name.split("/")[-1][:-8])
        ):
            n = int(m.name.split("/")[-1][:-8])
            if n == 388:
                continue
            d = pq.read_table(io.BytesIO(tf.extractfile(m).read())).to_pandas()
            k = d.timestamp.astype("datetime64[s, UTC]").astype("int64").values // 900 - t0
            v = d["value"].astype(float).values
            y = np.full(TT + h + 1, np.nan, "f4")
            g = (k >= 0) & (k < TT) & np.isfinite(v)
            y[k[g]] = v[g] > 0
            d["k"] = k
            d = d[(k >= 0) & (k < TT)].dropna().sort_values("k")
            if len(d) < 30000:
                print("skip", m.name, len(d))
                continue
            c = [c for c in d if c not in ("timestamp", "k")]
            d["value"] = (d["value"].astype(float) > 0).astype("f4")
            np.save(f"{TD}/{n}.npy", d[c].values.astype("f4"))
            R.append((d.k.values.copy(), np.load(f"{TD}/{n}.npy", mmap_mode="r"), c.index("value")))
            ID.append(n)
            LAB.append(y)
    N = len(R)
    nf = R[0][1].shape[1]
    iv = R[0][2]
    Y = np.stack(LAB, 1)
    w = np.stack([Y[1 + i : TT + 1 + i] for i in range(h)])
    obs = np.isfinite(w).all(0)
    YT = np.nanmax(np.where(np.isfinite(w), w, 0), 0) > 0
    YT_ok = obs  # real-time label
    P = {}
    # row version
    lo = np.min([r[1].min(0) for r in R], 0)
    hi = np.max([r[1].max(0) for r in R], 0)
    wd = np.where(hi > lo, hi - lo, 1).astype("f4")

    def lab(v):
        c = np.r_[0, np.cumsum(v > 0)]
        i = np.arange(len(v))
        return c[np.minimum(i + 1 + h, len(v))] - c[np.minimum(i + 1, len(v))] > 0

    yr = [lab(r[1][:, iv]) for r in R]
    cu = [int(len(r[0]) * 0.8) for r in R]
    na = min(cu)
    nb = min(len(r[0]) - c for r, c in zip(R, cu))

    def g1(te, k, i):
        q = [(c if te else 0) + k for c in cu]
        return (
            torch.from_numpy(np.stack([(r[1][a : a + i] - lo) / wd for r, a in zip(R, q)], 1)),
            torch.from_numpy(np.stack([y[a : a + i] for y, a in zip(yr, q)], 1).astype("f4")),
            torch.ones(i, N),
        )

    s, ep = run(g1, na, nb, nf, N)
    p = np.full((TT, N), np.nan, "f4")
    own = []
    for j, (r, c) in enumerate(zip(R, cu)):
        p[r[0][c : c + nb], j] = s[:, j]
    P["row"] = p
    ep0 = ep
    ownauc = float(AUC(np.concatenate([y[c : c + nb] for y, c in zip(yr, cu)]), s.T.ravel()))
    # strict versions
    tr = [r[1][: np.searchsorted(r[0], CUT - h)] for r in R]
    lo = np.min([a.min(0) for a in tr], 0)
    hi = np.max([a.max(0) for a in tr], 0)
    wd = np.where(hi > lo, hi - lo, 1).astype("f4")
    mu = ((np.sum([a.sum(0, dtype="f8") for a in tr], 0) / sum(map(len, tr)) - lo) / wd).astype("f4")
    del tr
    Z = np.lib.format.open_memmap(f"{TD}/Z.npy", mode="w+", dtype="f4", shape=(TT, N, nf))
    for a in range(0, TT, 4096):
        Z[a : a + 4096] = mu
    have = np.zeros((TT, N), bool)
    for j, r in enumerate(R):
        for a in range(0, len(r[0]), 8192):
            Z[r[0][a : a + 8192], j] = np.clip((r[1][a : a + 8192] - lo) / wd, -1, 2)
        have[r[0], j] = 1
    cur = np.stack([Y[:TT, j] > 0 for j in range(N)], 1)
    R = None
    a_ = np.flatnonzero((have & YT_ok).any(1) & (np.arange(TT) < CUT - h))
    b_ = np.flatnonzero(have.any(1) & (np.arange(TT) >= CUT))
    for var in ("time", "time_noval"):

        def g2(te, k, i):
            q = (b_ if te else a_)[k : k + i]
            x = np.array(Z[q])
            if var == "time_noval":
                x[..., iv] = 0
            return (
                torch.from_numpy(x),
                torch.from_numpy(YT[q].astype("f4")),
                torch.from_numpy((have[q] & YT_ok[q]).astype("f4")),
            )

        s, ep = run(g2, len(a_), len(b_), nf, N)
        p = np.full((TT, N), np.nan, "f4")
        p[b_] = s
        P[var] = p
    np.savez_compressed(
        f"work/gscore/{rack}.npz",
        nodes=np.array(ID),
        k0=CUT,
        time=P["time"][CUT:],
        noval=P["time_noval"][CUT:],
        row=P["row"][CUT:],
    )  # for the alert replay
    oc = np.stack([np.unpackbits(np.asarray(O[n]))[:TT].astype(bool) for n in ID], 1)
    # positives whose next anomaly lies in a shared slot
    nx = np.zeros((TT, N), bool)
    for j in range(N):
        q = np.flatnonzero(Y[:TT, j] > 0)
        i = np.searchsorted(q, np.arange(TT), "right")
        k = i < len(q)
        nx[k, j] = SH[q[i[k]]]
    # no anomaly in the previous 6 h, all observed
    c = np.vstack([np.zeros(N), np.cumsum(Y[:TT] == 0, 0)])
    i = np.arange(TT)
    cl = (c[i + 1] - c[np.maximum(i - 23, 0)]) == 24
    E = have & YT_ok & np.isfinite(P["row"]) & np.isfinite(P["time"]) & (np.arange(TT) >= CUT)[:, None]
    ok = ~gr[:, None]
    f = lambda m, z: round(float(AUC(YT[m], z[m])), 4) if YT[m].sum() >= 5 and (~YT[m]).sum() >= 50 else None
    o = dict(
        rack=rack,
        h=h / 4,
        nodes=N,
        row_own=ownauc,
        ep_row=ep0,
        evalrows=int(E.sum()),
        pos=int(YT[E].sum()),
        sec=round(time.time() - st),
    )
    o["last_all"] = f(E, cur.astype(float))
    o["nojob_normal"] = f(E & ~cur & ok, (~oc).astype(float))
    for v, p in P.items():
        for nm, m in (
            ("all", E),
            ("normal", E & ~cur),
            ("busy", E & ~cur & oc & ok),
            ("busy_un", E & ~cur & oc & ok & ~(YT & nx)),
            ("new", E & ~cur & cl),
            ("new_busy", E & cl & oc & ok),
        ):
            o[f"{v}_{nm}"] = f(m, p)
    open("work/graafe_t.jsonl", "a").write(json.dumps(o) + "\n")
    print(o, flush=True)
    Z = None
    shutil.rmtree(TD)
