# Compact re-run of the released GRAAFE rack GNN (GNN.py): same layers, SGD 0.01, batch 16, no shuffle, patience 2, <=30 epochs, 80/20 per node, scaler fit on all rows, dropna, current state kept as an input.
# GCNConv on a path graph is written as a fixed sym-normalised adjacency. Variants: orig = graphs built by row index as released; noval = same without current state; aligned = graphs built from equal timestamps.
import sys, tarfile, io, json, time, numpy as np, pyarrow.parquet as pq, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score as A

torch.set_num_threads(1)
S = np.load("work/shared.npy")
J = json.load(open("work/occ.json"))
O = np.unpackbits(np.load("work/occ.npy"), axis=1)[:, : J["T"]].astype(bool)
ID = []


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


rack, hs = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
R = []
with tarfile.open(f"work/all/{rack}.tar") as tf:
    for m in sorted(
        (m for m in tf.getmembers() if m.name.endswith(".parquet")), key=lambda m: int(m.name.split("/")[-1][:-8])
    ):
        d = pq.read_table(io.BytesIO(tf.extractfile(m).read())).to_pandas().dropna().sort_values("timestamp")
        if len(d) < 30000:
            print("skip", m.name, len(d))
            continue
        ID.append(int(m.name.split("/")[-1][:-8]))
        c = [c for c in d if c != "timestamp"]
        v = (d["value"].astype(float) > 0).astype("f4")
        d["value"] = v
        R.append(
            (
                d.timestamp.astype("datetime64[s, UTC]").astype("int64").values,
                d[c].values.astype("f4"),
                c.index("value"),
            )
        )
nf = R[0][1].shape[1]
iv = R[0][2]
lo = np.min([r[1].min(0) for r in R], 0)
hi = np.max([r[1].max(0) for r in R], 0)
w = np.where(hi > lo, hi - lo, 1).astype("f4")
for t, x, _ in R:
    x -= lo
    x /= w


def lab(v, h):
    c = np.r_[0, np.cumsum(v > 0)]
    i = np.arange(len(v))
    return c[np.minimum(i + 1 + h, len(v))] - c[np.minimum(i + 1, len(v))] > 0


def nxs(t, v):
    q = np.where(v > 0)[0]
    j = np.searchsorted(q, np.arange(len(v)), "right")
    o = np.zeros(len(v), bool)
    k = j < len(q)
    o[k] = np.isin(t[q[j[k]]], S)
    return o


com = R[0][0]
for r in R:
    com = np.intersect1d(com, r[0])
for h in hs:
    for var in ("orig",):
        t0 = time.time()
        P = []
        for t, x, _ in R:
            y = lab(x[:, iv], h)
            s = nxs(t, x[:, iv])
            ix = np.searchsorted(t, com) if var == "aligned" else np.arange(len(t))
            c = int(len(ix) * 0.8)
            P.append((t, x, y, s, ix[:c], ix[c:]))
        a = min(len(p[4]) for p in P)
        b = min(len(p[5]) for p in P)
        torch.manual_seed(int(sys.argv[3]))
        net = G(nf, len(P))
        opt = torch.optim.SGD(net.parameters(), 0.01)
        L = nn.BCEWithLogitsLoss()

        def bat(k, q, i):
            i = min(i, (a if q == 4 else b) - k)
            X = np.stack([p[1][p[q][k : k + i]] for p in P], 1)
            if var == "noval":
                X[..., iv] = 0
            return torch.from_numpy(X), torch.from_numpy(np.stack([p[2][p[q][k : k + i]] for p in P], 1).astype("f4"))

        last = 100
        trig = 0
        ep = 0
        for e in range(30):
            for k in range(0, a, 16):
                X, Y = bat(k, 4, 16)
                opt.zero_grad()
                l = L(net(X), Y)
                l.backward()
                opt.step()
            l = float(l.detach())
            ep = e + 1
            if l > last:
                trig += 1
                if trig >= 2:
                    break
            else:
                trig = 0
            last = l
        with torch.no_grad():
            s = np.concatenate([net(bat(k, 5, 512)[0]).numpy() for k in range(0, b, 512)])[:b]
        y = np.stack([p[2][p[5][:b]] for p in P], 1)
        cur = np.stack([p[1][p[5][:b], iv] > 0 for p in P], 1)
        sh = np.stack([p[3][p[5][:b]] for p in P], 1)
        T = np.stack([p[0][p[5][:b]] for p in P], 1)
        f = lambda m, z: float(A(y[m], z[m])) if 0 < y[m].sum() < m.sum() else None
        n = ~cur
        oc = np.stack([O[ID[i], np.clip(T[:, i] // 900 - J["t0"], 0, J["T"] - 1)] for i in range(len(P))], 1)
        r = dict(
            busy=f(n & oc, s),
            busy_unshared=f(n & oc & ~(y & sh), s),
            nojob=f(n, (~oc).astype(float)),
            n_busy=int(y[n & oc].sum()),
            seed=int(sys.argv[3]),
            rack=rack,
            h=h / 4,
            var=var,
            nodes=len(P),
            epochs=ep,
            all=f(np.ones_like(cur), s),
            last=f(np.ones_like(cur), cur.astype(float)),
            onset=f(n, s),
            onset_unshared=f(n & ~(y & sh), s),
            npos=int(y.sum()),
            n_onset=int(y[n].sum()),
            spread_h=float(np.median(T.max(1) - T.min(1)) / 3600),
            sec=round(time.time() - t0),
        )
        open("work/graafe_seeds.jsonl", "a").write(json.dumps(r) + "\n")
        print(r, flush=True)
