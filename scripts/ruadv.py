# RUAD-style LSTM autoencoder following the authors' released demo architecture (LSTM16-16-8, Dense16-16, last-step output, MSE, RMSprop 1e-3, 5 epochs, MinMax on train, W=20)
# Differences: PyTorch, ALL windows used (demo keeps first batch per segment), label is not fed to the scaler or model.
import sys, tarfile, io, json, time, numpy as np, pandas as pd, pyarrow.parquet as pq, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score as A

torch.set_num_threads(1)
W = 20
LAB = False


class M(nn.Module):
    def __init__(s, n):
        super().__init__()
        s.a = nn.LSTM(n, 16, 2, batch_first=True)
        s.b = nn.LSTM(16, 8, batch_first=True)
        s.d = nn.Sequential(nn.Linear(8, 16), nn.SELU(), nn.Linear(16, 16), nn.SELU(), nn.Linear(16, n))

    def forward(s, x):
        h, _ = s.a(x)
        h, _ = s.b(h)
        return s.d(h[:, -1])


def strat(y, s, p, k=10):
    b = np.searchsorted(np.quantile(p, np.linspace(0, 1, k + 1)[1:-1]), p)
    num = den = 0
    for i in range(k):
        m = b == i
        P = y[m].sum()
        N = (~y[m]).sum()
        if P and N:
            num += A(y[m], s[m]) * P * N
            den += P * N
    return num / den if den else None


def wins(ts):
    c = np.r_[0, np.cumsum(np.diff(ts) != 900)]
    i = np.arange(W - 1, len(ts))
    return i[c[i] == c[i - W + 1]]


def run(node, rack, end=None, tag="full", epochs=5):
    with tarfile.open(f"work/all/{rack}.tar") as tf:
        m = [m for m in tf.getmembers() if m.name.split("/")[-1] == f"{node}.parquet"][0]
        d = pq.read_table(io.BytesIO(tf.extractfile(m).read())).to_pandas()
    d = d.sort_values("timestamp")
    f = [c for c in d if c not in ("timestamp", "value")]
    g = [c for c in f if d[c].isna().mean() < 0.5]
    if end:
        d = d[d.timestamp < pd.Timestamp(end, tz="UTC")]
    d = d.dropna(subset=g + ["value"])
    ts = d.timestamp.astype("datetime64[s, UTC]").astype("int64").values
    X = d[g].values.astype("f4")
    y = (d.value.astype(float) > 0).values
    p = d.total_power_avg.values
    c = int(len(X) * 0.8)
    lo, hi = X[:c].min(0), X[:c].max(0)
    X = np.clip((X - lo) / np.where(hi > lo, hi - lo, 1), -1, 2)
    if LAB:
        X = np.c_[X, np.repeat(y[:, None].astype("f4"), 1, 1)]
    w = wins(ts)
    tr = w[w < c]
    te = w[w - W + 1 >= c]
    yt = y[te]
    r = dict(node=node, tag=tag, n_test=len(te), pos=int(yt.sum()))
    if not 0 < yt.sum() < len(yt):
        return r
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    T = torch.from_numpy(X)
    net = M(X.shape[1])
    opt = torch.optim.RMSprop(net.parameters(), 1e-3, alpha=0.9, eps=1e-7)
    o = np.arange(-W + 1, 1)
    for e in range(epochs):
        q = rng.permutation(tr)
        for i in range(0, len(q), 128):
            b = q[i : i + 128]
            opt.zero_grad()
            l = ((net(T[b[:, None] + o]) - T[b]) ** 2).mean()
            l.backward()
            opt.step()
    with torch.no_grad():
        s = np.concatenate(
            [(net(T[b[:, None] + o]) - T[b]).abs().mean(1).numpy() for b in np.array_split(te, max(1, len(te) // 2000))]
        )
    pt = p[te]
    r.update(
        loss=float(l),
        ruad=A(yt, s),
        power=A(yt, -pt),
        ruad_strat=strat(yt, s, pt),
        corr_score_power=float(pd.Series(s).corr(pd.Series(pt), method="spearman")),
    )
    np.savez_compressed(f"work/red/ruad_{tag}_{node}.npy.npz", ts=ts[te], y=yt, s=s, p=pt)
    return r


if __name__ == "__main__":
    for a in sys.argv[1:]:
        rack, node = a.split(":")
        for LAB, W, tag in ((True, 20, "lab20"), (False, 10, "w10")):
            t = time.time()
            r = run(node, rack, None, tag)
            r["sec"] = round(time.time() - t)
            open("work/ruadv.jsonl", "a").write(json.dumps(r) + "\n")
            print(r, flush=True)
