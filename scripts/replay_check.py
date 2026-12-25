# Checks of the replay: test AUC of each score for the lead window, recall at 1% of slots, an oracle score, and where the late alerts sit
import re, sys, io, contextlib

src = open("scripts/replay4.py").read()
i = src.index("R = {}\nRAW = []")
sys.argv = ["x", "main"]
exec(src[:i])
SHR = np.zeros(len(t), bool)
LD = np.full(len(t), 10**6)
o = np.argsort(key)
kk = key[o]
for a, k in ELIG:
    for L in range(0, 8):
        c = a * T + k - 1 - L
        j = np.searchsorted(kk, c)
        if j < len(kk) and kk[j] == c:
            LD[o[j]] = min(LD[o[j]], L)
            SHR[o[j]] = ELIG[a, k]


def au(m, v, neg):
    x = np.sort(v[neg])
    p = v[m]
    return (
        round(float(((np.searchsorted(x, p, "left") + np.searchsorted(x, p, "right")) / 2 / len(x)).mean()), 3),
        round(float((p > x[int(0.99 * len(x))]).mean()), 3),
        int(m.sum()),
    )


SPL = {}
for q in (156, 157, 158):
    w = b == q
    neg = w & (LD >= 9)
    for nm, L in (("lead0", LD == 0), ("lead0-3", LD <= 3), ("lead2-6", (LD >= 2) & (LD <= 6))):
        for z, zz in (("iso", ~SHR), ("shared", SHR)):
            SPL[f"{q}_{nm}_{z}"] = {s: au(w & L & zz, P[:, i], neg) for i, s in enumerate("ABC")}
R = {}
for q in range(153, 159):
    w = (b == q) & np.isfinite(P[:, 0])
    if w.sum() < 1e4:
        continue
    pos = w & (LD >= lo) & (LD <= hi)
    neg = w & (LD >= 9)
    r = {}
    for si, s in enumerate("ABC"):
        v = P[:, si]
        x = np.sort(v[neg])
        p = v[pos]
        r[s + "_auc"] = round(
            float(((np.searchsorted(x, p, "left") + np.searchsorted(x, p, "right")) / 2 / len(x)).mean()), 3
        )
        r[s + "_rec1pct"] = round(float((p > x[int(0.99 * len(x))]).mean()), 4)
        r[s + "_rec01"] = round(float((p > x[int(0.999 * len(x))]).mean()), 4)
    r["pos"] = int(pos.sum())
    R[q] = r
    print(q, r, flush=True)
w = (b >= 153) & np.isfinite(P[:, 0])
O_ = top(((LD >= lo) & (LD <= hi)).astype(float), w, 0.5)
g = collections.Counter(x[2] for x in O_)
n_ = sum(BLK[k - lo - 1] >= 153 for a, k in ELIG)
print("oracle", dict(g), "eligible", n_)
D = pd.read_parquet("work/rep/alerts_main.parquet")
h = D[(D.kind == "late") & (D.bud == 1) & (D.set == "B")]
print(
    "late B1 by event slot",
    h.ev.value_counts().head(5).to_dict(),
    {
        int(k): (str(pd.Timestamp((k + t0) * 900, unit="s")), bool(sh[int(k)]), float(FL[int(k) - 1]))
        for k in h.ev.value_counts().head(3).index
    },
)
R = {"by_block": R, "split": SPL, "oracle": dict(g), "eligible": n_}
json.dump(R, open("work/rep/check.json", "w"), default=float)
