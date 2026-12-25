# SR11 follow-up (exploratory): logistic regression with the threshold set on the test block itself. What does it catch?
import sys

sys.path.insert(0, "scripts")
from replay_core import *

S = Replay("main", "altR", follow=True)
P, b, t, n = S.P, S.b, S.t, S.n
R = {}
rng = np.random.default_rng(0)
for s in "BC":
    i = "ABC".index(s)
    for B in (5, 10, 20, 50):
        H = []
        ch = np.zeros(500)
        al = 0
        for q in FOLDS:
            w = (b == q) & np.isfinite(P[:, i])
            if w.sum() < 1e4:
                continue
            th, f, _ = S.pick(P[:, i], w, B)
            ix, d, e = S.run(w & (P[:, i] > th))
            al += len(ix)
            H += [(q, int(n[a]), int(k)) for a, x, k in zip(ix, d, e) if x == 1]
            W = np.flatnonzero(w)
            if B in (5, 50):
                for z in range(500):
                    ch[z] += S.random(W, len(ix), rng)[0]
        D = pd.DataFrame(H, columns=["q", "node", "ev"])
        D["sh"] = sh[D.ev]
        D["day"] = pd.to_datetime((D.ev + t0) * 900, unit="s").dt.date.astype(str)
        R[f"{s}_{B}"] = dict(
            alerts=al,
            timely=len(D),
            isolated=int((~D.sh).sum()),
            days=int(D.day.nunique()),
            top=D.day.value_counts().head(3).to_dict(),
            nodes=int(D.node.nunique()),
            blocks=D.q.value_counts().to_dict(),
            chance=float(ch.mean()),
            chance95=[float(v) for v in np.quantile(ch, [0.025, 0.975])],
        )
        print(s, B, R[f"{s}_{B}"], flush=True)
        if s == "B" and B == 50:
            print(D.groupby(["day", "sh"]).size().to_dict())
json.dump(R, open("work/rep/v3/altR_same.json", "w"), indent=1)
