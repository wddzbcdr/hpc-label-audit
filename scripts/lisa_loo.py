# Lisa October test: leave out each of the three densest days (failed node-slots without a job) in turn, and all three
import numpy as np, json

exec(open("scripts/lisa_full.py").read().replace("sys.argv[1]", "'oct'").split("S = {k: np.full")[0])
S = np.load("work/lisa_full_oct_unknown.npz")
te = ar >= oct1
P = U & te & use[:, None]
cnt = np.bincount((day - day.min()), weights=P.sum(0))
top = [int(d) for d in np.argsort(-cnt)[:3]]
dd = day - day.min()
o = {
    "share": [float(cnt[d] / cnt.sum()) for d in top],
    "days": [str(np.datetime64(int((d + day.min()) * 86400), "s"))[:10] for d in top],
}


def md(s, neg, M):
    v = []
    for n in np.nonzero(use)[0]:
        m = M & te & np.isfinite(s[n])
        p = m & U[n]
        q = m & neg[n]
        if p.sum() >= 3 and q.sum() >= 50:
            v.append(auc(np.r_[np.ones(p.sum()), np.zeros(q.sum())], np.r_[s[n][p], s[n][q]]))
    return [round(float(np.median(v)), 3), len(v)]


idle = norm & ~busy
for nm, dr in [("none", [])] + [(o["days"][i], [top[i]]) for i in range(3)] + [("all3", top)]:
    M = ~np.isin(dd, dr)
    o[nm] = {k: dict(all=md(S[k], norm, M), idle=md(S[k], idle, M)) for k in ("power", "forest")}
json.dump(o, open("results/lisa_loo.json", "w"), indent=1)
print(json.dumps(o))
