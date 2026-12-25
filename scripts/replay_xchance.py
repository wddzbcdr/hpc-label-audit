# Chance level of the alert replay: in each test block, place as many alerts as each model raised on random scorable slots and count the events caught in time
import re, sys

src = open("scripts/replay_x4.py").read().split("def replay(N, Tm):")[0]
exec(src)
D = pd.read_parquet(f"work/rep/alerts_x{win}.parquet")
rng = np.random.default_rng(0)
ek = np.array(sorted(a * T + k for a, k in ELIG))
R = {"win": win}
pool = {}
for q in range(153, 159):
    i = np.flatnonzero((b == q) & np.isfinite(P[:, 1]))
    k = key[i]
    j = np.searchsorted(ek, k + 1 + lo)
    e = np.full(len(k), -1, "i8")
    ok = j < len(ek)
    e[ok] = np.where(ek[j[ok]] <= k[ok] + 1 + hi, ek[j[ok]], -1)
    pool[q] = e
    print(q, len(e), (e >= 0).mean(), flush=True)
for (s, B), d in D.groupby(["set", "bud"]):
    c = d.groupby("fold").size()
    x = []
    for _ in range(1000):
        x.append(
            len(
                np.unique(
                    np.concatenate(
                        [u[u >= 0] for u in (pool[q][rng.integers(0, len(pool[q]), m)] for q, m in c.items())]
                    )
                )
            )
        )
    hit = int((d.kind == "timely").sum())
    x = np.array(x)
    R[f"{s}_{B}"] = dict(
        alerts=len(d),
        timely=hit,
        chance=float(x.mean()),
        lo=float(np.quantile(x, 0.025)),
        hi=float(np.quantile(x, 0.975)),
        p_ge=float((x >= hit).mean()),
    )
json.dump(R, open(f"results/replay_chance_x{win}.json", "w"), indent=1)
print(json.dumps(R))
