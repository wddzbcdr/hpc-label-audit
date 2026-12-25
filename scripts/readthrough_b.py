# Alert replay, checks prompted by the author's read-through: lead of late alerts, same measured false-alert rate, chance with the 60 min silence, events per window
import sys

sys.argv = ["x", "main"]
src = open("scripts/replay4.py").read().split("R = {}\nRAW = []")[0]
exec(src)
R = {}
D = pd.read_parquet("work/rep/alerts_main.parquet")
for s in "ABC":
    for B in (5, 50):
        d = D[(D.set == s) & (D.bud == B) & (D.kind == "late")]
        R[f"late_{s}_{B}"] = (d.lead * 15).value_counts().sort_index().to_dict()
        R[f"late_{s}_{B}_shared"] = int(sum(bool(dict(EV[a]).get(int(k), False)) for a, k in zip(d.node, d.ev)))
        dy = pd.to_datetime((d.ev.astype(int) + t0) * 900, unit="s").dt.date
        R[f"late_{s}_{B}_days"] = [
            int(dy.nunique()),
            int(dy.value_counts().iloc[0]) if len(dy) else 0,
            str(dy.value_counts().index[0]) if len(dy) else "",
        ]
for si, s in enumerate("ABC"):
    for B in (5, 10, 50):
        tot = collections.Counter()
        nd = 0
        for q in range(153, 159):
            w = (b == q) & np.isfinite(P[:, si])
            if w.sum() < 1e4:
                continue
            ND = w.sum() / 96
            nd += ND
            sv = P[:, si]
            o = np.sort(sv[w])[::-1]
            a, c = 0, min(len(o) - 1, int(B * ND / 1000 * 60))
            while c - a > max(1, c // 200):
                mid = (a + c) // 2
                f = sum(x[2] in ("late", "unmatched") for x in top(sv, w, o[mid]))
                if f <= B * ND / 1000:
                    a = mid
                else:
                    c = mid
            tot.update(x[2] for x in top(sv, w, o[a]))
        R[f"same_{s}_{B}"] = dict(tot, false=(tot["late"] + tot["unmatched"]) / nd * 1000)
rng = np.random.default_rng(0)
for s, B in (("A", 50), ("B", 50), ("C", 50), ("B", 5)):
    c = D[(D.set == s) & (D.bud == B)].groupby("fold").size()
    x = []
    for _ in range(100):
        hit = 0
        for q, m in c.items():
            i = np.flatnonzero((b == q) & np.isfinite(P[:, 0])) if _ == 0 else PO[q]
            if _ == 0:
                globals().setdefault("PO", {})[q] = i
            j = np.sort(key[rng.choice(i, m, False)])
            hit += sum(z[2] == "timely" for z in replay(j // T, j % T))
        x.append(hit)
    R[f"chance_silence_{s}_{B}"] = [float(np.mean(x)), float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]
# events per lead window, and how many are common
el = {}
for w, (l, h) in dict(short=(1, 5), main=(2, 6), long=(4, 8)).items():
    lo, hi = l, h
    el[w] = {(a, k) for a, v in EV.items() for k, s in v if k > 8 and 153 <= BLK[k - l - 1] <= 158 and can(a, k)}
R["win"] = {w: len(v) for w, v in el.items()}
R["all_three"] = len(el["short"] & el["main"] & el["long"])
R["long_not_main"] = len(el["long"] - el["main"])
R["main_not_long"] = len(el["main"] - el["long"])
L = [(a, k) for a, k in el["long"] - el["main"]]
R["long_not_main_shared"] = float(np.mean([dict(EV[a])[k] for a, k in L]))
O = np.unpackbits(np.load("work/occ.npy"), axis=1)
R["long_not_main_nojob_in_last_30_90"] = float(np.mean([not O[a, k - 7 : k - 2].any() for a, k in L]))
json.dump(R, open("results/readthrough_b.json", "w"), indent=1, default=int)
print(json.dumps(R, indent=0, default=int))
