import json, numpy as np

r = list({(x["rack"], x["h"]): x for x in map(json.loads, open("work/withchk.jsonl"))}.values())
o = {}
for h in (1, 6):
    q = [x for x in r if x["h"] == h]
    f = lambda k: float(np.median([x[k] for x in q]))
    w = np.array([x["npos"] for x in q])
    p = lambda k: float(np.sum(w * [x[k] for x in q]) / w.sum())
    d = np.array([x["both"] - x["sensors"] for x in q])
    b = np.median(np.random.default_rng(0).choice(d, (4000, len(d))), 1)
    o[h] = dict(
        n=len(q),
        npos=int(w.sum()),
        **{k: f(k) for k in ("sensors", "checks", "both")},
        **{k + "_rec1": p(k + "_rec1") for k in ("sensors", "checks", "both")},
        rule_rec=p("rule_rec"),
        rule_fpr=f("rule_fpr"),
        gain=float(np.median(d)),
        lo=float(np.quantile(b, 0.025)),
        hi=float(np.quantile(b, 0.975)),
        better=int((d > 0).sum()),
    )
    print(h, {k: round(v, 3) for k, v in o[h].items()})
json.dump(o, open("results/withchk.json", "w"))
