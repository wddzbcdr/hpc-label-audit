import json, numpy as np

r = list({(x["rack"], x["h"]): x for x in map(json.loads, open("work/antic_job.jsonl"))}.values())
rg = np.random.default_rng(0)
o = {}
for h in (1, 6):
    q = [x for x in r if x["h"] == h]
    d = dict(n=len(q), pos=sum(x["pos"] for x in q), pos_un=sum(x["pos_un"] for x in q))
    for k in ("auc", "auc_un"):
        v = np.array([x[k] for x in q if x[k] is not None])
        b = np.median(rg.choice(v, (4000, len(v))), 1)
        d[k] = [float(np.median(v)), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975)), len(v)]
    d["rec"] = sum(x["rec"] * x["pos"] for x in q) / d["pos"]
    d["rec_un"] = sum((x["rec_un"] or 0) * x["pos_un"] for x in q) / d["pos_un"]
    neg = sum(x["neg"] for x in q)
    d["prec_un"] = d["rec_un"] * d["pos_un"] / (d["rec_un"] * d["pos_un"] + 0.01 * neg)
    d["base_un"] = d["pos_un"] / (d["pos_un"] + neg)
    o[h] = d
    print(h, d)
json.dump(o, open("results/antic_job.json", "w"), indent=1)
