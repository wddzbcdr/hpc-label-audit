"""Plan SR23: the forest's AUC under three ways of weighting the pairs, from the released pair counts (results/cache_pairs.npz).

Nodes weighted equally, all pairs pooled, and the median over nodes; the difference between the medians for all pairs and for pairs with
the same job status, with 95% intervals from resampling whole weeks for all nodes at once. Scores and models stay fixed.
"""

import json

import numpy as np

DRAWS = 2000
z = np.load("results/cache_pairs.npz")
nodes, node = np.unique(z["node"], return_inverse=True)
weeks = np.unique(np.concatenate([z["week_anomalous"], z["week_normal"]]))
a, b = np.searchsorted(weeks, z["week_anomalous"]), np.searchsorted(weeks, z["week_normal"])
wins, pairs = z["wins_x2"] / 2, z["pairs"].astype(float)
group = node * 4 + z["cell"].astype(int)  # cells: 0 no job / no job, 1 no job / job, 2 job / no job, 3 job / job


def measures(weight):
    w = weight[a] * weight[b]
    u = np.bincount(group, w * wins, len(nodes) * 4).reshape(-1, 4)
    n = np.bincount(group, w * pairs, len(nodes) * 4).reshape(-1, 4)
    with np.errstate(all="ignore"):
        every = u.sum(1) / n.sum(1)
        same = u[:, [0, 3]].sum(1) / n[:, [0, 3]].sum(1)
        none = u[:, 0] / n[:, 0]
        job_only = 0.5 + (n[:, 1] - n[:, 2]) / n.sum(1) / 2
    k = np.isfinite(every) & np.isfinite(same)
    U, N = u.sum(0), n.sum(0)
    skill = (U - 0.5 * N) / N.sum()
    return dict(
        median_all=np.nanmedian(every),
        median_same=np.nanmedian(same),
        median_nojob=np.nanmedian(none),
        median_drop=np.median(every[k]) - np.median(same[k]),
        nodes_compared=k.sum(),
        job_minus_forest=np.nanmean(job_only) - np.nanmean(every),
        pooled_weight_nojob_job=N[1] / N.sum(),
        pooled_weight_nojob_nojob=N[0] / N.sum(),
        pooled_weight_job_job=N[3] / N.sum(),
        pooled_weight_job_nojob=N[2] / N.sum(),
        pooled_auc=U.sum() / N.sum(),
        pooled_auc_same=(U[0] + U[3]) / (N[0] + N[3]),
        pooled_job_only=0.5 + (N[1] - N[2]) / N.sum() / 2,
        pooled_share=skill[1] / skill.sum(),
    )


H = len(weeks)
m = measures(np.ones(H))
rng = np.random.default_rng(23)
boot = [measures(np.bincount(rng.integers(0, H, H), minlength=H).astype(float)) for _ in range(DRAWS)]
out = {k: [float(v), *(float(q) for q in np.quantile([r[k] for r in boot], [0.025, 0.975]))] for k, v in m.items()}
out["pairs"] = float(pairs.sum())
json.dump(out, open("results/pair_weights.json", "w"), indent=1)
for k, v in out.items():
    print(k, v)
