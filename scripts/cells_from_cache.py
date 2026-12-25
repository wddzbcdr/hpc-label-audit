"""Recompute the split of the forest's AUC by job status, its 95% interval and the job-absence baseline from the released pair counts.

Usage: python scripts/cells_from_cache.py [results/cache_pairs.npz] [results/cells_ci.json]

Each row of the cache holds, for one node, the pairs of an anomalous sample from one week and a normal sample from another, in one of four cells:
0: neither has a job, 1: only the normal one, 2: only the anomalous one, 3: both. wins_x2 counts a pair twice if the anomalous sample scores higher and once for a tie.
"""

import json
import sys

import numpy as np


def main(cache="results/cache_pairs.npz", stored="results/cells_ci.json", draws=1000):
    z = np.load(cache)
    nodes, node = np.unique(z["node"], return_inverse=True)
    weeks = np.unique(np.concatenate([z["week_anomalous"], z["week_normal"]]))
    a, b = np.searchsorted(weeks, z["week_anomalous"]), np.searchsorted(weeks, z["week_normal"])
    cell, wins, pairs = z["cell"].astype(int), z["wins_x2"] / 2, z["pairs"].astype(float)
    group = node * 4 + cell

    def split(weight):
        w = weight[a] * weight[b]
        u = np.bincount(group, w * wins, len(nodes) * 4).reshape(-1, 4)
        n = np.bincount(group, w * pairs, len(nodes) * 4).reshape(-1, 4)
        total = n.sum(1)
        k = total > 0
        skill = ((u - 0.5 * n)[k] / total[k, None]).mean(0)
        absence = (0.5 + (n[k, 1] - n[k, 2]) / total[k] / 2).mean()
        return skill, skill[1] / skill.sum(), absence

    skill, share, absence = split(np.ones(len(weeks)))
    rng = np.random.default_rng(1)
    boot = np.array(
        [
            split(np.bincount(rng.integers(0, len(weeks), len(weeks)), minlength=len(weeks)).astype(float))[1:]
            for _ in range(draws)
        ]
    )
    ci = np.quantile(boot, [0.025, 0.975], axis=0)
    print(f"{len(nodes)} nodes, {len(weeks)} weeks; mean AUC of the forest {0.5 + skill.sum():.3f}")
    for name, v in zip(("no job / no job", "no job / job", "job / no job", "job / job"), skill):
        print(f"  {name:16s} {v:+.4f}")
    print(f"share of the cell 'anomalous without a job, normal with one': {share:.3f} [{ci[0, 0]:.3f}, {ci[1, 0]:.3f}]")
    print(f"mean AUC of the absence of a job alone: {absence:.3f} [{ci[0, 1]:.3f}, {ci[1, 1]:.3f}]")
    if stored:
        r = json.load(open(stored))
        assert (
            np.isclose(share, r["ratio"][0])
            and np.isclose(absence, r["job_absence"]["mean"][0])
            and np.isclose(0.5 + skill.sum(), r["job_absence"]["rf_mean"][0])
        )
        print("equal to the stored result (the intervals differ slightly, they come from other random draws)")


if __name__ == "__main__":
    main(*sys.argv[1:])
