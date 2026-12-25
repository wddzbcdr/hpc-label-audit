"""Recompute the alert replay (30 to 90 minutes of warning) from the released cache.

Usage: python scripts/replay_from_cache.py [results/cache_main.npz] [results/replay_main.json]

Written separately from replay_core.py, from the rules in the paper, and compared with the stored counts.
Slots are 15 minutes. A slot t is known at its end, so an event that starts in slot k comes (k - t - 1) * 15 minutes after an alert at t.
"""

import json
import sys

import numpy as np
from numba import njit

LEAD_MIN, LEAD_MAX = 2, 6  # 30 to 90 minutes, in slots
SILENCE = 4  # 60 minutes
TARGETS = (1, 5, 10, 50)  # false alerts per 1,000 node-days on the validation block
UNMATCHED, TIMELY, LATE, REPEAT, UNKNOWN = range(5)


@njit(cache=False)
def replay(node, slot, start, observed):
    """Outcome of every alert. node and slot are the slots above the threshold, sorted. start marks slots where a new event starts."""
    slots = start.shape[1]
    seen = {np.int64(-1)}  # events already counted, as node * slots + slot
    outcome = np.full(len(node), -1, np.int8)
    quiet_until, last_node = -1, -1
    for i in range(len(node)):
        a, t = node[i], slot[i]
        if a != last_node:
            last_node, quiet_until = a, -1
        if t < quiet_until:
            continue
        quiet_until = t + SILENCE
        outcome[i] = UNMATCHED
        for lead in range(LEAD_MAX + 1):
            k = t + 1 + lead
            if k >= slots:
                outcome[i] = UNKNOWN
                break
            if start[a, k]:
                if lead < LEAD_MIN:
                    outcome[i] = LATE
                elif a * slots + k in seen:
                    outcome[i] = REPEAT
                else:
                    seen.add(a * slots + k)
                    outcome[i] = TIMELY
                break
            if not observed[a, k]:
                outcome[i] = UNKNOWN  # an event found later in the window overrides this
    return outcome


def count(outcome):
    return {
        name: int((outcome == code).sum())
        for name, code in (("timely", TIMELY), ("late", LATE), ("unmatched", UNMATCHED), ("open", UNKNOWN))
    }


def false_alerts(outcome):
    return int(((outcome == UNMATCHED) | (outcome == LATE)).sum())


def pick_threshold(node, slot, score, scorable, target, start, observed, candidates=400):
    """Lowest of the fixed candidate thresholds that keeps false alerts within the target on the validation block."""
    allowed = target * scorable / 96 / 1000
    ranked = np.sort(score)[::-1]
    deepest = int(min(scorable - 1, max(allowed * 60, 2)))
    ranks = np.unique(np.round(np.geomspace(1, deepest, candidates)).astype(int))
    best = ranked[0]
    for r in ranks:
        m = score > ranked[r]
        if false_alerts(replay(node[m], slot[m], start, observed)) <= allowed:
            best = ranked[r]
    return best


def main(cache="results/cache_main.npz", stored="results/replay_main.json"):
    z = np.load(cache)
    T, nodes = int(z["T"]), z["nodes"].astype(int)
    bits = lambda name: np.unpackbits(z[name], axis=1)[:, :T].astype(bool)
    observed, scorable, block = bits("observed"), bits("scorable"), z["block"]
    start = np.zeros_like(observed)
    ev = z["events"]
    ev = ev[np.isin(ev[:, 0], nodes)]
    start[np.searchsorted(nodes, ev[:, 0]), ev[:, 1]] = True

    def slots(name):
        key = np.cumsum(z[name + "_key"].astype(np.int64))
        return np.searchsorted(nodes, key // T), key % T, z[name + "_score"]

    folds = range(153, 159)
    test = np.isin(block, list(folds))
    node_days = scorable[:, test].sum() / 96
    # events with at least one scorable slot 30 to 90 minutes before the start
    reach = [
        (a, k)
        for a, k in zip(*np.nonzero(start))
        if k > LEAD_MAX + 1 and block[k - LEAD_MIN - 1] in folds and scorable[a, k - 1 - LEAD_MAX : k - LEAD_MIN].any()
    ]
    print(f"{node_days:,.0f} node-days, {len(reach):,} new events")
    result = {}
    for s in "ABC":
        for target in TARGETS:
            total = dict(timely=0, late=0, unmatched=0, open=0)
            for q in folds:
                n, t, p = slots(f"val_{s}_{q}")
                threshold = pick_threshold(n, t, p, int(z[f"val_{s}_{q}_n"]), target, start, observed)
                n, t, p = slots(f"test_{s}_{q}")
                m = p > threshold
                for k, v in count(replay(n[m], t[m], start, observed)).items():
                    total[k] += v
            result[f"{s}_{target}"] = total
            print(
                {"A": "job history", "B": "sensors", "C": "both"}[s],
                "target",
                target,
                total,
                "false per 1,000 node-days %.1f" % ((total["late"] + total["unmatched"]) / node_days * 1000),
            )
    if stored:
        r = json.load(open(stored))
        assert r["events"] == len(reach)
        for k, v in result.items():
            assert all(r[k].get(x, 0) == v[x] for x in v), (k, r[k], v)
        print("all counts equal the stored result")
    return result


if __name__ == "__main__":
    main(*sys.argv[1:])
