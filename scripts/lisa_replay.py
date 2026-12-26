"""Alert replay on Lisa (plan SR10). Inputs: lisa_lab.npz (labels and jobs per slot) and the 15-minute sensor means."""

import json, sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, "scripts")
from replay_from_cache import LATE, LEAD_MAX, LEAD_MIN, TIMELY, UNMATCHED, false_alerts, pick_threshold, replay

lab = np.load("work/lisa_lab.npz")
busy, bad, t0 = lab["busy"], lab["bad"], int(lab["t0"])
N, T = busy.shape
slot = np.arange(T)
day = np.array((slot + t0) * 900, "datetime64[s]").astype("datetime64[D]")

X = np.load("work/lisa_X.npy")  # made by lisa_grid.py
g = np.load("work/lisa_seen.npz")
seen, sensors = g["seen"], list(g["c"])
has = seen.any(1)
life = (slot >= np.where(has, seen.argmax(1), T)[:, None]) & (
    slot <= np.where(has, T - 1 - seen[:, ::-1].argmax(1), -1)[:, None]
)

fail = np.zeros((N, T), bool)
shared = np.zeros((N, T), bool)
for n, k, _, s in lab["ev"]:
    fail[int(n), int(k)] = True
    shared[int(n), int(k)] |= bool(s)


def past(a, w):
    """Count of true slots among the last w slots, this one included."""
    c = np.cumsum(np.pad(a.astype("i4"), ((0, 0), (1, 0))), 1)
    return c[:, slot + 1] - c[:, np.maximum(slot + 1 - w, 0)]


down = fail | bad | lab["unk"]  # also the slots whose state is unknown because no job followed for a week
clean = past(down, 24) == 0
clean[:, :23] = False
start = np.zeros((N, T), bool)
start[:, 1:] = fail[:, 1:] & clean[:, :-1]
can = clean & busy & life
later = np.zeros((N, T), bool)  # an event in the lead window
near = np.zeros((N, T), bool)  # an event in the next two hours
for lead in range(8):
    a = np.zeros((N, T), bool)
    a[:, : T - 1 - lead] = start[:, 1 + lead :]
    near |= a
    if LEAD_MIN <= lead <= LEAD_MAX:
        later |= a

month = lambda a, b: (day >= np.datetime64(a)) & (day < np.datetime64(b))
blocks = dict(
    train=month("2022-07-01", "2022-08-31"),
    val=month("2022-09-01", "2022-09-30"),
    test=month("2022-10-01", "2022-11-01"),
)
load = np.where(life, busy, np.nan)
share = np.nanmean(load, 0).astype("f4")
begin = busy & ~np.pad(busy, ((0, 0), (1, 0)))[:, :-1]


def since(a, cap=10**5):
    last = np.maximum.accumulate(np.where(a, slot, -(10**6)), 1)
    return np.minimum(slot - last, cap)


how = ((slot + t0) * 900 // 3600 + 9) % 168
H = np.stack(
    [
        np.broadcast_to(v, (N, T))
        for v in (
            how,
            how // 24,
            share,
            share - share[np.maximum(slot - 4, 0)],
            share - share[np.maximum(slot - 96, 0)],
            since(begin),
            past(begin, 96),
            past(busy, 96),
            since(fail),
            past(fail, 2880),
        )
    ],
    -1,
).astype("f4")
ok = np.isfinite(X)
total = np.cumsum(np.pad(np.where(ok, X, 0).astype("f8"), ((0, 0), (1, 0), (0, 0))), 1)
count = np.cumsum(np.pad(ok.astype("i4"), ((0, 0), (1, 0), (0, 0))), 1)
lo = np.maximum(slot - 672, 0)
with np.errstate(all="ignore"):
    n7 = count[:, slot] - count[:, lo]
    mean7 = np.where(n7 >= 96, (total[:, slot] - total[:, lo]) / n7, np.nan)
S = np.concatenate([X, (X - mean7).astype("f4")], -1)
del total, count, mean7, n7, X
inputs = {"history": H, "sensors": S, "both": np.concatenate([H, S], -1)}
observed = np.ones((N, T), bool)

reach = [
    (a, k) for a, k in zip(*np.nonzero(start)) if blocks["test"][k] and can[a, k - 1 - LEAD_MAX : k - LEAD_MIN].any()
]
test = can & blocks["test"][None]
val = can & blocks["val"][None] & (slot < np.flatnonzero(blocks["val"])[-1] - 8)[None]
out = dict(
    node_days=float(test.sum() / 96),
    val_node_days=float(val.sum() / 96),
    events=len(reach),
    shared=int(sum(shared[a, k] for a, k in reach)),
    event_days=len({str(day[k]) for _, k in reach}),
    top_days=pd.Series([str(day[k]) for _, k in reach]).value_counts().head(3).to_dict(),
    nodes=int(can.any(1).sum()),
    train_positives=int((can & later & blocks["train"][None]).sum()),
    sensors=len(sensors),
)
print(out, flush=True)
tn, tt = np.nonzero(test)
vn, vt = np.nonzero(val)
rng = np.random.default_rng(0)


def run(n, t):
    o = replay(n, t, start, observed)
    hits = [
        next(t[j] + 1 + lead for lead in range(LEAD_MIN, LEAD_MAX + 1) if start[n[j], t[j] + 1 + lead])
        for j in np.flatnonzero(o == TIMELY)
    ]
    return o, [(n[j], k) for j, k in zip(np.flatnonzero(o == TIMELY), hits)]


def chance(alerts, draws=1000):
    got = []
    for _ in range(draws):
        order = rng.permutation(len(tn))[: int(alerts * 1.6) + 20]
        take = alerts
        for _ in range(6):
            j = np.sort(order[:take])
            o = replay(tn[j], tt[j], start, observed)
            missing = alerts - int((o >= 0).sum())
            if missing <= 0 or take >= len(order):
                break
            take = min(len(order), take + missing)
        got.append(int((o == TIMELY).sum()))
    return float(np.mean(got)), [float(x) for x in np.quantile(got, [0.025, 0.975])]


for seed in (0, 1, 2):
    g = np.random.default_rng(seed)
    use = can & blocks["train"][None] & (later | (~near & (g.random((N, T)) < 0.015)))
    a, b = np.nonzero(use)
    for name, F in inputs.items():
        m = HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.07,
            max_leaf_nodes=31,
            min_samples_leaf=60,
            l2_regularization=1,
            max_features=0.3,
            early_stopping=False,
            class_weight="balanced",
            random_state=seed,
        ).fit(F[a, b], later[a, b])
        pv, pt = m.predict_proba(F[vn, vt])[:, 1], m.predict_proba(F[tn, tt])[:, 1]
        for target in (1, 5, 10, 50, 100):
            h = pick_threshold(vn, vt, pv, len(vn), target, start, observed)
            z = pt > h
            o, hit = run(tn[z], tt[z])
            r = dict(
                alerts=int((o >= 0).sum()),
                timely=len(hit),
                late=int((o == LATE).sum()),
                false1000=round(false_alerts(o) / out["node_days"] * 1000, 1),
                shared=int(sum(shared[x] for x in hit)),
                days=len({str(day[k]) for _, k in hit}),
            )
            r["chance"], r["chance95"] = chance(r["alerts"])
            out[f"{name}_{target}_{seed}"] = r
            print(name, target, seed, r, flush=True)
json.dump(out, open("work/strict/lisa_replay.json", "w"), indent=1)
