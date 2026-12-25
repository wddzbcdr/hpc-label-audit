"""labelaudit: check what a node-anomaly score measures before reporting it.

Input is one table with a row per node and time slot:
  node, time (datetime), label (True = anomalous), score (higher = more anomalous; may be NaN)
  busy (optional, True = a job runs on the node)
Four functions:
  describe(df)            how concentrated the labels are (shared slots, days, share without a job)
  check_jobs(df)          are nodes that look jobless really idle? needs busy and power (watts)
  audit(df)               detection AUC on all samples, without jobs, and without machine-wide slots
  audit_forecast(df, h)   prediction AUC on all samples, on currently normal nodes, on nodes at work
AUCs are medians over nodes. The intervals resample whole weeks for all nodes at once, because nodes
fail together. block=None resamples nodes instead, which is faster but usually too narrow.
"""

import numpy as np
import pandas as pd

MIN_POS, MIN_NEG = 5, 50


def auc(y, s):
    """Rank AUC with ties counted half."""
    y = np.asarray(y, bool)
    p, n = y.sum(), (~y).sum()
    if p == 0 or n == 0:
        return np.nan
    r = pd.Series(np.asarray(s, float)).rank().to_numpy()
    return (r[y].sum() - p * (p + 1) / 2) / (p * n)


def _prepare(df, need):
    lack = [c for c in need if c not in df]
    if lack:
        raise ValueError(f"missing columns: {lack}")
    df = df.copy()
    if df[["node", "time", "label"]].isna().any().any():
        raise ValueError("node, time and label must not be missing")
    if df.duplicated(["node", "time"]).any():
        raise ValueError("more than one row for the same node and time")
    df["label"] = df["label"].astype(bool)
    if "busy" in df:
        if df["busy"].isna().any():
            raise ValueError("busy has missing values; drop periods without job records first")
        df["busy"] = df["busy"].astype(bool)
    return df.sort_values(["node", "time"], ignore_index=True)


def shared_slots(df, share=0.10):
    """Times at which at least `share` of the reporting nodes are anomalous."""
    m = df.groupby("time")["label"].mean()
    return m.index[m >= share]


def _onsets(df):
    prev = df.groupby("node")["label"].shift(fill_value=False)
    return df["label"] & ~prev


def describe(df, share=0.10):
    df = _prepare(df, ["node", "time", "label"])
    y, on = df["label"], _onsets(df)
    sh = df["time"].isin(shared_slots(df, share))
    days = df.loc[on, "time"].dt.floor("D").value_counts()
    out = {
        "nodes": df["node"].nunique(),
        "anomalous_share": y.mean(),
        "onsets": int(on.sum()),
        "anomalous_in_shared_slots": sh[y].mean(),
        "days_with_onsets": len(days),
        "onsets_on_top3_days": days.head(3).sum() / max(on.sum(), 1),
    }
    if "busy" in df:
        out["busy_if_anomalous"] = df.loc[y, "busy"].mean()
        out["busy_if_normal"] = df.loc[~y, "busy"].mean()
    return pd.Series(out)


def check_jobs(df, factor=1.15, block="7D"):
    """Per week: share of normal samples without a recorded job that draw more than `factor` times
    the node's own 5th percentile of power. A high share suggests that the job table misses jobs, so
    "no job" scores in those weeks compare anomalous nodes with busy ones. The check uses power, so
    choosing weeks with it also lowers the "no job" score of any low-power rule by construction."""
    df = _prepare(df, ["node", "time", "label", "busy", "power"])
    d = df[~df["label"] & df["power"].notna()]
    idle = d.groupby("node")["power"].transform(lambda x: x.quantile(0.05))
    d = d.assign(high=d["power"] > factor * idle)[~d["busy"]]
    g = d.groupby(d["time"].dt.floor(block))["high"]
    return pd.DataFrame({"samples": g.size(), "high_power_share": g.mean()})


def _weighted_auc(y, s, block, weights):
    """AUC for each row of `weights` (draws x blocks); each sample counts as often as its block is drawn."""
    rank = np.unique(s, return_inverse=True)[1]
    order = np.argsort(rank, kind="stable")
    first = np.flatnonzero(np.r_[True, np.diff(rank[order]) > 0])
    out = np.empty(len(weights))
    for i, w in enumerate(weights):
        v = w[block[order]]
        p = np.add.reduceat(np.where(y[order], v, 0.0), first)
        n = np.add.reduceat(np.where(y[order], 0.0, v), first)
        total = p.sum() * n.sum()
        out[i] = (p * (np.cumsum(n) - n / 2)).sum() / total if total > 0 else np.nan
    return out


def _score(df, y, s, keep, boot, rng, block):
    d = pd.DataFrame({"node": df["node"], "y": np.asarray(y, bool), "s": np.asarray(s, float)})
    if block is not None:
        t = df["time"]
        d["b"] = pd.factorize((t - t.min()) // pd.Timedelta(block))[0]
        nb = d["b"].max() + 1
        draws = rng.multinomial(nb, np.full(nb, 1 / nb), size=boot).astype(float)
    a, b, pos = [], [], 0
    for _, g in d[np.asarray(keep)].groupby("node"):
        p = int(g["y"].sum())
        if p >= MIN_POS and len(g) - p >= MIN_NEG:
            a.append(auc(g["y"], g["s"]))
            pos += p
            if block is not None:
                b.append(_weighted_auc(g["y"].to_numpy(), g["s"].to_numpy(), g["b"].to_numpy(), draws))
    if not a:
        return [np.nan, np.nan, np.nan, 0, 0]
    if block is None:
        m = np.median(rng.choice(a, (boot, len(a))), axis=1)
    else:
        b = np.array(b)
        m = np.nanmedian(b[:, np.isfinite(b).any(axis=0)], axis=0)
    return [np.median(a), *np.quantile(m, [0.025, 0.975]), len(a), pos]


def _table(rows):
    return pd.DataFrame(rows, columns=["score", "samples", "auc", "low", "high", "nodes", "positives"])


def audit(df, share=0.10, boot=200, seed=0, block="7D"):
    """Detection: the label is the state at the same time as the score."""
    df = _prepare(df, ["node", "time", "label", "score"])
    rng = np.random.default_rng(seed)
    y, miss = df["label"], df["score"].isna()
    sh = df["time"].isin(shared_slots(df, share))
    low = df["score"].min() - 1
    scores = {"score": df["score"].fillna(low)}
    if miss.any():
        scores["reading is missing"] = miss
    every = pd.Series(True, index=df.index)
    scopes = {"all": every, "not shared": ~sh}
    if "busy" in df:
        scores["no job (baseline)"] = ~df["busy"]
        scopes["no job"] = ~df["busy"]
        scopes["no job, not shared"] = ~df["busy"] & ~sh
    return _table(
        [
            [n, k, *_score(df, y, s, m, boot, rng, block)]
            for n, s in scores.items()
            for k, m in scopes.items()
            if not (n.startswith("no job") and k.startswith("no job"))
        ]
    )


def audit_forecast(df, horizon, share=0.10, boot=200, seed=0, block="7D"):
    """Prediction: is the node anomalous at any time in (t, t + horizon]?  horizon: e.g. '1h'."""
    df = _prepare(df, ["node", "time", "label", "score"])
    rng = np.random.default_rng(seed)
    h = pd.Timedelta(horizon)
    nxt = df["time"].where(df["label"]).groupby(df["node"]).transform(lambda x: x.shift(-1).bfill())
    y = (nxt - df["time"]) <= h
    end = df.groupby("node")["time"].transform("max")
    known = y | (df["time"] + h <= end)
    to_shared = y & nxt.isin(shared_slots(df, share))
    normal = known & ~df["label"]
    scores = {"score": df["score"].fillna(df["score"].min() - 1), "current state (baseline)": df["label"]}
    scopes = {"all": known, "now normal": normal, "now normal, not shared": normal & ~to_shared}
    if "busy" in df:
        scores["no job (baseline)"] = ~df["busy"]
        scopes["now normal, busy"] = normal & df["busy"]
        scopes["now normal, busy, not shared"] = normal & df["busy"] & ~to_shared
    return _table(
        [
            [n, k, *_score(df, y, s, m, boot, rng, block)]
            for n, s in scores.items()
            for k, m in scopes.items()
            if not (n.startswith("current") and k != "all") and not (n.startswith("no job") and "busy" in k)
        ]
    )


def replay_alerts(df, limit_until, budget, lead=("30min", "90min"), quiet="60min", clean="6h", boot=200, seed=0):
    """What would an operator have seen? Alerts for nodes that are normal (and at work, if `busy` is given).

    A slot is scored if the node was seen and normal during the last `clean` hours. An event is the first
    anomalous slot after such a period. A reading counts as available when its slot ends. An alert is in
    time if an event starts between the two `lead` values later; each event counts once. An alert is false
    if every slot up to the end of the lead window was seen and no such event starts, or if the event comes
    too soon. With a slot missing and no event seen, its outcome is `unknown`. The limit is the lowest of up
    to 400 fixed candidates that keeps false alerts within `budget` per 1,000 node-days before `limit_until`;
    it is then frozen. Every candidate is replayed, because a lower limit can give fewer false alerts: an
    earlier alert may silence a false one. `chance` gives the same slots random scores and raises about as
    many alerts under the same rules. `chance_same_times` keeps the time of every alert and draws only its
    node at random among the nodes that could raise an alert then: hits far above it show that the score
    finds the right node, not only the right moment.
    """
    df = _prepare(df, ["node", "time", "label", "score"])
    step = df.groupby("node")["time"].diff().min()
    slot = ((df["time"] - df["time"].min()) / step).round().astype(int).to_numpy()
    lo, hi = (int(np.ceil(pd.Timedelta(x) / step)) for x in lead)
    q, c = int(np.ceil(pd.Timedelta(quiet) / step)), int(np.ceil(pd.Timedelta(clean) / step))
    cut = (pd.Timestamp(limit_until) - df["time"].min()) / step
    node = pd.factorize(df["node"])[0]
    width = slot.max() + hi + c + 2
    key = node * width + slot
    y = df["label"].to_numpy()
    # rows since the last anomaly or gap, counted within the node
    new = np.r_[True, np.diff(key) != 1]
    start = np.maximum.accumulate(np.where(new | y, np.arange(len(key)) + y, 0))
    run = np.arange(len(key)) - start + 1  # normal slots in a row, this one included
    ready = ~y & (run >= c) & df["score"].notna().to_numpy()
    if "busy" in df:
        ready &= df["busy"].to_numpy()
    before = np.r_[0, run[:-1]]
    events = key[y & ~new & (before >= c)]
    score = df["score"].to_numpy(float)

    def run_alerts(mask, limit):
        return follow(key[mask & (score > limit)])

    def follow(alerts):
        hit, sent, false, unknown, raised = set(), 0, 0, 0, []
        quiet_until = -1
        for k in alerts:
            if k < quiet_until:
                continue
            quiet_until, sent = k + q, sent + 1
            raised.append(k)
            i = np.searchsorted(events, k + 1)
            gap = events[i] - k - 1 if i < len(events) else width
            if lo <= gap <= hi:
                hit.add(events[i])  # a repeat for the same event is not false
            elif gap > hi and np.searchsorted(key, k + hi + 2) - np.searchsorted(key, k + 1) <= hi:
                unknown += 1  # a slot of the window was not seen
            else:
                false += 1
        return hit, sent, false, unknown, raised

    fit, test = ready & (slot + hi + 1 < cut), ready & (slot >= cut)
    days = lambda m: m.sum() * (step / pd.Timedelta("1D"))
    allowed = budget * days(fit) / 1000
    levels = np.unique(score[fit])[::-1]
    if not len(levels):
        raise ValueError("no slot can be scored before limit_until")
    deepest = max(int(min(len(levels) - 1, 60 * allowed)), 1) if len(levels) > 1 else 0
    tries = np.unique(np.r_[0, np.round(np.geomspace(1, deepest, 400)).astype(int)]) if deepest else np.array([0])
    a = max(m for m in tries if run_alerts(fit, levels[m])[2] <= allowed)  # score > levels[0] raises no alert
    hit, sent, false, unknown, raised = run_alerts(test, levels[a])
    k = key[test]
    i = np.searchsorted(events, k + 1 + lo)
    after = np.r_[events, np.iinfo(np.int64).max][i]  # first event a timely alert could meet; none left: never
    e = np.where(after <= k + 1 + hi, i, -1)
    reachable = np.unique(e[e >= 0])
    rng = np.random.default_rng(seed)

    def random_hits():
        order, n = rng.permutation(len(k)), sent
        for _ in range(6):  # silence drops some alerts: take more slots until the number fits
            got = follow(np.sort(k[order[:n]]))
            if got[1] == sent or (n >= len(k) and got[1] < sent):
                break
            n = int(np.clip(n + sent - got[1], 1, len(k)))
        return len(got[0])

    chance = [random_hits() for _ in range(boot)] if sent else [0]

    def same_times():  # each alert keeps its slot, its node is drawn among those ready then
        at, ahead = (
            np.asarray(raised, int) % width,
            np.where(e >= 0, events[np.maximum(e, 0)] if len(events) else -1, -1),
        )
        slots = k % width
        order = np.argsort(slots, kind="stable")
        quiet_until, taken, total = {}, set(), 0.0
        for t in np.unique(at):
            here = order[np.searchsorted(slots[order], t) : np.searchsorted(slots[order], t, "right")]
            free = np.array([quiet_until.get(x // width, -1) <= t for x in k[here]])
            good = np.array([x >= 0 and x not in taken for x in ahead[here]])
            batch = np.asarray(raised, int)[at == t]
            total += len(batch) * (free & good).sum() / free.sum()
            quiet_until.update((x // width, t + q) for x in batch)
            taken.update(ahead[here][np.isin(k[here], batch)].tolist())
        return total

    day = {int((x % width) * step / pd.Timedelta("1D")) for x in hit}
    return pd.Series(
        {
            "node_days": days(test),
            "events": len(reachable),
            "alerts": sent,
            "in_time": len(hit),
            "unknown": unknown,
            "days_with_hits": len(day),
            "recall": len(hit) / len(reachable) if len(reachable) else np.nan,
            "false_per_1000_node_days": 1000 * false / max(days(test), 1e-9),
            "chance": float(np.mean(chance)),
            "chance_same_times": same_times(),
            "limit": levels[a],
        }
    )
