import numpy as np, pandas as pd, pytest
from sklearn.metrics import roc_auc_score
import labelaudit as la


def world(seed=0, nodes=30, slots=2000):
    """Drained nodes are idle and labelled; the score is power, which only reflects idleness."""
    r = np.random.default_rng(seed)
    t = pd.date_range("2024-01-01", periods=slots, freq="15min")
    out = []
    for n in range(nodes):
        lab = np.zeros(slots, bool)
        lab[500:560] = True  # machine-wide event
        a = 900 + 20 * n
        lab[a : a + 30] = True  # own event
        busy = (r.random(slots) < 0.7) & ~lab
        out.append(
            pd.DataFrame(dict(node=n, time=t, label=lab, busy=busy, score=-(busy * 100 + r.normal(0, 5, slots))))
        )
    return pd.concat(out, ignore_index=True)


def get(t, score, samples):
    return t[(t.score == score) & (t.samples == samples)].iloc[0]


def test_auc_matches_sklearn_with_ties():
    r = np.random.default_rng(1)
    y = r.random(500) < 0.2
    s = r.integers(0, 5, 500)
    assert la.auc(y, s) == pytest.approx(roc_auc_score(y, s))
    assert np.isnan(la.auc(np.zeros(5), np.arange(5)))


def test_idleness_only_score_drops_to_chance():
    t = la.audit(world())
    assert get(t, "score", "all").auc > 0.8 and abs(get(t, "score", "no job").auc - 0.5) < 0.06


def test_real_signal_survives():
    d = world()
    d["score"] = d["score"] + 500 * d["label"]
    assert get(la.audit(d), "score", "no job, not shared").auc == 1


def test_shared_slots_and_describe():
    d = world()
    s = la.shared_slots(d)
    assert len(s) >= 60 and pd.Timestamp("2024-01-01") + 500 * pd.Timedelta("15min") in s
    x = la.describe(d)
    assert x.onsets == 60 and x.busy_if_anomalous == 0


def test_forecast_target_and_persistence():
    t = la.audit_forecast(world(), "1h")
    assert get(t, "current state (baseline)", "all").auc > 0.9
    assert abs(get(t, "score", "now normal").auc - 0.5) < 0.1


def test_forecast_label_against_brute_force():
    r = np.random.default_rng(3)
    T = pd.date_range("2024-01-01", periods=300, freq="15min")
    keep = r.random(300) < 0.8
    lab = r.random(300) < 0.1
    d = pd.DataFrame(dict(node=0, time=T[keep], label=lab[keep]))
    tt = d.time.to_numpy()
    y = np.array([((tt > a) & (tt <= a + np.timedelta64(60, "m")) & d.label.to_numpy()).any() for a in tt])
    d["score"] = y.astype(float)  # a perfect forecast must score 1
    la.MIN_POS, old = 1, la.MIN_POS
    try:
        assert get(la.audit_forecast(d, "1h"), "score", "all").auc == 1
    finally:
        la.MIN_POS = old


def test_missing_scores_rank_lowest_and_are_reported():
    d = world()
    d.loc[d.label, "score"] = np.nan
    t = la.audit(d)
    assert get(t, "reading is missing", "all").auc == 1 and get(t, "score", "all").auc == 0


@pytest.mark.parametrize("bad", ["dup", "nan", "col"])
def test_bad_input_is_refused(bad):
    d = world(nodes=2, slots=600)
    if bad == "dup":
        d = pd.concat([d, d.iloc[:1]])
    if bad == "nan":
        d["busy"] = d["busy"].astype(object)
        d.loc[3, "busy"] = None
    if bad == "col":
        d = d.drop(columns="score")
    with pytest.raises(ValueError):
        la.audit(d)


def test_weighted_auc_equals_repeating_the_samples():
    r = np.random.default_rng(5)
    y = r.random(400) < 0.3
    s = r.integers(0, 9, 400) / 3
    b = np.repeat(np.arange(4), 100)
    w = np.array([[1, 1, 1, 1], [2, 0, 1, 1.0]])
    got = la._weighted_auc(y, s, b, w)
    i = np.r_[np.arange(100), np.arange(100), np.arange(200, 400)]
    assert got == pytest.approx([roc_auc_score(y, s), roc_auc_score(y[i], s[i])])


def test_weekly_blocks_are_wider_when_nodes_fail_together():
    r = np.random.default_rng(6)
    d = world()
    wk = (d.time - d.time.min()) // pd.Timedelta("7D")
    d["label"] = False
    for n in range(30):
        d.loc[(d.node == n) & (d.index % 2000 % 672 < 40), "label"] = True  # every week
    d["score"] = r.normal(0, 1, len(d)) + d.label * wk.map({0: 0, 1: 1, 2: 3}).astype(float)
    a, b = la.audit(d), la.audit(d, block=None)
    f = lambda t: get(t, "score", "all").high - get(t, "score", "all").low
    assert f(a) > 2 * f(b)


def test_check_jobs_finds_the_week_with_missing_jobs():
    r = np.random.default_rng(7)
    d = world(nodes=10)
    wk = ((d.time - d.time.min()) // pd.Timedelta("7D")).to_numpy()
    d["label"] = False
    busy = r.random(len(d)) < 0.5
    d["power"] = np.where(busy, 800, 400) + r.normal(0, 5, len(d))
    d["busy"] = busy & (wk != 1)
    got = la.check_jobs(d)
    k = got.high_power_share
    assert got.samples.sum() == (~d.busy).sum() and k.max() > 0.3 and k.min() < 0.01
    assert (k > 0.01).sum() <= 2  # the bad week can straddle two calendar bins


def test_check_jobs_needs_job_and_power_columns():
    with pytest.raises(ValueError):
        la.check_jobs(world(nodes=2, slots=600).drop(columns="busy", errors="ignore"))


def warned(lead_slots, nodes=20, slots=3000, seed=8):
    """One own event per node in each half; the score jumps `lead_slots` before it."""
    r = np.random.default_rng(seed)
    t = pd.date_range("2024-01-01", periods=slots, freq="15min")
    out = []
    for n in range(nodes):
        lab = np.zeros(slots, bool)
        s = r.random(slots)
        for a in (500 + 31 * n, 2000 + 31 * n):
            lab[a : a + 20] = True
            s[a - 1 - lead_slots] += 5
        out.append(pd.DataFrame(dict(node=n, time=t, label=lab, busy=True, score=s)))
    return pd.concat(out, ignore_index=True)


HALF = pd.Timestamp("2024-01-01") + 1500 * pd.Timedelta("15min")


def test_replay_counts_only_alerts_with_enough_lead():
    good, late, early = (la.replay_alerts(warned(k), HALF, 5) for k in (3, 1, 9))
    assert good.events == 20 and good.in_time == 20 and good.recall == 1 and good.chance < 2
    assert late.in_time == 0 and early.in_time == 0


def test_replay_keeps_the_budget_on_the_limit_period_and_near_it_later():
    d = warned(3)
    d["score"] = np.random.default_rng(9).random(len(d))
    x = la.replay_alerts(d, HALF, 50)
    assert 20 < x.false_per_1000_node_days < 100


def test_replay_ignores_gaps_repeats_and_nodes_without_a_job():
    d = warned(3)
    gap = d[
        ~((d.node == 0) & d.time.between(HALF, HALF + pd.Timedelta("20D")))
    ]  # node 0 is not observed around its event
    assert la.replay_alerts(gap, HALF, 5).events == 19
    d2 = d.copy()
    k = d2.index[(d2.score > 4)] + 1
    d2.loc[k, "score"] += 5  # a second alert for the same event
    assert la.replay_alerts(d2, HALF, 5).in_time == 20 and la.replay_alerts(d2, HALF, 5, quiet="15min").in_time == 20
    d["busy"] = d.node > 4
    assert la.replay_alerts(d, HALF, 5).events == 15


def test_replay_tries_every_candidate_because_a_lower_limit_can_give_fewer_false_alerts():
    d = warned(3)
    d["score"] = 0.0
    t0 = d.time.min()
    at = lambda n, k, v: d.__setitem__(
        "score", d.score.where(~((d.node == n) & (d.time == t0 + k * pd.Timedelta("15min"))), v)
    )
    for n in range(20):
        at(n, 500 + 31 * n - 1, 0.9)
        at(n, 500 + 31 * n - 4, 0.6)  # .9 alone is late and false; .6 comes in time and silences it
    x = la.replay_alerts(d, HALF, 1)
    assert x.limit < 0.6
    for n in range(20):
        at(n, 2000 + 31 * n - 4, 0.6)
    assert la.replay_alerts(d, HALF, 1).in_time == 20


def test_replay_lists_alerts_with_an_unknown_outcome():
    d = warned(3)
    t0 = d.time.min()
    k = 2900
    d.loc[(d.node == 0) & (d.time == t0 + k * pd.Timedelta("15min")), "score"] = 9
    x = la.replay_alerts(d, HALF, 5)
    hole = d[~((d.node == 0) & (d.time == t0 + (k + 2) * pd.Timedelta("15min")))]
    y = la.replay_alerts(hole, HALF, 5)
    assert x.unknown == 0 and y.unknown == 1 and y.in_time == x.in_time == 20


def test_replay_without_any_event_still_counts_false_alerts():
    t = pd.date_range("2024-01-01", periods=192, freq="15min")
    d = pd.DataFrame({"node": 0, "time": t, "label": 0, "score": 0.0, "busy": True})
    x = la.replay_alerts(d, t[96], 5)
    assert x.events == x.alerts == 0 and np.isnan(x.recall)
    d.loc[100, "score"] = d.loc[30, "score"] = 1.0
    x = la.replay_alerts(d, t[96], 11000)
    assert x.alerts >= 1 and x.false_per_1000_node_days > 0 and x.in_time == 0 and x.chance == 0


def test_replay_tells_the_right_node_from_the_right_moment():
    x = la.replay_alerts(warned(3), HALF, 5)
    assert x.in_time == 20 and x.chance_same_times < 4  # one node fails at a time and is picked
    t = pd.date_range("2024-01-01", periods=3000, freq="15min")
    d = pd.concat(
        [pd.DataFrame({"node": n, "time": t, "label": 0, "score": 0.0}) for n in range(20)], ignore_index=True
    )
    k = d.index % 3000
    d.loc[k == 2500, "label"] = 1
    d.loc[(k == 2496) & (d.node < 6), "score"] = 1.0
    d.loc[(k == 700) & (d.node == 0), "score"] = 0.5
    x = la.replay_alerts(d, HALF, 5)
    assert x.in_time == 6 and abs(x.chance_same_times - 6) < 1e-9  # all fail together: any node would do
