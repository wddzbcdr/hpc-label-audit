"""The replay rules on small hand-made cases."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from replay_from_cache import LATE, REPEAT, TIMELY, UNKNOWN, UNMATCHED, false_alerts, pick_threshold, replay


def run(slots, events=(), missing=(), node=None):
    start = np.zeros((2, 60), bool)
    observed = np.ones((2, 60), bool)
    start[0, list(events)] = True
    observed[0, list(missing)] = False
    slots = np.array(slots, dtype=np.int64)
    node = np.zeros(len(slots), np.int64) if node is None else np.array(node, dtype=np.int64)
    return replay(node, slots, start, observed).tolist()


def test_lead_window():
    # an event in slot 20: leads of 30 to 90 minutes are slots 13 to 17
    assert [run([t], [20])[0] for t in range(12, 20)] == [UNMATCHED] + [TIMELY] * 5 + [LATE] * 2


def test_silence_and_single_claim():
    assert run([13, 14, 15, 16, 17], [20]) == [TIMELY, -1, -1, -1, REPEAT]


def test_silence_is_per_node():
    assert run([13, 14], [20], node=[0, 1]) == [TIMELY, UNMATCHED]


def test_missing_label_makes_the_outcome_unknown_unless_an_event_is_seen():
    assert run([10], missing=[14]) == [UNKNOWN]
    assert run([13], [18], missing=[15]) == [TIMELY]
    assert run([10], missing=[30]) == [UNMATCHED]


def test_window_past_the_end_of_the_data_is_unknown():
    assert run([55]) == [UNKNOWN]


def test_lower_threshold_can_give_fewer_false_alerts():
    # the slot at 13 is below the first threshold; once it alerts in time, its silence covers the false alert at 15's place
    start = np.zeros((1, 60), bool)
    start[0, 16] = True
    observed = np.ones((1, 60), bool)
    n, t, p = np.zeros(2, np.int64), np.array([12, 15]), np.array([0.6, 0.9])
    high, low = (false_alerts(replay(n[p > c], t[p > c], start, observed)) for c in (0.7, 0.5))
    assert (high, low) == (1, 0)


def test_threshold_takes_the_lowest_candidate_that_meets_the_target():
    start = np.zeros((1, 60), bool)
    start[0, 16] = True
    observed = np.ones((1, 60), bool)
    n, t, p = np.zeros(4, np.int64), np.array([12, 15, 40, 50]), np.array([0.6, 0.9, 0.3, 0.2])
    # target of zero false alerts: 0.9 alone gives one, 0.9 and 0.6 give none, 0.3 brings one back
    c = pick_threshold(n, t, p, 5760, 0.01, start, observed)
    assert 0.3 <= c < 0.6
