# labelaudit

Checks what a node-anomaly score measures before you report it. One file, needs numpy and pandas.

```python
import labelaudit as la
la.describe(df)                  # are the labels concentrated on a few days, or on nodes without a job?
la.check_jobs(df)                # is the job table complete? (needs `busy` and `power`)
la.audit(df)                     # detection: all samples / no job / outside machine-wide slots
la.audit_forecast(df, "1h")      # prediction: all / currently normal nodes / nodes at work
la.replay_alerts(df, "2022-05-01", budget=5)   # events caught 30 to 90 min ahead, limit fixed before the date
```

`df` has one row per node and time slot: `node`, `time`, `label` (True = anomalous), `score` (higher = more anomalous), and optionally `busy` (True = a job runs on the node).

How to read the result
- `no job (baseline)` close to your score: the score may only be seeing that the node is empty.
- `no job` near 0.5: the score does not separate anomalous nodes from other empty nodes.
- `current state (baseline)` close to your forecast: the forecast mostly repeats the present.
- `replay_alerts`: compare `in_time` with `chance`, and look at `days_with_hits`. `unknown` counts alerts whose window has a missing slot and no event. Many hits on one day are one incident. `chance_same_times` keeps the time of every alert and draws only its node at random: if `in_time` is no higher, the score found the moment and not the node.
- A missing score ranks as the least anomalous, and `reading is missing` is scored separately, so dropped rows cannot hide.

Limits
- Intervals resample whole weeks (`block="7D"`). With only a few weeks of data they are still unreliable. `block=None` resamples nodes and is usually too narrow.
- Shared slots are computed from the rows you pass in. Pass the whole machine, not one rack.
- Drop periods in which the job records are incomplete, otherwise busy nodes look idle and inflate every `no job` score. `check_jobs` flags such weeks. On Marconi100 a forest's jobless AUC was 0.67 on all weeks and 0.52 on weeks that pass this check. The check uses power itself, so it is not neutral for a low-power score. A second record of finished jobs is a better test when you have one: with it, the same value is 0.60.

Checks: `pytest` (21 tests). On 12 Marconi100 racks `replay_alerts` gives the same node-days and events in time as the paper's own scripts for three models at two budgets, and the same false alerts in five of the six cases (1,320 against 1,349 in the sixth, where tied scores lead to another limit; `scripts/tool_check4.py`). Version 1.1 replays every candidate limit, lists alerts with an unknown outcome, and raises the random alerts under the same rules. On the Marconi100 test part it gives 0.92 / 0.56 / 0.49 for node power, against 0.92 / 0.56 / 0.50 from the paper's own scripts. The last value differs because the paper finds shared slots on the full data and the tool on the rows passed in.
