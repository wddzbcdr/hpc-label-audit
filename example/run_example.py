"""From raw monitoring records to the public label, on one rack of Marconi100 and three days (14 to 16 March 2022).

Builds the label from the raw scheduler check, compares it with the published label, and lists the outages with their
cause flags. The output is compared with expected.json. Run from the root of the repository: python example/run_example.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
SLOT = pd.Timedelta(minutes=15)

raw = pd.read_csv(HERE / "raw_checks.csv", parse_dates=["timestamp"])
public = pd.read_csv(HERE / "public_labels.csv", parse_dates=["timestamp"])
raw["timestamp"] = raw.timestamp.dt.floor("15min")

# 1. the label is one check: can the scheduler use the node?
state = raw[raw.description == "batchs::client::state"].sort_values("value").drop_duplicates(["node", "timestamp"], keep="last")
table = public.merge(state[["node", "timestamp", "value", "nagiosdrained"]], on=["node", "timestamp"], how="outer", suffixes=("", "_raw"))
both = table[table.value.notna() & table.value_raw.notna()]
differ = int(((both.value > 0) != (both.value_raw > 0)).sum())

# 2. outages: runs of anomalous slots of one node, with the operator-drain flag of the same record
bad = both[both.value > 0].sort_values(["node", "timestamp"])
start = (bad.node != bad.node.shift()) | (bad.timestamp.diff() != SLOT)
bad = bad.assign(run=start.cumsum())
outages = [
    dict(
        node=int(g.node.iloc[0]),
        first_slot=g.timestamp.iloc[0].strftime("%Y-%m-%d %H:%M"),
        slots=len(g),
        drained_slots=int((g.nagiosdrained == 1).sum()),
        drained_at_start=bool(g.nagiosdrained.iloc[0] == 1),
    )
    for _, g in bad.groupby("run")
]
result = dict(
    nodes=int(public.node.nunique()),
    slots_with_both=len(both),
    slots_without_label=int(public.value.isna().sum()),
    slots_without_raw_check=int(table.value_raw.isna().sum()),
    slots_that_differ=differ,
    anomalous_slots=len(bad),
    most_nodes_down_in_one_slot=int(bad.groupby("timestamp").node.nunique().max()),
    outages=outages,
)
print(json.dumps(result, indent=1))
expected = HERE / "expected.json"
if "--write" in sys.argv:
    expected.write_text(json.dumps(result, indent=1) + "\n")
elif json.loads(expected.read_text()) != result:
    sys.exit("the result differs from expected.json")
