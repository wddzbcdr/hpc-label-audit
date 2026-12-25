# all raw months available: per month, agreement of the public label with the scheduler check, drain share, hardware-sensor overlap -> one table
import json, glob, re

for f in sorted(glob.glob("results/nagios_*.json")):
    d = json.load(open(f))
    c = d["checks"]
    rv = c.get("1|sys::rvitals", {})
    print(
        d["month"],
        "anom",
        d["anom"],
        "shared",
        round(d["shared"] / d["anom"], 2),
        "jaccard",
        c["1|batchs::client::state"]["jaccard"],
        "drain iso",
        round(d["drained_of_isolated"], 3),
        "drain shared",
        round(d["drained_of_shared"], 3),
        "rvitals->label",
        round(rv.get("p_label", 0), 3),
    )
