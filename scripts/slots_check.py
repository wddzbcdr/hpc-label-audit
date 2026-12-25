"""Rebuild labels, machine-wide slots, scorable slots and new events from the public Zenodo files with pandas only,
from the wording of Section 3, and compare them with the released cache. Shares no code with replay_lib.py.
Taken as given: job occupancy per slot (occ.npy) and the list of weeks with a complete job table (quality2.parquet)."""

import glob, io, json, os, sys, tarfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

info = json.load(open("work/occ.json"))
T = info["T"]
grid = pd.date_range(pd.Timestamp(info["t0"] * 900, unit="s", tz="UTC"), periods=T, freq="15min")


def rack(path):
    out = {}
    jobs = np.load("work/occ.npy", mmap_mode="r")
    with tarfile.open(path) as tf:
        for m in tf:
            if not m.name.endswith(".parquet") or os.path.basename(m.name) == "388.parquet":
                continue
            node = int(os.path.basename(m.name)[:-8])
            d = pd.read_parquet(io.BytesIO(tf.extractfile(m).read()), columns=["timestamp", "value"])
            label = pd.Series(d["value"].astype(float).values, index=pd.to_datetime(d["timestamp"], utc=True))
            label = label[~label.index.duplicated(keep="last")].reindex(grid)
            observed = label.notna()
            anomalous = label > 0
            normal = observed & ~anomalous
            six_hours = normal.rolling(24).sum() == 24  # this slot and the 23 before it
            busy = np.unpackbits(np.asarray(jobs[node]))[:T].astype(bool)
            event = anomalous & six_hours.shift(1, fill_value=False)
            out[node] = [np.packbits(x) for x in (observed, anomalous, six_hours & busy, event)]
    return out


if __name__ == "__main__":
    files = glob.glob("work/all/*.tar")
    with ProcessPoolExecutor(1) as ex:
        got = {k: v for r in ex.map(rack, files) for k, v in r.items()}
    np.savez(
        "work/strict/slots_check.npz",
        nodes=np.array(sorted(got)),
        bits=np.stack([np.stack(got[k]) for k in sorted(got)]),
    )
    print(len(got), "nodes")
