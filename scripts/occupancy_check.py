"""Rebuild job occupancy from the raw job tables job by job (no code shared with occ.py) and compare it with occ.npy.
A node is busy in every 15-minute slot that overlaps one of its recorded jobs."""

import ast, glob, json
import numpy as np
import pandas as pd

info = json.load(open("work/occ.json"))
T, begin = info["T"], pd.Timestamp(info["t0"] * 900, unit="s", tz="UTC")
busy = np.zeros((1000, T), bool)
rows = 0
for path in sorted(glob.glob("work/raw/*/plugin=job_table/*/a_0.parquet")):
    d = pd.read_parquet(path, columns=["start_time", "end_time", "nodes"]).dropna()
    first = ((pd.to_datetime(d.start_time, utc=True) - begin).dt.total_seconds() // 900).astype(int).clip(lower=0)
    end = (pd.to_datetime(d.end_time, utc=True) - begin).dt.total_seconds()
    stop = np.ceil(end.astype(float) // 1 / 900).astype(int).clip(upper=T)
    longer = pd.to_datetime(d.end_time, utc=True).dt.floor("s") > pd.to_datetime(d.start_time, utc=True).dt.floor("s")
    for nodes, a, b, use in zip(d.nodes, first, stop, longer):
        if use and a < b:
            for n in ast.literal_eval(nodes) if isinstance(nodes, str) else nodes:
                if int(n) < 1000:
                    busy[int(n), a:b] = True
    rows += len(d)
old = np.unpackbits(np.load("work/occ.npy"), axis=1)[:, :T].astype(bool)
print(rows, "job rows;", int(busy.sum()), "busy node slots; slots that differ:", int((busy != old).sum()))
