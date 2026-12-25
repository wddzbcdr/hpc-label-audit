# Summit: 10-minute-apart snapshots plus one-minute-before-event samples from the row groups that hold events.
# For each chosen row group: per node and minute, mean of 6 GPU powers, 2 CPU powers, 6 GPU core temps, CPU mean temps, job id, label.
import sys, json, os

sys.path.insert(0, "scripts")
from sm_ev import opn, T
import pandas as pd, numpy as np
from concurrent.futures import ThreadPoolExecutor

G = ["p0_gpu0_power", "p0_gpu1_power", "p0_gpu2_power", "p1_gpu0_power", "p1_gpu1_power", "p1_gpu2_power"]
C = G + ["p0_power", "p1_power"] + [f"gpu{i}_core_temp" for i in range(6)] + ["p0_temp_mean", "p1_temp_mean"]
os.makedirs("work/summit/rg", exist_ok=True)
D = {f["path"].split("/")[-1][:-8]: f for f in T}


def one(a):
    d, r = a
    o = f"work/summit/rg/{d}_{r}.parquet"
    if os.path.exists(o):
        return
    t = opn(D[d]).read_row_group(r, columns=["timestamp", "hostname", "allocation_id"] + C).to_pandas()
    t["m"] = t.timestamp.values.astype("datetime64[m]").astype("int64")
    t["hostname"] = t.hostname.astype("category")
    t[C] = t[C].astype("f4")
    g = t.groupby(["hostname", "m"], observed=True)
    x = g[C].mean()
    x["alloc"] = g.allocation_id.max()
    x.reset_index().to_parquet(o + ".tmp")
    os.rename(o + ".tmp", o)


if __name__ == "__main__":
    P = json.load(open("work/summit/plan.json"))[int(sys.argv[1]) :: 3]
    with ThreadPoolExecutor(3) as e:
        for i, _ in enumerate(e.map(one, P)):
            print(i, flush=True)
