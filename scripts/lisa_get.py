import sys, io, os, time

sys.path.insert(0, "scripts")
from rzip import openzip
import pyarrow.parquet as pq, pandas as pd, numpy as np

k, K = int(sys.argv[1]), int(sys.argv[2])
O = "work/lisa/p/"
os.makedirs(O, exist_ok=True)
z = openzip("https://zenodo.org/api/records/13685426/files/prom_table_cleaned.zip/content", 10242740338)
m = sorted(i.filename for i in z.infolist() if i.filename.endswith(".parquet"))
for i, f in enumerate(m):
    if os.path.exists(O + f"{i}.parquet"):
        continue
    if "-s" not in sys.argv:
        try:
            os.close(os.open(f"work/lisa/c{i}", os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        while int([l for l in open("/proc/meminfo") if "MemAvail" in l][0].split()[1]) < 1500000:
            time.sleep(5)
    t = pq.ParquetFile(io.BytesIO(z.read(f)))
    if "-s" in sys.argv:
        print(t.schema_arrow.names)
        print(t.read().to_pandas().iloc[0].to_dict())
        break
    c = ["timestamp", "node", "node_power_usage", "up", "node_load1", "node_boot_time_seconds"]
    d = t.read(columns=c).to_pandas()
    d["b"] = pd.to_datetime(d.timestamp).dt.floor("5min")
    d["p0"] = d.node_power_usage > 0
    d["u0"] = d.up > 0
    a = (
        d.groupby(["node", "b"], observed=True)
        .agg(
            n=("timestamp", "size"),
            p=("node_power_usage", "sum"),
            pn=("p0", "sum"),
            up=("u0", "sum"),
            load=("node_load1", "sum"),
            boot=("node_boot_time_seconds", "max"),
        )
        .reset_index()
    )
    a.to_parquet(O + f"{i}.parquet")
    print(i, len(d), len(a), flush=True)
