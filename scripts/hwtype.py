import pyarrow.parquet as pq, pandas as pd, sys, os

HW = [
    "sys::rvitals",
    "bmc::events",
    "nvidia::memory::replace",
    "nvidia::memory::retirement",
    "memory::phys::total",
    "net::ib::status",
    "dev::raid::status",
]
for f in sys.argv[1:]:
    t = pq.read_table(
        f, columns=["timestamp", "description", "node"], filters=[("value", ">", 0), ("description", "in", HW)]
    ).to_pandas()
    t = t[t.node.astype(str).str.isdigit()]
    t["ts"] = t.timestamp.astype("datetime64[s, UTC]").astype("int64") // 900 * 900
    t["node"] = t.node.astype(int)
    t = t.drop_duplicates(["node", "ts", "description"])[["node", "ts", "description"]]
    t.to_parquet("work/hwt/" + os.path.basename(f))
    print(f[-13:], t.description.value_counts().to_dict(), flush=True)
