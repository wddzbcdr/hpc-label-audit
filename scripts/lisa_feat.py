# Lisa: 15-minute means of all node-level sensors, one file per archive member
import sys, io, os, struct, zlib, zipfile

sys.path.insert(0, "scripts")
from concurrent.futures import ThreadPoolExecutor
from rzip import openzip, R
import pyarrow.parquet as pq, pandas as pd, numpy as np

U, NB = "https://zenodo.org/api/records/13685426/files/prom_table_cleaned.zip/content", 10242740338
k, K = int(sys.argv[1]), int(sys.argv[2])
O = "work/lisaf/"
C = "node_power_usage up node_load1 node_load15 node_ambient_temp node_hwmon_temp_celsius_min node_hwmon_temp_celsius_mean node_hwmon_temp_celsius_max node_thermal_zone_temp_max node_memory_MemFree_bytes node_memory_Active_bytes node_memory_Dirty_bytes node_procs_running node_procs_blocked node_rapl_package_power_sum node_network_transmit_bytes_total_sum_delta node_network_receive_bytes_total_sum_delta node_disk_written_bytes_total_sum_delta node_disk_read_bytes_total_sum_delta node_context_switches_total node_intr_total node_boot_time_seconds".split()
z = openzip(U, NB)
m = sorted((i for i in z.infolist() if i.filename.endswith(".parquet")), key=lambda i: i.filename)


def one(i):
    if i % K != k or os.path.exists(O + f"{i}.parquet"):
        return
    e = m[i]
    b = R(U, NB).get(
        e.header_offset,
        e.header_offset + 30 + 65536 + e.compress_size if e.header_offset + 66000 + e.compress_size < NB else NB - 1,
    )
    a, c = struct.unpack("<HH", b[26:30])
    d = b[30 + a + c : 30 + a + c + e.compress_size]
    if e.compress_type == 8:
        d = zlib.decompress(d, -15)
    assert zlib.crc32(d) == e.CRC, f"crc {i}"
    d = pq.read_table(io.BytesIO(d), columns=["timestamp", "node"] + C).to_pandas()
    d["t"] = pd.to_datetime(d.timestamp).astype("datetime64[s]").astype("int64") // 900
    d.loc[~(d.node_power_usage > 0), "node_power_usage"] = np.nan
    d["node"] = d.node.astype(str)
    g = d.drop(columns="timestamp").groupby(["node", "t"])
    a = g[C].mean().astype("f4")
    a["node_boot_time_seconds"] = g.node_boot_time_seconds.max()
    a["n"] = g.size()
    a.reset_index().to_parquet(O + f"{i}.tmp")
    os.rename(O + f"{i}.tmp", O + f"{i}.parquet")


with ThreadPoolExecutor(2) as p:
    list(p.map(one, range(len(m))))
print("done", k)
