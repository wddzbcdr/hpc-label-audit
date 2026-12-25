# Summit: events per day (label rows only), read by column ranges
import sys, json, io

sys.path.insert(0, "scripts")
import pyarrow.parquet as pq, pyarrow.compute as pc, pandas as pd, time, urllib.request
from concurrent.futures import ThreadPoolExecutor


class F(io.RawIOBase):
    def __init__(s, u, n):
        s.u, s.n, s.p = u, n, 0

    def readable(s):
        return True

    def seekable(s):
        return True

    def tell(s):
        return s.p

    def seek(s, o, w=0):
        s.p = o if w == 0 else s.p + o if w == 1 else s.n + o
        return s.p

    def read(s, k=-1):
        k = s.n - s.p if k < 0 else min(k, s.n - s.p)
        if k <= 0:
            return b""
        for a in range(6):
            try:
                d = urllib.request.urlopen(
                    urllib.request.Request(s.u, headers={"Range": f"bytes={s.p}-{s.p + k - 1}"}), timeout=60
                ).read()
                if len(d) == k:
                    s.p += k
                    return d
            except Exception as e:
                err = e
                time.sleep(1 + a)
        raise IOError(str(err))


def opn(f):
    return pq.ParquetFile(
        F("https://huggingface.co/datasets/MachaParfait/ClusterWise/resolve/main/" + f["path"], f["size"]),
        pre_buffer=True,
    )


T = [f for f in json.load(open("work/summit/tree.json")) if f["path"].endswith(".parquet")]
if __name__ == "__main__":
    p = opn(T[3])
    md = p.metadata
    print(md.num_rows, md.num_row_groups)
    print(
        [
            (
                md.row_group(0).column(i).path_in_schema,
                md.row_group(0).column(i).physical_type,
                round(sum(md.row_group(r).column(i).total_compressed_size for r in range(md.num_row_groups)) / 1e6, 2),
            )
            for i in range(md.num_columns)
        ],
        flush=True,
    )
    import os

    def one(f):
        c = "work/summit/ev/" + f["path"].split("/")[-1]
        if os.path.exists(c):
            return pd.read_parquet(c)
        p = opn(f)
        O = []
        for r in range(p.metadata.num_row_groups):
            s = p.metadata.row_group(r).column(p.schema_arrow.names.index("label")).statistics
            if s is not None and s.has_min_max and s.max == 0:
                continue
            t = p.read_row_group(r, columns=["label"])
            if not pc.any(pc.greater(t["label"], 0)).as_py():
                continue
            t = p.read_row_group(r, columns=["timestamp", "hostname", "allocation_id", "label", "xid", "node_state"])
            O.append(t.filter(pc.greater(t["label"], 0)).to_pandas())
        x = pd.concat(O) if O else pd.DataFrame({"timestamp": pd.Series([], dtype="datetime64[ms]")})
        x.to_parquet(c)
        return x

    t0 = time.time()
    R = []
    with ThreadPoolExecutor(14) as e:
        for f, x in zip(T, e.map(one, T)):
            if x is not None:
                R.append(x)
            print(f["path"], None if x is None else len(x), round(time.time() - t0), flush=True)
    pd.concat(R).to_parquet("work/summit/ev.parquet")
    print("done")
