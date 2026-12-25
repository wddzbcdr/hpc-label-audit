# SR1, fast check: is the sensor set chosen from past rows the same as the set chosen from the whole period, for every node and test block?
import sys, tarfile, io, os, json, numpy as np, pyarrow.parquet as pq

for k in sys.argv[1:]:
    out = []
    with tarfile.open(f"work/all/{k}.tar") as tf:
        for m in tf:
            if not m.name.endswith(".parquet") or os.path.basename(m.name) == "388.parquet":
                continue
            t = pq.read_table(io.BytesIO(tf.extractfile(m).read()))
            lab = t["value"].to_numpy()
            if not np.isfinite(lab.astype(float)).any():
                continue
            f = [c for c in t.column_names if c not in ("timestamp", "value")]
            ts = t["timestamp"].to_numpy().astype("datetime64[s]").astype("datetime64[M]").astype(int) // 4
            M = np.stack([np.isnan(t[c].to_numpy().astype("f4")) for c in f], 1)
            full = M.mean(0) < 0.5
            n = int(os.path.basename(m.name)[:-8])
            for q in range(153, 159):
                p = ts < q
                if p.any() and (ts == q).any():
                    s = M[p].mean(0) < 0.5
                    out.append((n, q, int(s.sum()), int((s != full).sum()), float(np.abs(M[p].mean(0) - 0.5).min())))
    json.dump(out, open(f"work/strict/log/sel_{k}.json", "w"))
