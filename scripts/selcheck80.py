# Same check for the last-fifth evaluation of Appendix A: sensors chosen from the first 80% of labelled rows against the whole period.
import sys, tarfile, io, os, json, numpy as np, pyarrow.parquet as pq

for k in sys.argv[1:]:
    out = []
    with tarfile.open(f"work/all/{k}.tar") as tf:
        for m in tf:
            if not m.name.endswith(".parquet") or os.path.basename(m.name) == "388.parquet":
                continue
            t = pq.read_table(io.BytesIO(tf.extractfile(m).read()))
            lab = t["value"].to_numpy().astype(float)
            L = np.isfinite(lab)
            if not L.any():
                continue
            f = [c for c in t.column_names if c not in ("timestamp", "value")]
            ts = t["timestamp"].to_numpy().astype("datetime64[s]")
            cut = np.sort(ts[L])[int(0.8 * L.sum())]
            p = ts < cut
            r = np.array([(lambda b: (b.mean(), b[p].mean()))(np.isnan(t[c].to_numpy().astype("f4"))) for c in f])
            out.append(
                (
                    int(os.path.basename(m.name)[:-8]),
                    len(f),
                    int(((r[:, 0] < 0.5) != (r[:, 1] < 0.5)).sum()),
                    float(np.abs(r[:, 1] - 0.5).min()),
                )
            )
    json.dump(out, open(f"work/strict/log/s80_{k}.json", "w"))
