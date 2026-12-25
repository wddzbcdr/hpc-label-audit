import tarfile, io, numpy as np, pyarrow.parquet as pq
import sys

for k in sys.argv[1:]:
    with tarfile.open(f"work/all/{k}.tar") as tf:
        i = 0
        for m in tf:
            if not m.name.endswith(".parquet"):
                continue
            d = pq.read_table(io.BytesIO(tf.extractfile(m).read())).to_pandas().sort_values("timestamp")
            d0 = d
            f = [c for c in d if c not in ("timestamp", "value")]
            na = d[f].isna().mean(1).values
            z = (d[f] == 0).mean(1).values
            v = d.value.values.astype(float)
            gap = d.timestamp.diff().dt.total_seconds().fillna(900).values > 900
            o = []
            for nm, q in (("norm", v == 0), ("anom", v > 0), ("unl", np.isnan(v))):
                o.append(
                    f"{nm} n={q.sum()} nan={na[q].mean() if q.any() else 0:.3f} zero={z[q].mean() if q.any() else 0:.3f} gapbefore={gap[q].mean() if q.any() else 0:.4f}"
                )
            print(
                k,
                m.name.split("/")[-1],
                len(f),
                "|",
                " | ".join(o),
                "| allconst nan cols",
                int(d[f].isna().all().sum()),
                flush=True,
            )
            i += 1
            if i == 4:
                break
