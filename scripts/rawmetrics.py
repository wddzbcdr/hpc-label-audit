# SR18, stage 0: selected members of the raw monthly archives, reduced to 15-minute statistics per node. Each file is fetched with one range request, reduced and deleted.
# usage: rawmetrics.py record:month metric [...]   needs ls_<month>.txt from tarls.py
import sys, os, json, subprocess, calendar, numpy as np, pyarrow.parquet as pq, pyarrow.compute as pc, pyarrow as pa

rec, m = sys.argv[1].split(":")
LN = np.array(sorted(map(int, json.load(open("work/tarindex.json")))))
ix = np.full(2000, -1)
ix[LN] = np.arange(len(LN))
y, mo = 2000 + int(m[:2]), int(m[3:])
s0 = calendar.timegm((y, mo, 1, 0, 0, 0))
NS = calendar.monthrange(y, mo)[1] * 96
OUT = f"work/rawm/{m}"
os.makedirs(OUT, exist_ok=True)
M = len(LN) * NS
L = {}
for l in open(f"work/ls_{m}.txt"):
    p = l.split(" ")
    if len(p) > 2 and p[2].endswith(".parquet"):
        L.setdefault(p[2].split("metric=")[1].split("/")[0], []).append((int(p[0]), int(p[1]), p[2]))
for x in sys.argv[2:]:
    o = f"{OUT}/{x}.npz"
    if os.path.exists(o) or x not in L:
        if x not in L:
            print("absent", m, x, flush=True)
        continue
    n = np.zeros(M)
    s = np.zeros(M)
    q = np.zeros(M)
    mx = np.full(M, -np.inf)
    l5 = np.zeros(M)
    n5 = np.zeros(M)
    ok = True
    for off, sz, _ in L[x]:
        f = f"work/rawg/{m}_{x}_{os.getpid()}.parquet"
        for k in range(6):
            subprocess.run(
                [
                    "curl",
                    "-sS",
                    "--retry",
                    "5",
                    "--retry-delay",
                    "5",
                    "-r",
                    f"{off + 512}-{off + 511 + sz}",
                    "-o",
                    f,
                    f"https://zenodo.org/api/records/{rec}/files/{m}.tar/content",
                ]
            )
            if os.path.exists(f) and os.path.getsize(f) == sz:
                break
        else:
            ok = False
            print("failed", m, x, flush=True)
            break
        for b in pq.ParquetFile(f).iter_batches(batch_size=1 << 21, columns=["timestamp", "value", "node"]):
            t = b["timestamp"].cast(pa.timestamp("s", tz="UTC"), safe=False).cast(pa.int64()).to_numpy()
            v = b["value"].to_numpy(zero_copy_only=False).astype("f8")
            nd = b["node"]
            d = pc.dictionary_encode(nd)
            w = np.array([int(z) if str(z).isdigit() else 1999 for z in d.dictionary.to_pylist()])[d.indices.to_numpy()]
            r = ix[np.minimum(w, 1999)]
            sl = (t - s0) // 900
            g = (r >= 0) & (sl >= 0) & (sl < NS) & np.isfinite(v)
            k = r[g] * NS + sl[g]
            v = v[g]
            e = (t[g] - s0) % 900 >= 600
            n += np.bincount(k, minlength=M)
            s += np.bincount(k, v, M)
            q += np.bincount(k, v * v, M)
            np.maximum.at(mx, k, v)
            l5 += np.bincount(k[e], v[e], M)
            n5 += np.bincount(k[e], minlength=M)
        os.remove(f)
    if not ok:
        continue
    with np.errstate(all="ignore"):
        a = s / n
        sd = np.sqrt(np.maximum(q / n - a * a, 0))
        l = l5 / n5
        mx[n == 0] = np.nan
    if x.startswith(("bytes_", "mem_", "swap_")):
        a, l, mx = np.log1p(a), np.log1p(l), np.log1p(np.maximum(mx, 0))
        sd = np.log1p(sd)
    big = np.nanmax(mx) > 60000 or "violation" in x or x.endswith("_total") or "pages" in x or x == "boottime"
    F = "f4" if big else "f2"
    np.savez_compressed(
        o[:-4] + ".part",
        **{k: z.reshape(-1, NS).astype(F) for k, z in (("mean", a), ("last", l), ("mx", mx))},
        **({} if big else dict(sd=sd.reshape(-1, NS).astype(F))),
        n=np.minimum(n, 255).reshape(-1, NS).astype("u1"),
    )
    os.rename(o[:-4] + ".part.npz", o)
    print(m, x, int(n.sum()), flush=True)
