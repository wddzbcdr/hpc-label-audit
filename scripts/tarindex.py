# Index of the labelled nodes: node -> [archive, member, offset, size]. Reads only the archive headers of the 15-minute release.
# Writes work/tarindex.json, which several scripts use as the list of nodes that carry public labels.
import glob, json, os, sys, tarfile

out = sys.argv[1] if len(sys.argv) > 1 else "work/tarindex.json"
index = {}
for p in glob.glob("work/all/*.tar"):
    with tarfile.open(p) as tf:
        for m in tf:
            if m.name.endswith(".parquet"):
                index[os.path.basename(m.name)[:-8]] = [os.path.abspath(p), m.name, m.offset_data, m.size]
json.dump(index, open(out, "w"))
print(len(index), "nodes")
