import pyarrow.parquet as pq, glob

for f in sorted(glob.glob("work/raw/*/plugin=slurm_pub/*/*.parquet")):
    d = pq.ParquetFile(f)
    t = d.read_row_group(0).to_pandas().head(2)
    print(f.split("raw/")[1], d.metadata.num_rows, t.to_dict("records")[:1])
