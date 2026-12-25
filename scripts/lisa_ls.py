import sys

sys.path.insert(0, "scripts")
from rzip import openzip

z = openzip("https://zenodo.org/api/records/13685426/files/prom_table_cleaned.zip/content", 10242740338)
m = [i for i in z.infolist() if i.filename.endswith(".parquet")]
print(len(m), [(i.filename[-60:], i.file_size >> 20, i.compress_size >> 20) for i in m[:3]])
