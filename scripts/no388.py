# Run a pilot script on the archives with the discovery node 388 left out: python3 no388.py script.py args...
import sys, tarfile, runpy

_g = tarfile.TarFile.getmembers
_n = tarfile.TarFile.next


def nx(s):
    m = _n(s)
    while m is not None and m.name.split("/")[-1] == "388.parquet":
        m = _n(s)
    return m


tarfile.TarFile.next = nx
tarfile.TarFile.getmembers = lambda s: [m for m in _g(s) if not m.name.split("/")[-1] == "388.parquet"]
tarfile.TarFile.__iter__ = lambda s: iter(s.getmembers())
sys.argv = sys.argv[1:]
sys.path.insert(0, "scripts")
runpy.run_path(sys.argv[0], run_name="__main__")
