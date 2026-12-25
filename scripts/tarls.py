import urllib.request, sys, tarfile, time

rec, m = sys.argv[1].split(":")
u = f"https://zenodo.org/api/records/{rec}/files/{m}.tar/content"


def rng(a, b):
    for k in range(8):
        try:
            r = urllib.request.urlopen(urllib.request.Request(u, headers={"Range": f"bytes={a}-{b}"}), timeout=60)
            assert r.status == 206
            return r.read(), r.headers["Content-Range"]
        except Exception as e:
            time.sleep(3 * (k + 1))


off = 0
long = None
o = open(f"work/ls_{m}.txt", "w")
while True:
    h, cr = rng(off, off + 1535)
    b = h[:512]
    if b == b"\0" * 512:
        break
    t = tarfile.TarInfo.frombuf(b, "utf-8", "replace")
    d = h[512 : 512 + t.size]
    if t.type == b"L":
        long = d.rstrip(b"\0").decode()
    elif t.type == b"x":
        for l in d.decode(errors="replace").split("\n"):
            if " path=" in l:
                long = l.split(" path=")[1]
    else:
        print(off, t.size, long or t.name, cr, file=o, flush=True)
        long = None
    off += 512 + (t.size + 511) // 512 * 512
print("done", file=o)
