# fetch only the nagios member(s) of a remote monthly tar with HTTP ranges, walking the tar headers
import urllib.request, sys, tarfile, os, time

KEY = sys.argv[2]
rec, m = sys.argv[1].split(":")
u = f"https://zenodo.org/api/records/{rec}/files/{m}.tar/content"


def rng(a, b):
    for k in range(8):
        try:
            r = urllib.request.urlopen(urllib.request.Request(u, headers={"Range": f"bytes={a}-{b}"}), timeout=60)
            assert r.status == 206
            return r
        except Exception as e:
            print("retry", e, flush=True)
            time.sleep(3 * (k + 1))
    raise SystemExit("range failed")


ck = f"work/tps_{m}.off"
off = int(open(ck).read()) if os.path.exists(ck) else 0
n = 0
long = None
got = 0
buf = b""
bo = 0
W = 512


def hdr(o):
    global buf, bo
    if not (bo <= o and o + 512 <= bo + len(buf)):
        buf = rng(o, o + W - 1).read()
        bo = o
    return buf[o - bo : o - bo + 512]


while True:
    h = hdr(off)
    n += 1
    if h == b"\0" * 512:
        break
    t = tarfile.TarInfo.frombuf(h, "utf-8", "replace")
    size = (t.size + 511) // 512 * 512
    name = long or t.name
    long = None
    if t.type in (b"L", b"x"):
        d = rng(off + 512, off + 511 + t.size).read()
        if t.type == b"L":
            long = d.rstrip(b"\0").decode()
        else:
            for l in d.decode(errors="replace").split("\n"):
                if " path=" in l:
                    long = l.split(" path=")[1]
    elif t.isfile() and KEY in name:
        name = os.path.normpath(name).lstrip("/")
        assert ".." not in name.split("/")
        p = "work/raw/" + name
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            pos = 0
            while pos < t.size:
                r = rng(off + 512 + pos, off + 511 + t.size)
                try:
                    while c := r.read(1 << 20):
                        f.write(c)
                        pos += len(c)
                except Exception as e:
                    print("cut", pos, e)
        print("got", name, t.size, flush=True)
        got += 1
    elif got and "slurm_pub" not in name:
        break
    W = 1 << 20 if size < 200000 else 512
    if n % 50 == 0:
        print(m, n, off >> 20, "MB", name, flush=True)
    if not long:
        open(ck, "w").write(str(off + 512 + size))
    off += 512 + size
print("done", m, "headers", n, flush=True)
