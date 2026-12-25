import io, urllib.request, zipfile, time


class R(io.RawIOBase):
    def __init__(s, u, n):
        s.u, s.n, s.p, s.b, s.o = u, n, 0, b"", 0

    def seekable(s):
        return True

    def readable(s):
        return True

    def tell(s):
        return s.p

    def seek(s, o, w=0):
        s.p = o if w == 0 else s.p + o if w == 1 else s.n + o
        return s.p

    def get(s, a, b):
        for k in range(8):
            try:
                r = urllib.request.urlopen(urllib.request.Request(s.u, headers={"Range": f"bytes={a}-{b}"}), timeout=60)
                d = r.read()
                if len(d) == b - a + 1:
                    return d
            except Exception as e:
                time.sleep(2 * (k + 1))
        raise IOError("range failed")

    def readinto(s, m):
        k = min(len(m), s.n - s.p)
        if k <= 0:
            return 0
        if not (s.o <= s.p and s.p + k <= s.o + len(s.b)):
            s.o = s.p
            s.b = s.get(s.p, min(s.n, s.p + max(k, 8 << 20)) - 1)
        m[:k] = s.b[s.p - s.o : s.p - s.o + k]
        s.p += k
        return k


def openzip(u, n):
    return zipfile.ZipFile(io.BufferedReader(R(u, n), 1 << 20))
