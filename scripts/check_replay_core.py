# The compiled replay gives the same alerts as the first version of the code, on real scores and on the reviewer's two-slot case
import sys

sys.path.insert(0, "scripts")
sys.argv = ["x", "main"]
src = open("scripts/replay4.py").read().split("R = {}\nRAW = []")[0]
exec(src)
from replay_core import Replay, KIND

S = Replay("main")
for si in (0, 1, 2):
    for q, r in ((153, 3000), (156, 40000), (158, 9000)):
        m = (b == q) & np.isfinite(P[:, si])
        th = np.sort(P[m, si])[::-1][r]
        A = top(P[:, si], m, th)
        i, d, e = S.run((S.b == q) & (S.P[:, si] > th))
        B = list(zip(S.n[i], S.t[i], KIND[d], e))
        assert len(A) == len(B) and all(
            x[:3] == (y[0], y[1], y[2]) and (x[3] if x[3] is not None else -1) == y[3] for x, y in zip(A, B)
        ), (si, q)
        print(si, q, len(A), "identical")
assert len(S.el) == len(ELIG)
print("events", len(S.el))
