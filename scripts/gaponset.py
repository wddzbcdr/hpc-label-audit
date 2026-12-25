# SR4: how many labelled outages begin behind a hole in the labels, so that the replay cannot count them as events with a known start?
import sys

sys.path.insert(0, "scripts")
from replay_core import *

S = Replay("main", follow=True)
key = S.key[np.isin(S.b, list(FOLDS))]
c = {}
L = []
for a, (x, y) in S.ob.items():
    i = np.flatnonzero(x)
    d = np.diff(i)
    j = np.flatnonzero((d > 1))
    k = i[j]
    kk = a * T + k
    z = key[np.minimum(np.searchsorted(key, kk), len(key) - 1)] == kk
    nx = y[i[j + 1]]
    for g, bad_ in zip(d[j][z] - 1, nx[z]):
        L.append((a, g, bool(bad_)))
D = pd.DataFrame(L, columns=["node", "gap", "bad"])
R = dict(
    events=int(np.isin(BLK[S.el[:, 1] - S.lo - 1], list(FOLDS)).sum()),
    holes=len(D),
    holes_then_anomalous=int(D.bad.sum()),
    gap_slots_median=float(D.gap[D.bad].median()),
    within_2h=int((D.bad & (D.gap <= 8)).sum()),
    holes_short=int((D.gap <= 8).sum()),
)
json.dump(R, open("work/rep/v3/gaponset.json", "w"))
print(R)
