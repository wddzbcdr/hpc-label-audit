# Events that the three lead windows share, and the lead of late alerts (rules of plan SR4)
import sys

sys.path.insert(0, "scripts")
from replay_core import *

el = {}
for w in WIN:
    S = Replay(w, follow=True)
    el[w] = {(int(a), int(k)): bool(s) for a, k, s in S.el if BLK[k - S.lo - 1] in FOLDS}
    del S
R = dict(win={w: len(v) for w, v in el.items()})
m, l = set(el["main"]), set(el["long"])
R["long_not_main"] = len(l - m)
R["main_not_long"] = len(m - l)
R["long_not_main_shared"] = float(np.mean([el["long"][x] for x in l - m]))
O = np.unpackbits(np.load("work/occ.npy"), axis=1)
R["long_not_main_nojob_in_last_30_90"] = float(np.mean([not O[a, k - 7 : k - 2].any() for a, k in l - m]))
D = pd.read_parquet("work/rep/v3/alerts_main.parquet")
d = D[(D.set == "B") & (D.bud == 5) & (D.kind == "late")]
dy = pd.to_datetime((d.ev.astype(int) + t0) * 900, unit="s").dt.date.value_counts()
R["late_B_5"] = {str(k): int(v) for k, v in (d.lead * 15).value_counts().items()}
R["late_B_5_top_day"] = [str(dy.index[0]), int(dy.iloc[0])]
json.dump(R, open("work/rep/v3/replay_windows.json", "w"), indent=1)
print(R)
