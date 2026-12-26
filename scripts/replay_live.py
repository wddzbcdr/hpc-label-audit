# SR22: the main replay with choices of weeks that use the past only.
# 'prev_mask': the week before passed the rule, and the 36-hour mask of the paper is kept (as in replay_weeks.py, a check).
# 'prev_past': the week before passed, and a slot is left out if fewer than 1% of the nodes had a job in each of the last 96 slots.
# 'prev_none': the week before passed, no mask at all.  'all_none': every week with a job table, no mask.
import sys

sys.path.insert(0, "scripts")
import replay_weeks as RW
from replay_weeks import *

real_glob = glob.glob


def one_mode(mode):
    base = {"prev_mask": "prev", "prev_past": "all", "prev_none": "all", "all_none": "all"}[mode]
    if mode != "prev_mask":  # add the scores of the masked slots
        glob.glob = lambda p: real_glob(p) + (real_glob("work/rep/masked/*.npz") if "rep/wk" in p else [])
    keep_build = RW.build

    def build(_):
        S = keep_build(base)
        if mode in ("prev_past", "prev_none"):
            d = pd.read_parquet("work/quality2.parquet").set_index("week")
            ok = d.index[(d.share <= 0.05) & (d.ev >= 100) & (d.n >= 500)]
            k = np.isin(WK[S.t] - 1, ok)
            if mode == "prev_past":
                c = np.r_[0, np.cumsum(OCC_SHARE < 0.01)]
                i = np.arange(T)
                k &= ~((c[i + 1] - c[np.maximum(i + 1 - 96, 0)]) == 96)[S.t]
            S.n, S.t, S.P, S.op = S.n[k], S.t[k], S.P[k], S.op[k]
            S.b = BLK[S.t]
            S.key = S.n * T + S.t
            q = S.E[S.E[:, 1] > 8]
            S.el = q[S.can(q[:, 0], q[:, 1])]
        return S

    RW.build = build
    return mode, RW.one(mode)[1]


OCC_SHARE = np.unpackbits(np.load("work/occ.npy"), axis=1)[:, :T].mean(0)  # as in quality.py
if __name__ == "__main__":
    m = sys.argv[1]
    r = one_mode(m)[1]
    json.dump(r, open(f"work/rep/v3/live_{m}.json", "w"), indent=1)
    print(m, json.dumps(r))
