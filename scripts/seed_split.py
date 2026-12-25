# SR8: bring the scores of replay3s.py into the two file formats that replay_core.py reads
import numpy as np, glob, os

for z in (1, 2):
    a = f"work/rep/sd{z}"
    os.makedirs(a, exist_ok=True)
    os.makedirs(a + "_fu", exist_ok=True)
    for f in glob.glob(f"work/rep/seed/{z}/main_*.npz"):
        r = os.path.basename(f)[5:-4]
        d = np.load(f)
        fo = d["fo"]
        np.savez(f"{a}/main_{r}.npz", n=d["n"][fo], t=d["t"][fo], P=d["P"][fo])
        u = np.load(f"work/rep/fu/{r}.npz")
        assert (~fo).sum() == len(u["n"]) and (d["t"][~fo] == u["t"]).all()
        P = np.full((len(u["n"]), 3, 6), np.nan, "f4")
        P[:, 0] = d["P"][~fo]
        np.savez(f"{a}_fu/{r}.npz", n=u["n"], t=u["t"], P=P, nodes=u["nodes"], ob=u["ob"], bad=u["bad"])
        os.remove(f)
