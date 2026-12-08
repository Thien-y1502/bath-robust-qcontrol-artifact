"""DEV1 independent confirmation for Paper 4: every frozen pulse (incl. the post-hoc CMA-ES pulses) is verified once
on a fresh draw of 25 bath parameters (seed 777, same box), generated after the DEV1 entry.
Usage: python confirm_fresh.py --out RUN_DIR [--workers 4]"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import p4ctrl as P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    st = json.load(open(os.path.join(a.out, "state.json")))
    pulses = {k: v for k, v in st["pulses"].items()}
    pulses.update(json.load(open(os.path.join(a.out, "cma_pulses.json"))))
    Z = np.load(os.path.join(a.out, "data.npz"))
    z0 = np.zeros((P.NSEG, 2))
    z0[:, 0] = P.Z0
    U = {k: P.u_of(np.array(v["z"])) for k, v in pulses.items()}
    U["Best-of-data|0"] = Z["train_u"][int(np.argmax(Z["train_F"]))]
    U["Closed-system|0"] = P.u_of(z0)
    rng = np.random.default_rng(777)
    th = np.stack([rng.uniform(*P.LAM, P.N_VER), rng.uniform(*P.GAM, P.N_VER)], -1)
    res = P.heom_many([((k, j), th[j][0], th[j][1], U[k]) for k in U for j in range(len(th))], a.workers)
    rows = [dict(method=k.split("|")[0], seed=int(k.split("|")[1]), theta_idx=j, F=float(P.gate_fidelity(res[(k, j)][0][:, -1]))) for k in U for j in range(len(th))]
    V = pd.DataFrame(rows)
    V.to_csv(os.path.join(a.out, "confirm_fresh_verification.csv"), index=False)
    ps = V.groupby(["method", "seed"]).F.agg(mean_F="mean", worst_F="min").reset_index()
    summ = ps.groupby("method").agg(mean_F=("mean_F", "mean"), worst_F=("worst_F", "mean"), n=("seed", "count")).sort_values("mean_F", ascending=False)
    inf = V.assign(I=1 - V.F).groupby(["method", "theta_idx"]).I.mean().unstack()
    ours = inf.loc["CPTP-ME-robust"].values
    st_rows = []
    for m in inf.index:
        if m == "CPTP-ME-robust":
            continue
        mu, lo, hi, p = P.paired_boot(inf.loc[m].values - ours)
        st_rows.append(dict(comparator=m, ours_infid=ours.mean(), comp_infid=inf.loc[m].mean(), diff=mu, ci_lo=lo, ci_hi=hi, rel=mu / inf.loc[m].mean(), p=p))
    S = pd.DataFrame(st_rows)
    S["p_holm"] = P.holm(S.p.values)
    S.to_csv(os.path.join(a.out, "confirm_fresh_stats.csv"), index=False)
    pd.set_option("display.width", 200)
    print(summ.round(4).to_string())
    print(S.round(5).to_string())


if __name__ == "__main__":
    main()
