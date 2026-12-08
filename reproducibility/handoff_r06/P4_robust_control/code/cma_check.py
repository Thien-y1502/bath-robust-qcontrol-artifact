"""Post-hoc stronger derivative-free challenger for Paper 4 (iteration DEV1): CMA-ES directly on HEOM.

Motivation: the frozen (1+4)-ES reference got worse with 10x budget, so it is not a credible strong baseline.
CMA-ES (pycma, default population, sigma0 = 0.5, x0 = closed-system pulse) maximises the HEOM CVaR objective on the
4 Theta corners (same objective as the frozen same-budget ES) with (a) the same HEOM budget as the surrogate training
data (148 gate evaluations, seeds 0-2) and (b) 10x that budget (1488 gate evaluations, seeds 0-1). Every final pulse is
verified once on the 25 held-out theta and compared with the frozen CPTP-ME-robust pulses (paired bootstrap over theta).
Usage: python cma_check.py --out RUN_DIR [--workers 4]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import cma
import numpy as np
import pandas as pd
import torch

import p4ctrl as P


def run_cma(thetas, budget, seed, pool, workers):
    k = len(thetas)
    es = cma.CMAEvolutionStrategy(np.r_[np.full(P.NSEG, P.Z0), np.zeros(P.NSEG)].tolist(), P.ES_SIGMA0, {"seed": seed + 1, "verbose": -9})
    used, best, t0 = 0, (-np.inf, None), time.time()
    while used + es.popsize * k <= budget:
        X = es.ask()
        zs = [np.stack([np.array(x[:P.NSEG]), np.array(x[P.NSEG:])], -1) for x in X]
        jobs = [((c, j), thetas[j][0], thetas[j][1], P.u_of(z)) for c, z in enumerate(zs) for j in range(k)]
        res = P.heom_many(jobs, workers, pool)
        F = np.array([[P.gate_fidelity(res[(c, j)][0][:, -1]) for j in range(k)] for c in range(len(zs))])
        obj = P.cvar(torch.tensor(F)).numpy()
        used += len(zs) * k
        es.tell(X, (-obj).tolist())
        i = int(obj.argmax())
        if obj[i] > best[0]:
            best = (float(obj[i]), zs[i])
    return dict(z=best[1].tolist(), heom_obj=best[0], gate_evals=used, heom_runs=4 * used, es_s=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    path = os.path.join(a.out, "cma_pulses.json")
    pulses = json.load(open(path)) if os.path.exists(path) else {}
    corners = P.opt_grid()[[0, 3, 12, 15]]
    with Pool(a.workers) as pool:
        for tag, budget, seeds in (("CMA-same-budget", P.ES_BUDGET, (0, 1, 2)), ("CMA-10x-budget", P.ES_REF_BUDGET, (0, 1))):
            for s in seeds:
                key = f"{tag}|{s}"
                if key in pulses:
                    continue
                pulses[key] = dict(method=tag, seed=s, **run_cma(corners, budget, s, pool, a.workers))
                json.dump(pulses, open(path, "w"), indent=1)
                print(key, round(pulses[key]["heom_obj"], 4), pulses[key]["gate_evals"], f"{pulses[key]['es_s']:.0f}s", flush=True)
        ver = np.load(os.path.join(a.out, "data.npz"))["ver_theta"]
        jobs = [((k, j), ver[j][0], ver[j][1], P.u_of(np.array(v["z"]))) for k, v in pulses.items() for j in range(len(ver))]
        res = P.heom_many(jobs, a.workers, pool)
    rows = [dict(method=k.split("|")[0], seed=int(k.split("|")[1]), theta_idx=j, F=float(P.gate_fidelity(res[(k, j)][0][:, -1]))) for k in pulses for j in range(len(ver))]
    V = pd.concat([pd.read_csv(os.path.join(a.out, "verification.csv")), pd.DataFrame(rows)], ignore_index=True)
    V.to_csv(os.path.join(a.out, "verification_with_cma.csv"), index=False)
    per_seed = V.groupby(["method", "seed"]).F.agg(mean_F="mean", worst_F="min").reset_index()
    summ = per_seed.groupby("method").agg(mean_F=("mean_F", "mean"), worst_F=("worst_F", "mean"), worst_sd=("worst_F", "std"), n=("seed", "count")).sort_values("mean_F", ascending=False)
    inf = V.assign(I=1 - V.F).groupby(["method", "theta_idx"]).I.mean().unstack()
    ours = inf.loc["CPTP-ME-robust"].values
    st = []
    for m in ("CMA-same-budget", "CMA-10x-budget"):
        mu, lo, hi, p = P.paired_boot(inf.loc[m].values - ours)
        st.append(dict(comparator=m, ours_infid=ours.mean(), comp_infid=inf.loc[m].mean(), diff=mu, ci_lo=lo, ci_hi=hi, rel=mu / inf.loc[m].mean(), p=p))
    S = pd.DataFrame(st)
    S["p_holm"] = P.holm(S.p.values)
    S.to_csv(os.path.join(a.out, "cma_stats.csv"), index=False)
    pd.set_option("display.width", 200)
    print(summ.round(4).to_string())
    print(S.round(5).to_string())
    print({k: (v["gate_evals"], round(v["es_s"])) for k, v in pulses.items()})


if __name__ == "__main__":
    main()
