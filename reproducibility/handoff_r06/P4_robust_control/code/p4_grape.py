"""Paper 4 DEV2: GRAPE through HEOM with exact gradients (strongest exact-model baseline).

The HEOM generator is affine in the controls, L(u) = L0 + u_x Lx + u_y Ly (system Hamiltonian u_x sx + u_y sy enters
every auxiliary density operator linearly), so the three sparse generators are extracted once per bath parameter from
QuTiP's HEOMSolver and the piecewise-constant evolution is integrated with RK4 in torch (complex128, all 16 bath points
batched as one block-diagonal sparse system), giving exact autograd gradients of the CVaR objective.
Optimiser: L-BFGS (strong Wolfe), restarts from the closed-system pulse and from random pulses; same CVaR(0.25) objective
and 4x4 theta grid as the surrogate controllers. The final pulse is verified with the standard p4ctrl.heom.

Stages: check (RK4 vs QuTiP HEOM on a random pulse), opt (seed s), verify.
Optimisation uses HEOM depth 4 (depth convergence ~1e-4 at these couplings); verification uses depth 6 like every method.
Usage: python p4_grape.py --stage check|opt|verify --out RUN_DIR [--seed 0] [--iters 60] [--restarts 2] [--depth 4]
"""
import argparse
import json
import math
import os
import time

import numpy as np
import scipy.sparse as sp
import torch

import p4ctrl as P

torch.set_default_dtype(torch.float64)


def generators(lam, gam, depth):
    import qutip as qt
    from qutip.solver.heom import DrudeLorentzBath, HEOMSolver
    bath = DrudeLorentzBath(qt.sigmaz(), lam=lam, gamma=gam, T=1 / P.BETA, Nk=P.NK)
    _, term = bath.terminator()

    def L_of(H):
        s = HEOMSolver(qt.liouvillian(H) + term, bath, max_depth=depth, options={"progress_bar": False})
        return sp.csr_matrix(s.rhs(0).data.as_scipy() if hasattr(s.rhs(0).data, "as_scipy") else s.rhs(0).full())

    L0 = L_of(0 * qt.sigmax())
    return L0, L_of(qt.sigmax()) - L0, L_of(qt.sigmay()) - L0


def to_torch(M):
    M = M.tocoo()
    return torch.sparse_coo_tensor(np.vstack([M.row, M.col]), M.data.astype(np.complex128), M.shape, check_invariants=False).coalesce()


def block_diag(mats):
    return to_torch(sp.block_diag(mats, format="csr"))


class HEOMBatch:
    """block-diagonal HEOM generators for a list of theta; system state = first 4 entries (column-stacked) of each block."""

    def __init__(self, thetas, depth):
        gens = [generators(l, g, depth) for l, g in thetas]
        self.n = gens[0][0].shape[0]
        self.K = len(thetas)
        self.L0, self.Lx, self.Ly = (block_diag([g[i] for g in gens]) for i in range(3))
        rad = max(float(np.abs(sp.linalg.eigs(g[0] + 2 * g[1] + 2 * g[2], k=1, which="LM", return_eigenvectors=False)[0])) for g in gens)
        seg = P.TG / P.NSEG
        self.sub = int(math.ceil(seg * rad / 2.0))  # RK4 stability margin |lambda| h <= 2
        # blocks are independent, so the 4 tomographic inputs of every theta share the same 4 columns
        X0 = np.zeros((self.K * self.n, 4), dtype=np.complex128)
        for k in range(self.K):
            for j, r in enumerate(P.tomo_states()):
                X0[k * self.n:k * self.n + 4, j] = r.reshape(-1, order="F")  # column-stacked rho
        self.X0 = torch.tensor(X0)

    def final_states(self, u):
        """u [NSEG, 2] (torch, requires grad) -> final system states [K, 4 (inputs), 2, 2]."""
        X = self.X0
        h = P.TG / P.NSEG / self.sub
        for s in range(P.NSEG):
            ux, uy = u[s, 0].to(torch.complex128), u[s, 1].to(torch.complex128)
            f = lambda Y: torch.sparse.mm(self.L0, Y) + ux * torch.sparse.mm(self.Lx, Y) + uy * torch.sparse.mm(self.Ly, Y)
            for _ in range(self.sub):
                k1 = f(X)
                k2 = f(X + 0.5 * h * k1)
                k3 = f(X + 0.5 * h * k2)
                k4 = f(X + h * k3)
                X = X + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out = []
        for k in range(self.K):
            blk = X[k * self.n:k * self.n + 4, :]  # [4 (vec), 4 inputs]
            out.append(blk.T.reshape(4, 2, 2).transpose(-1, -2))  # undo column stacking
        return torch.stack(out)


def objective(hb, z):
    F = P.gate_fidelity(hb.final_states(P.u_of(z)))
    return P.cvar(F.real if torch.is_complex(F) else F), F


def stage_check(out, depth):
    rng = np.random.default_rng(3)
    lam, gam = 0.05, 1.0
    u = P.u_of(rng.normal(size=(P.NSEG, 2)))
    hb = HEOMBatch([(lam, gam)], depth)
    with torch.no_grad():
        mine = hb.final_states(torch.tensor(u))[0].numpy()
    P.DEPTH, d0 = depth, P.DEPTH
    _, ref_same, _ = P.heom(("k", lam, gam, u))  # QuTiP HEOM at the optimisation depth (implementation check)
    P.DEPTH = d0
    _, ref, _ = P.heom(("k", lam, gam, u))  # verification depth (6)
    d = float(np.abs(mine - ref_same[:, -1]).max())
    res = dict(depth=depth, max_abs_diff_vs_qutip_same_depth=d, max_abs_diff_vs_depth6=float(np.abs(mine - ref[:, -1]).max()), n_ado_dim=hb.n,
               rk4_substeps=hb.sub, F_mine=float(P.gate_fidelity(mine)), F_qutip_depth6=float(P.gate_fidelity(ref[:, -1])))
    json.dump(res, open(os.path.join(out, "grape_check.json"), "w"), indent=1)
    print(res)
    if d > 1e-5:
        raise SystemExit("check FAILED")


def stage_opt(out, seed, iters, restarts, depth):
    t0 = time.time()
    hb = HEOMBatch([tuple(t) for t in P.opt_grid()], depth)
    t_build = time.time() - t0
    g = torch.Generator().manual_seed(300 + seed)
    best, log = None, []
    for r in range(restarts):
        z0 = torch.zeros(P.NSEG, 2)
        z0[:, 0] = P.Z0
        if r > 0:
            z0 = 0.5 * torch.randn(P.NSEG, 2, generator=g)
        z = z0.clone().requires_grad_(True)
        opt = torch.optim.LBFGS([z], lr=1.0, max_iter=iters, line_search_fn="strong_wolfe")
        n_eval = [0]

        def closure():
            opt.zero_grad()
            obj, _ = objective(hb, z)
            (-obj).backward()
            n_eval[0] += 1
            return -obj

        ts = time.time()
        opt.step(closure)
        with torch.no_grad():
            obj, F = objective(hb, z)
        log.append(dict(restart=r, cvar=float(obj), evals=n_eval[0], seconds=time.time() - ts))
        print(log[-1], flush=True)
        if best is None or float(obj) > best[0]:
            best = (float(obj), z.detach().clone())
    res = dict(method="GRAPE-HEOM-robust", seed=seed, opt_depth=depth, z=best[1].numpy().tolist(), heom_cvar_grid=best[0], restarts=log,
               build_s=t_build, total_s=time.time() - t0, heom_propagations=sum(l["evals"] for l in log) * 16 * 2)
    json.dump(res, open(os.path.join(out, f"grape_seed{seed}.json"), "w"), indent=1)
    print({k: v for k, v in res.items() if k != "z"})


def stage_verify(out, workers):
    import pandas as pd
    Z = np.load(os.path.join(out, "data.npz"))
    pulses = {f.split(".")[0]: json.load(open(os.path.join(out, f))) for f in os.listdir(out) if f.startswith("grape_seed")}
    sets = {"heldout": Z["ver_theta"]}
    rng = np.random.default_rng(777)
    sets["fresh"] = np.stack([rng.uniform(*P.LAM, P.N_VER), rng.uniform(*P.GAM, P.N_VER)], -1)  # same draw as confirm_fresh
    rows = []
    for name, th in sets.items():
        jobs = [((k, j), th[j][0], th[j][1], P.u_of(np.array(v["z"]))) for k, v in pulses.items() for j in range(len(th))]
        res = P.heom_many(jobs, workers)
        rows += [dict(set=name, method="GRAPE-HEOM-robust", seed=int(k.replace("grape_seed", "")), theta_idx=j,
                      F=float(P.gate_fidelity(res[(k, j)][0][:, -1]))) for k in pulses for j in range(len(th))]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "grape_verification.csv"), index=False)
    print(df.groupby(["set", "seed"]).F.agg(["mean", "min"]).round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--restarts", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--depth", type=int, default=4)
    a = ap.parse_args()
    {"check": lambda: stage_check(a.out, a.depth), "opt": lambda: stage_opt(a.out, a.seed, a.iters, a.restarts, a.depth),
     "verify": lambda: stage_verify(a.out, a.workers)}[a.stage]()
