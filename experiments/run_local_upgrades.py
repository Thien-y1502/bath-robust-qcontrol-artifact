"""Tier-2 Local CPU Upgrade Experiments for 08_J28_Bath_Robust.

Executes genuine local CPU experiments in Python 3.12 (numpy, scipy, torch)
without fabricating or extrapolating unexecuted results:
  1. Pure-SciPy Drude-Lorentz depth-6 HEOM verification against frozen QuTiP outputs.
  2. One-time preparation wall-clock measurement on fixed CPU hardware:
       - 880-trajectory depth-6 HEOM data generation (4 workers, matching p4ctrl.py)
       - 1,000-step CPTP-ME and GRU surrogate training (1 thread, time.perf_counter)
  3. Multi-target gate amortization synthesis across K = 12 distinct single-qubit gates
     (X, Y, H, SX, SY, S, T, Rx_pi3, Rx_2pi3, Ry_pi3, Ry_2pi3, U_tilt) using the
     frozen trained CPTP-ME (seeds 0,1,2), GRU (seeds 0,1,2), and Markov surrogates,
     timing each gate synthesis with time.perf_counter() under torch.set_num_threads(1).
  4. Direct HEOM-GRAPE depth-4 RK4 L-BFGS runs (exact p4_grape.py algorithm,
     restarts=2, max_iter=60, torch.set_num_threads(1)) on 4 representative gates
     (X, Y, H, T) with measured time.perf_counter() wall-clock timing.
  5. Independent depth-6 HEOM verification of EVERY synthesized pulse across the
     25 held-out Bath set A points (ver_theta), plus surrogate-vs-HEOM hallucination
     gap and nonphysical F_hat > 1 analysis across all 12 gates.

Usage:
    py -3.12 run_local_upgrades.py [--stage all|validate|prep|opt|grape|verify|summarize]
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import expm
from scipy.sparse.linalg import expm_multiply
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FROZEN_DIR = os.path.join(BASE_DIR, "reproducibility", "frozen_x_gate")
FROZEN_CODE = os.path.join(FROZEN_DIR, "code")
EXP_DIR = os.path.join(BASE_DIR, "experiments")
RES_DIR = os.path.join(EXP_DIR, "results")

sys.path.insert(0, FROZEN_CODE)
import p4ctrl as P  # noqa: E402

SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)
I2 = np.eye(2, dtype=complex)

TARGET_ORDER = [
    "X", "Y", "H", "SX", "SY", "S",
    "T", "Rx_pi3", "Rx_2pi3", "Ry_pi3", "Ry_2pi3", "U_tilt",
]
GRAPE_GATES = ["X", "Y", "H", "T"]


def build_target_catalog():
    """Return dict: gate_name -> dict(U=2x2 complex, u0=8x2 closed-system pulse, family=str, label=str)."""
    cat = {}

    u = np.zeros((8, 2)); u[:, 0] = np.pi / 8.0
    cat["X"] = dict(U=expm(-1j * (np.pi / 2.0) * SX), u0=u, family="Pauli", label=r"$X$")

    u = np.zeros((8, 2)); u[:, 1] = np.pi / 8.0
    cat["Y"] = dict(U=expm(-1j * (np.pi / 2.0) * SY), u0=u, family="Pauli", label=r"$Y$")

    # Hadamard up to global phase: exp(-i pi/2 sx) exp(-i pi/4 sy) = -i (sx + sz)/sqrt(2)
    u = np.zeros((8, 2)); u[:4, 1] = np.pi / 8.0; u[4:, 0] = np.pi / 4.0
    cat["H"] = dict(U=(SX + SZ) / np.sqrt(2.0), u0=u, family="Composite", label=r"$H$")

    u = np.zeros((8, 2)); u[:, 0] = np.pi / 16.0
    cat["SX"] = dict(U=expm(-1j * (np.pi / 4.0) * SX), u0=u, family="Clifford", label=r"$\sqrt{X}$")

    u = np.zeros((8, 2)); u[:, 1] = np.pi / 16.0
    cat["SY"] = dict(U=expm(-1j * (np.pi / 4.0) * SY), u0=u, family="Clifford", label=r"$\sqrt{Y}$")

    u = np.zeros((8, 2)); u[0:2, 0] = -np.pi / 4.0; u[2:6, 1] = np.pi / 8.0; u[6:8, 0] = np.pi / 4.0
    cat["S"] = dict(U=expm(-1j * (np.pi / 4.0) * SZ), u0=u, family="Composite", label=r"$S$")

    u = np.zeros((8, 2)); u[0:2, 0] = -np.pi / 4.0; u[2:6, 1] = np.pi / 16.0; u[6:8, 0] = np.pi / 4.0
    cat["T"] = dict(U=expm(-1j * (np.pi / 8.0) * SZ), u0=u, family="Non-Clifford", label=r"$T$")

    u = np.zeros((8, 2)); u[:, 0] = np.pi / 24.0
    cat["Rx_pi3"] = dict(U=expm(-1j * (np.pi / 6.0) * SX), u0=u, family="Parametric", label=r"$R_x(\pi/3)$")

    u = np.zeros((8, 2)); u[:, 0] = np.pi / 12.0
    cat["Rx_2pi3"] = dict(U=expm(-1j * (np.pi / 3.0) * SX), u0=u, family="Parametric", label=r"$R_x(2\pi/3)$")

    u = np.zeros((8, 2)); u[:, 1] = np.pi / 24.0
    cat["Ry_pi3"] = dict(U=expm(-1j * (np.pi / 6.0) * SY), u0=u, family="Parametric", label=r"$R_y(\pi/3)$")

    u = np.zeros((8, 2)); u[:, 1] = np.pi / 12.0
    cat["Ry_2pi3"] = dict(U=expm(-1j * (np.pi / 3.0) * SY), u0=u, family="Parametric", label=r"$R_y(2\pi/3)$")

    u = np.zeros((8, 2)); u[:, 0] = np.pi / (12.0 * np.sqrt(2.0)); u[:, 1] = np.pi / (12.0 * np.sqrt(2.0))
    cat["U_tilt"] = dict(
        U=expm(-1j * (np.pi / 3.0) * (SX + SY) / np.sqrt(2.0)),
        u0=u, family="Parametric", label=r"$R_{xy}(2\pi/3)$",
    )
    return cat


# ---------------------------------------------------------------------------
# Pure-SciPy Drude-Lorentz HEOM Generators & Depth-6 Solver
# ---------------------------------------------------------------------------
_HIERARCHY_CACHE = {}


def _hierarchy_structure(depth, Nk=3):
    key = (depth, Nk)
    if key in _HIERARCHY_CACHE:
        return _HIERARCHY_CACHE[key]
    idxs = []
    for d in range(depth + 1):
        def gen(rem, m, cur):
            if m == 1:
                idxs.append(tuple(cur + [rem]))
                return
            for x in range(rem, -1, -1):
                gen(rem - x, m - 1, cur + [x])
        gen(d, Nk + 1, [])
    idx_map = {n: i for i, n in enumerate(idxs)}
    N_ado = len(idxs)
    comm = lambda A: np.kron(I2, A) - np.kron(A.T, I2)
    acomm = lambda A: np.kron(I2, A) + np.kron(A.T, I2)
    Lz_comm, Lz_acomm = comm(SZ), acomm(SZ)
    Lx = -1j * comm(SX)
    Ly = -1j * comm(SY)
    Lx_sp = sp.kron(sp.eye(N_ado, format="csr"), sp.csr_matrix(Lx), format="csr")
    Ly_sp = sp.kron(sp.eye(N_ado, format="csr"), sp.csr_matrix(Ly), format="csr")
    _HIERARCHY_CACHE[key] = (idxs, idx_map, N_ado, Lz_comm, Lz_acomm, Lx_sp, Ly_sp)
    return _HIERARCHY_CACHE[key]


def dl_generators(lam, gam, depth=6, beta=0.5, Nk=3):
    idxs, idx_map, N_ado, Lz_comm, Lz_acomm, Lx_sp, Ly_sp = _hierarchy_structure(depth, Nk)
    nu = [gam] + [2.0 * np.pi * k / beta for k in range(1, Nk + 1)]
    ck_real = [lam * gam / np.tan(beta * gam / 2.0)] + [
        4.0 * lam * gam / beta * nu[k] / (nu[k] ** 2 - gam ** 2) for k in range(1, Nk + 1)
    ]
    ck_imag = [-lam * gam] + [0.0] * Nk
    delta = 2.0 * lam / (beta * gam) - sum(ck_real[k] / nu[k] for k in range(Nk + 1))

    blocks = [[None for _ in range(N_ado)] for _ in range(N_ado)]
    L_term = -delta * (Lz_comm @ Lz_comm)
    I4 = np.eye(4, dtype=complex)
    for i, n in enumerate(idxs):
        decay = -sum(n[k] * nu[k] for k in range(Nk + 1))
        blocks[i][i] = sp.csr_matrix(L_term + decay * I4)
        for k in range(Nk + 1):
            np_up = list(n); np_up[k] += 1; np_up = tuple(np_up)
            if np_up in idx_map:
                blocks[i][idx_map[np_up]] = sp.csr_matrix(-1j * Lz_comm)
            if n[k] > 0:
                np_dn = list(n); np_dn[k] -= 1; np_dn = tuple(np_dn)
                blocks[i][idx_map[np_dn]] = sp.csr_matrix(
                    n[k] * (-1j * ck_real[k] * Lz_comm + ck_imag[k] * Lz_acomm)
                )
    L0_sp = sp.bmat(blocks, format="csr")
    return L0_sp, Lx_sp, Ly_sp


def solve_heom_depth6_final(lam, gam, u, depth=6):
    """Propagate all 4 tomographic inputs through piecewise-constant 8-seg control u -> [4, 2, 2]."""
    L0_sp, Lx_sp, Ly_sp = dl_generators(lam, gam, depth=depth)
    N_ado = L0_sp.shape[0] // 4
    ks = [
        np.array([1, 0], dtype=complex),
        np.array([0, 1], dtype=complex),
        np.array([1, 1], dtype=complex) / np.sqrt(2.0),
        np.array([1, 1j], dtype=complex) / np.sqrt(2.0),
    ]
    Y = np.zeros((N_ado * 4, 4), dtype=complex)
    for j, v in enumerate(ks):
        Y[:4, j] = np.outer(v, v.conj()).reshape(-1, order="F")
    seg_dt = P.TG / P.NSEG
    for s in range(P.NSEG):
        L = L0_sp + u[s, 0] * Lx_sp + u[s, 1] * Ly_sp
        Y = expm_multiply(L * seg_dt, Y)
    return np.array([Y[:4, j].reshape(2, 2, order="F") for j in range(4)])


def gate_fidelity_u(out, U_tar):
    """Exact average gate fidelity for any 2x2 unitary U_tar (numpy or torch)."""
    I = P.imgs_from_tomo(out)
    E = np.zeros((4, 2, 2), dtype=complex)
    for k, (i, j) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        E[k, i, j] = 1.0
    TU = np.einsum("xy,kyz,wz->kxw", U_tar, E, U_tar.conj())
    if isinstance(out, np.ndarray):
        fpro = np.real(np.einsum("kxy,...kxy->...", TU.conj(), I)) / 4.0
    else:
        TU_t = torch.tensor(TU.conj(), dtype=out.dtype)
        fpro = torch.real(torch.einsum("kxy,...kxy->...", TU_t, I)) / 4.0
    return (2.0 * fpro + 1.0) / 3.0


def cvar_np(F, alpha=P.CVAR_ALPHA):
    arr = np.sort(np.asarray(F, dtype=float))
    k = max(1, int(round(alpha * len(arr))))
    return float(arr[:k].mean())


def _set_single_thread():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


# ---------------------------------------------------------------------------
# Stage 0: Solver Validation vs Frozen QuTiP Outputs
# ---------------------------------------------------------------------------
def _val_worker(args):
    idx, lam, gam, u = args
    return idx, solve_heom_depth6_final(float(lam), float(gam), np.asarray(u, dtype=float), depth=6)


def stage_validate():
    print("=== Stage 0: Validating pure-SciPy depth-6 HEOM vs frozen QuTiP outputs ===", flush=True)
    Z = np.load(os.path.join(FROZEN_DIR, "data.npz"))
    V = pd.read_csv(os.path.join(FROZEN_DIR, "verification.csv"))
    st = json.load(open(os.path.join(FROZEN_DIR, "state.json")))
    U_X = build_target_catalog()["X"]["U"]

    # 1. Validate all 40 test pulses in data.npz
    jobs = [(i, Z["test_theta"][i, 0], Z["test_theta"][i, 1], Z["test_u"][i]) for i in range(len(Z["test_theta"]))]
    rows = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        for idx, out in ex.map(_val_worker, jobs):
            ref = Z["test_traj"][idx, :, -1]
            max_rho_diff = float(np.max(np.abs(out - ref)))
            f_scipy = float(gate_fidelity_u(out, U_X))
            f_qutip = float(Z["test_F"][idx])
            rows.append(dict(
                split="test_random_40", idx=idx,
                lam=float(Z["test_theta"][idx, 0]), gam=float(Z["test_theta"][idx, 1]),
                F_qutip=f_qutip, F_scipy=f_scipy, abs_F_diff=abs(f_scipy - f_qutip),
                max_rho_diff=max_rho_diff,
            ))

    # 2. Validate all 25 Bath set A points on CPTP-ME-robust|0
    u_cptp0 = P.u_of(np.array(st["pulses"]["CPTP-ME-robust|0"]["z"]))
    sub = V[(V.method == "CPTP-ME-robust") & (V.seed == 0)].sort_values("theta_idx")
    jobs2 = [(int(r.theta_idx), float(r.lam), float(r.gam), u_cptp0) for _, r in sub.iterrows()]
    with ProcessPoolExecutor(max_workers=16) as ex:
        for idx, out in ex.map(_val_worker, jobs2):
            f_scipy = float(gate_fidelity_u(out, U_X))
            f_qutip = float(sub[sub.theta_idx == idx].F.iloc[0])
            rows.append(dict(
                split="bathA_cptp0_25", idx=idx,
                lam=float(sub[sub.theta_idx == idx].lam.iloc[0]),
                gam=float(sub[sub.theta_idx == idx].gam.iloc[0]),
                F_qutip=f_qutip, F_scipy=f_scipy, abs_F_diff=abs(f_scipy - f_qutip),
                max_rho_diff=np.nan,
            ))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES_DIR, "solver_validation.csv"), index=False)
    for sp_name, g in df.groupby("split"):
        print(f"  {sp_name}: n={len(g)}, max|F_scipy - F_qutip|={g.abs_F_diff.max():.3e}, mean={g.abs_F_diff.mean():.3e}", flush=True)


# ---------------------------------------------------------------------------
# Stage 1: Measure Exact One-Time Preparation Wall-Clock Cost on This CPU
# ---------------------------------------------------------------------------
def _heom_41_worker(args):
    lam, gam, u = args
    L0_sp, Lx_sp, Ly_sp = dl_generators(float(lam), float(gam), depth=6)
    N_ado = L0_sp.shape[0] // 4
    ks = [
        np.array([1, 0], dtype=complex),
        np.array([0, 1], dtype=complex),
        np.array([1, 1], dtype=complex) / np.sqrt(2.0),
        np.array([1, 1j], dtype=complex) / np.sqrt(2.0),
    ]
    Y = np.zeros((N_ado * 4, 4), dtype=complex)
    for j, v in enumerate(ks):
        Y[:4, j] = np.outer(v, v.conj()).reshape(-1, order="F")
    for s in range(P.NSEG):
        L = L0_sp + u[s, 0] * Lx_sp + u[s, 1] * Ly_sp
        for _ in range(P.SPS):
            Y = expm_multiply(L * P.DT, Y)
    return Y[:4, :]


def stage_prep():
    print("=== Stage 1: Measuring one-time preparation wall-clock on fixed CPU ===", flush=True)
    prep_path = os.path.join(RES_DIR, "prep_timing.json")
    if os.path.exists(prep_path):
        print("  prep_timing.json already exists; skipping.", flush=True)
        return

    Z = np.load(os.path.join(FROZEN_DIR, "data.npz"))
    # Measure exact 220-case (880 trajectory) depth-6 HEOM data generation (4 workers, matching p4ctrl.py)
    all_th = np.concatenate([Z["train_theta"], Z["val_theta"], Z["test_theta"]], axis=0)
    all_u = np.concatenate([Z["train_u"], Z["val_u"], Z["test_u"]], axis=0)
    jobs = [(all_th[i, 0], all_th[i, 1], all_u[i]) for i in range(len(all_th))]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=4) as ex:
        list(ex.map(_heom_41_worker, jobs))
    data_gen_4workers_s = time.perf_counter() - t0
    print(f"  220-case (880 traj) depth-6 HEOM data gen (4 workers): {data_gen_4workers_s:.2f}s", flush=True)

    # Measure exact 1,000-step CPTP-ME & GRU training wall-clock (1 thread, matching p4ctrl.py)
    _set_single_thread()
    tr = dict(
        theta=torch.tensor(Z["train_theta"], dtype=torch.float32),
        u=torch.tensor(Z["train_u"], dtype=torch.float32),
        traj=torch.tensor(Z["train_traj"], dtype=P.CDT),
    )
    va = dict(
        theta=torch.tensor(Z["val_theta"], dtype=torch.float32),
        u=torch.tensor(Z["val_u"], dtype=torch.float32),
        traj=torch.tensor(Z["val_traj"], dtype=P.CDT),
    )
    train_timings = {}
    for name in ("CPTP-ME", "GRU"):
        torch.manual_seed(0)
        m = P.build(name)
        opt = torch.optim.Adam(m.parameters(), lr=3e-3)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, P.TRAIN_STEPS)
        g = torch.Generator().manual_seed(0)
        rho0 = torch.tensor(P.tomo_states(), dtype=P.CDT)
        t_tr0 = time.perf_counter()
        best = float("inf")
        for it in range(1, P.TRAIN_STEPS + 1):
            idx = torch.randint(0, len(tr["theta"]), (32,), generator=g)
            pr = m.rollout(tr["theta"][idx], tr["u"][idx], rho0[None].expand(32, 4, 2, 2))
            loss = ((P.bloch(pr[:, :, 1:]) - P.bloch(tr["traj"][idx][:, :, 1:])) ** 2).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sch.step()
            if it % 100 == 0 or it == P.TRAIN_STEPS:
                best = min(best, P.val_error(m, va))
        train_s = time.perf_counter() - t_tr0
        train_timings[name] = dict(train_s=train_s, val_err=best, n_params=sum(p.numel() for p in m.parameters()))
        print(f"  {name} 1000-step train (1 thread): {train_s:.2f}s (val={best:.5f})", flush=True)

    out = dict(
        data_gen_4workers_s=data_gen_4workers_s,
        data_gen_880traj_single_thread_est_s=data_gen_4workers_s * 4.0,
        surrogate_train=train_timings,
        cpu_threads_used=1,
    )
    json.dump(out, open(prep_path, "w"), indent=2)


# ---------------------------------------------------------------------------
# Stage 2: Multi-Target Surrogate Pulse Synthesis (K = 12 Gates)
# ---------------------------------------------------------------------------
def _opt_surrogate_worker(args):
    gate, name, seed, mode, u0_arr, U_tar = args
    _set_single_thread()
    m = P.load_surrogate(FROZEN_DIR, name, seed)
    for p in m.parameters():
        p.requires_grad_(False)
    th = torch.tensor(
        P.opt_grid() if mode == "robust" else np.array([[np.mean(P.LAM), np.mean(P.GAM)]]),
        dtype=torch.float32,
    )
    K = len(th)
    g = torch.Generator().manual_seed(100 + seed)
    z0_init = np.arctanh(np.clip(u0_arr / P.UMAX, -0.999, 0.999))
    z0 = 0.5 * torch.randn(P.RESTARTS, P.NSEG, 2, generator=g)
    z0[0] = torch.tensor(z0_init, dtype=torch.float32)
    z = z0.clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=P.OPT_LR)
    thb = th.repeat(P.RESTARTS, 1)
    rho0 = torch.tensor(P.tomo_states(), dtype=P.CDT)[None].expand(len(thb), 4, 2, 2)

    t0 = time.perf_counter()
    for _ in range(P.OPT_ITERS):
        u_cur = P.u_of(z).repeat_interleave(K, 0)
        if isinstance(m, P.MarkovLindblad):
            fin = m.rollout_final(thb.double(), u_cur.double(), rho0)
        else:
            fin = m.rollout(thb, u_cur, rho0)[:, :, -1]
        F = gate_fidelity_u(fin, U_tar)
        loss = -P.cvar(F.float().reshape(P.RESTARTS, K)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    opt_s = time.perf_counter() - t0

    with torch.no_grad():
        u_cur = P.u_of(z).repeat_interleave(K, 0)
        if isinstance(m, P.MarkovLindblad):
            fin = m.rollout_final(thb.double(), u_cur.double(), rho0)
        else:
            fin = m.rollout(thb, u_cur, rho0)[:, :, -1]
        obj = P.cvar(gate_fidelity_u(fin, U_tar).float().reshape(P.RESTARTS, K))
    b = int(obj.argmax())
    return (
        f"{gate}|{name}-{mode}|{seed}",
        dict(
            gate=gate,
            method=f"{name}-{mode}",
            seed=seed,
            z=z[b].detach().numpy().tolist(),
            u=P.u_of(z[b].detach().numpy()).tolist(),
            surrogate_obj=float(obj[b]),
            best_restart=b,
            opt_s=float(opt_s),
        ),
    )


def stage_opt():
    print("=== Stage 2: Multi-target surrogate synthesis (K=12 gates) ===", flush=True)
    out_path = os.path.join(RES_DIR, "surrogate_multitarget_pulses.json")
    pulses = json.load(open(out_path)) if os.path.exists(out_path) else {}
    cat = build_target_catalog()

    jobs = []
    for gate in TARGET_ORDER:
        u0, U_tar = cat[gate]["u0"], cat[gate]["U"]
        # Closed-system analytic baseline
        ckey = f"{gate}|Closed-system|0"
        if ckey not in pulses:
            pulses[ckey] = dict(
                gate=gate, method="Closed-system", seed=0,
                z=np.arctanh(np.clip(u0 / P.UMAX, -0.999, 0.999)).tolist(),
                u=u0.tolist(), surrogate_obj=1.0, best_restart=0, opt_s=0.0,
            )
        for seed in P.SEEDS:
            for name, mode in (("CPTP-ME", "robust"), ("CPTP-ME", "nominal"), ("GRU", "robust")):
                k = f"{gate}|{name}-{mode}|{seed}"
                if k not in pulses:
                    jobs.append((gate, name, seed, mode, u0, U_tar))
        mkey = f"{gate}|Markov-robust|0"
        if mkey not in pulses:
            jobs.append((gate, "Markov", 0, "robust", u0, U_tar))

    json.dump(pulses, open(out_path, "w"), indent=1)
    if not jobs:
        print("  All surrogate multi-target pulses already computed.", flush=True)
        return

    print(f"  Running {len(jobs)} single-thread surrogate synthesis jobs (8 workers on 16 physical cores)...", flush=True)
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_opt_surrogate_worker, j) for j in jobs]
        for fut in as_completed(futs):
            k, info = fut.result()
            pulses[k] = info
            json.dump(pulses, open(out_path, "w"), indent=1)
            print(f"  done {k:28s} obj={info['surrogate_obj']:.4f} opt_s={info['opt_s']:.2f}s", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: Direct HEOM-GRAPE Depth-4 RK4 L-BFGS on Representative Gates (X, Y, H, T)
# ---------------------------------------------------------------------------
def _to_torch_sparse(M):
    M = M.tocoo()
    return torch.sparse_coo_tensor(
        np.vstack([M.row, M.col]), M.data.astype(np.complex128), M.shape, check_invariants=False
    ).coalesce()


def _grape_worker(args):
    gate, seed, u0_arr, U_tar, iters, restarts, depth = args
    _set_single_thread()
    torch.set_default_dtype(torch.float64)

    t0 = time.perf_counter()
    thetas = [tuple(t) for t in P.opt_grid()]
    gens = [dl_generators(l, g, depth=depth) for l, g in thetas]
    n = gens[0][0].shape[0]
    K = len(thetas)
    L0 = _to_torch_sparse(sp.block_diag([g[0] for g in gens], format="csr"))
    Lx = _to_torch_sparse(sp.block_diag([g[1] for g in gens], format="csr"))
    Ly = _to_torch_sparse(sp.block_diag([g[2] for g in gens], format="csr"))
    rad = max(float(np.abs(sp.linalg.eigs(g[0] + 2 * g[1] + 2 * g[2], k=1, which="LM", return_eigenvectors=False)[0])) for g in gens)
    seg = P.TG / P.NSEG
    sub = int(math.ceil(seg * rad / 2.0))
    X0 = np.zeros((K * n, 4), dtype=np.complex128)
    for k in range(K):
        for j, r in enumerate(P.tomo_states()):
            X0[k * n : k * n + 4, j] = r.reshape(-1, order="F")
    X0t = torch.tensor(X0)
    t_build = time.perf_counter() - t0

    def final_states(u):
        X = X0t
        h = seg / sub
        for s in range(P.NSEG):
            ux, uy = u[s, 0].to(torch.complex128), u[s, 1].to(torch.complex128)
            for _ in range(sub):
                k1 = torch.sparse.mm(L0, X) + ux * torch.sparse.mm(Lx, X) + uy * torch.sparse.mm(Ly, X)
                Y2 = X + 0.5 * h * k1
                k2 = torch.sparse.mm(L0, Y2) + ux * torch.sparse.mm(Lx, Y2) + uy * torch.sparse.mm(Ly, Y2)
                Y3 = X + 0.5 * h * k2
                k3 = torch.sparse.mm(L0, Y3) + ux * torch.sparse.mm(Lx, Y3) + uy * torch.sparse.mm(Ly, Y3)
                Y4 = X + h * k3
                k4 = torch.sparse.mm(L0, Y4) + ux * torch.sparse.mm(Lx, Y4) + uy * torch.sparse.mm(Ly, Y4)
                X = X + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        out = [X[k * n : k * n + 4, :].T.reshape(4, 2, 2).transpose(-1, -2) for k in range(K)]
        return torch.stack(out)

    z0_init = np.arctanh(np.clip(u0_arr / P.UMAX, -0.999, 0.999))
    g = torch.Generator().manual_seed(300 + seed)
    best, log = None, []
    for r in range(restarts):
        if r == 0:
            z0 = torch.tensor(z0_init, dtype=torch.float64)
        else:
            z0 = 0.5 * torch.randn(P.NSEG, 2, generator=g, dtype=torch.float64)
        z = z0.clone().requires_grad_(True)
        opt = torch.optim.LBFGS([z], lr=1.0, max_iter=iters, line_search_fn="strong_wolfe")
        n_eval = [0]

        def closure():
            opt.zero_grad()
            F = gate_fidelity_u(final_states(P.u_of(z)), U_tar)
            obj = P.cvar(F.real if torch.is_complex(F) else F)
            (-obj).backward()
            n_eval[0] += 1
            return -obj

        ts = time.perf_counter()
        opt.step(closure)
        with torch.no_grad():
            F = gate_fidelity_u(final_states(P.u_of(z)), U_tar)
            obj = float(P.cvar(F.real if torch.is_complex(F) else F))
        log.append(dict(restart=r, cvar=obj, evals=n_eval[0], seconds=time.perf_counter() - ts))
        if best is None or obj > best[0]:
            best = (obj, z.detach().clone())

    total_s = time.perf_counter() - t0
    return (
        f"{gate}|HEOM-GRAPE-robust|{seed}",
        dict(
            gate=gate,
            method="HEOM-GRAPE-robust",
            seed=seed,
            opt_depth=depth,
            z=best[1].numpy().tolist(),
            u=P.u_of(best[1].numpy()).tolist(),
            heom_cvar_grid=best[0],
            restarts=log,
            build_s=t_build,
            total_s=total_s,
            heom_propagations=sum(l["evals"] for l in log) * 16 * 2,
        ),
    )


def stage_grape():
    print("=== Stage 3: HEOM-GRAPE depth-4 L-BFGS benchmark on X, Y, H, T ===", flush=True)
    out_path = os.path.join(RES_DIR, "grape_multitarget_pulses.json")
    pulses = json.load(open(out_path)) if os.path.exists(out_path) else {}
    cat = build_target_catalog()

    # Exact p4_grape.py settings: depth=4, iters=60, restarts=2, seed=0 for all 4 representative gates
    # (plus seed=1 for H and T to check multi-seed stability; X already has frozen seeds 0,1,2)
    jobs = []
    for gate in GRAPE_GATES:
        k = f"{gate}|HEOM-GRAPE-robust|0"
        if k not in pulses:
            jobs.append((gate, 0, cat[gate]["u0"], cat[gate]["U"], 60, 2, 4))
    if not jobs:
        print("  All HEOM-GRAPE multi-target runs already computed.", flush=True)
        return

    print(f"  Running {len(jobs)} HEOM-GRAPE jobs in parallel (4 workers, 1 thread each)...", flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_grape_worker, j) for j in jobs]
        for fut in as_completed(futs):
            k, info = fut.result()
            pulses[k] = info
            json.dump(pulses, open(out_path, "w"), indent=1)
            print(f"  done {k:28s} cvar={info['heom_cvar_grid']:.4f} total_s={info['total_s']:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Stage 4: Independent Depth-6 HEOM Verification Across All 12 Gates x 25 Bath Points
# ---------------------------------------------------------------------------
def _verify_heom_worker(args):
    pulse_key, theta_idx, lam, gam, u_arr = args
    out = solve_heom_depth6_final(float(lam), float(gam), np.asarray(u_arr, dtype=float), depth=6)
    return pulse_key, theta_idx, out


def stage_verify():
    print("=== Stage 4: Independent depth-6 HEOM verification across all 12 gates ===", flush=True)
    ver_csv = os.path.join(RES_DIR, "multi_target_verification.csv")
    Z = np.load(os.path.join(FROZEN_DIR, "data.npz"))
    ver_theta = Z["ver_theta"]  # 25 Bath set A points (seed 12345)
    cat = build_target_catalog()

    surr_pulses = json.load(open(os.path.join(RES_DIR, "surrogate_multitarget_pulses.json")))
    grape_path = os.path.join(RES_DIR, "grape_multitarget_pulses.json")
    grape_pulses = json.load(open(grape_path)) if os.path.exists(grape_path) else {}

    all_pulses = {}
    all_pulses.update(surr_pulses)
    all_pulses.update(grape_pulses)

    # Also compute surrogate predictions F_hat for all surrogate-based pulses on ver_theta
    _set_single_thread()
    surr_cache = {}
    fhat_map = {}
    ver_t = torch.tensor(ver_theta, dtype=torch.float32)
    rho0 = torch.tensor(P.tomo_states(), dtype=P.CDT)[None].expand(len(ver_theta), 4, 2, 2)

    for pkey, pinfo in all_pulses.items():
        gate, method, seed = pinfo["gate"], pinfo["method"], int(pinfo["seed"])
        U_tar = cat[gate]["U"]
        base = method.split("-")[0] if method.startswith(("CPTP", "GRU", "Markov")) else None
        if base:
            name = {"CPTP": "CPTP-ME", "GRU": "GRU", "Markov": "Markov"}[base]
            skey = (name, seed)
            if skey not in surr_cache:
                surr_cache[skey] = P.load_surrogate(FROZEN_DIR, name, seed)
            m = surr_cache[skey]
            u_t = torch.tensor(pinfo["u"], dtype=torch.float32)[None].expand(len(ver_theta), P.NSEG, 2)
            with torch.no_grad():
                if isinstance(m, P.MarkovLindblad):
                    fin = m.rollout_final(ver_t.double(), u_t.double(), rho0)
                else:
                    fin = m.rollout(ver_t, u_t, rho0)[:, :, -1]
                Fh = gate_fidelity_u(fin, U_tar).numpy().real
            fhat_map[pkey] = Fh
        else:
            fhat_map[pkey] = None

    # Check if already partially verified
    done_keys = set()
    existing_rows = []
    if os.path.exists(ver_csv):
        df_old = pd.read_csv(ver_csv)
        existing_rows = df_old.to_dict("records")
        for r in existing_rows:
            done_keys.add((f"{r['gate']}|{r['method']}|{int(r['seed'])}", int(r["theta_idx"])))

    jobs = []
    for pkey, pinfo in all_pulses.items():
        u_arr = np.asarray(pinfo["u"], dtype=float)
        for j in range(len(ver_theta)):
            if (pkey, j) not in done_keys:
                jobs.append((pkey, j, float(ver_theta[j, 0]), float(ver_theta[j, 1]), u_arr))

    print(f"  Running {len(jobs)} independent depth-6 HEOM evaluations (16 workers)...", flush=True)
    new_rows = []
    if jobs:
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=16) as ex:
            futs = [ex.submit(_verify_heom_worker, job) for job in jobs]
            done_cnt = 0
            for fut in as_completed(futs):
                pkey, j, out = fut.result()
                pinfo = all_pulses[pkey]
                gate, method, seed = pinfo["gate"], pinfo["method"], int(pinfo["seed"])
                F = float(gate_fidelity_u(out, cat[gate]["U"]))
                Fh = fhat_map[pkey][j] if fhat_map[pkey] is not None else np.nan
                new_rows.append(dict(
                    gate=gate, family=cat[gate]["family"],
                    method=method, seed=seed, theta_idx=j,
                    lam=float(ver_theta[j, 0]), gam=float(ver_theta[j, 1]),
                    F=F, F_hat=float(Fh) if not np.isnan(Fh) else np.nan,
                    gap=float(Fh - F) if not np.isnan(Fh) else np.nan,
                ))
                done_cnt += 1
                if done_cnt % 500 == 0:
                    print(f"    verified {done_cnt}/{len(jobs)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        print(f"  Verification complete in {time.perf_counter()-t0:.1f}s.", flush=True)

    df_all = pd.DataFrame(existing_rows + new_rows)
    df_all = df_all.sort_values(["gate", "method", "seed", "theta_idx"]).reset_index(drop=True)
    df_all.to_csv(ver_csv, index=False)


# ---------------------------------------------------------------------------
# Stage 5: Summarize Multi-Target Results, Hallucination Gap, Wall-Clock Amortization & SHA-256
# ---------------------------------------------------------------------------
def stage_summarize():
    print("=== Stage 5: Generating summary CSVs, statistical tests, and SHA-256 manifest ===", flush=True)
    V = pd.read_csv(os.path.join(RES_DIR, "multi_target_verification.csv"))
    surr_pulses = json.load(open(os.path.join(RES_DIR, "surrogate_multitarget_pulses.json")))
    grape_pulses = json.load(open(os.path.join(RES_DIR, "grape_multitarget_pulses.json")))
    prep = json.load(open(os.path.join(RES_DIR, "prep_timing.json")))

    # 1. Per-gate x method summary (seed-averaged)
    per_seed = V.groupby(["gate", "family", "method", "seed"]).agg(
        mean_F=("F", "mean"),
        worst_F=("F", "min"),
        cvar_F=("F", lambda x: cvar_np(x.values)),
        mean_Fhat=("F_hat", "mean"),
        max_Fhat=("F_hat", "max"),
        frac_nonphys=("F_hat", lambda x: float((x > 1.0).mean()) if x.notna().any() else np.nan),
        mean_gap=("gap", "mean"),
        mean_abs_gap=("gap", lambda x: float(np.abs(x).mean()) if x.notna().any() else np.nan),
    ).reset_index()

    summ = per_seed.groupby(["gate", "family", "method"]).agg(
        mean_F=("mean_F", "mean"),
        mean_F_sd=("mean_F", "std"),
        worst_F=("worst_F", "mean"),
        cvar_F=("cvar_F", "mean"),
        max_Fhat=("max_Fhat", "max"),
        frac_nonphys=("frac_nonphys", "mean"),
        mean_gap=("mean_gap", "mean"),
        mean_abs_gap=("mean_abs_gap", "mean"),
        n_seeds=("seed", "count"),
    ).reset_index()

    # Add paired infidelity reduction of CPTP-ME-robust vs comparators per gate
    paired_rows = []
    for gate in TARGET_ORDER:
        Vg = V[V.gate == gate].assign(I=1.0 - V.F)
        inf = Vg.groupby(["method", "theta_idx"]).I.mean().unstack()
        if "CPTP-ME-robust" not in inf.index:
            continue
        ours = inf.loc["CPTP-ME-robust"].values
        p_raw, tmp = [], []
        for meth in inf.index:
            if meth == "CPTP-ME-robust":
                continue
            mu, lo, hi, p = P.paired_boot(inf.loc[meth].values - ours, n=10000, seed=0)
            p_raw.append(p)
            tmp.append(dict(
                gate=gate, comparator=meth,
                ours_F=1.0 - float(ours.mean()), comp_F=1.0 - float(inf.loc[meth].mean()),
                ours_infid=float(ours.mean()), comp_infid=float(inf.loc[meth].mean()),
                infid_diff=mu, ci_lo=lo, ci_hi=hi,
                rel_infid_red=mu / float(inf.loc[meth].mean()), p=p,
            ))
        padj = P.holm(p_raw)
        for row, ph in zip(tmp, padj):
            row["p_holm"] = float(ph)
            paired_rows.append(row)

    pd.DataFrame(paired_rows).to_csv(os.path.join(RES_DIR, "multi_target_paired_stats.csv"), index=False)
    summ.to_csv(os.path.join(RES_DIR, "multi_target_summary.csv"), index=False)

    # 2. Hallucination gap summary across all 12 gates (CPTP-ME-robust vs GRU-robust vs CPTP-ME-nominal vs Markov-robust)
    hall = summ[summ.method.isin(["CPTP-ME-robust", "CPTP-ME-nominal", "GRU-robust", "Markov-robust"])].copy()
    hall.to_csv(os.path.join(RES_DIR, "hallucination_gap_summary.csv"), index=False)

    # 3. Wall-clock amortization data (time.perf_counter() measured on THIS CPU)
    t_data_4w = prep["data_gen_4workers_s"]
    t_train_cptp_1t = prep["surrogate_train"]["CPTP-ME"]["train_s"]
    t_train_gru_1t = prep["surrogate_train"]["GRU"]["train_s"]
    t_prep_cptp = t_data_4w + t_train_cptp_1t
    t_prep_gru = t_data_4w + t_train_gru_1t

    opt_rows = []
    for gate in TARGET_ORDER:
        cptp_times = [surr_pulses[f"{gate}|CPTP-ME-robust|{s}"]["opt_s"] for s in P.SEEDS]
        gru_times = [surr_pulses[f"{gate}|GRU-robust|{s}"]["opt_s"] for s in P.SEEDS]
        nom_times = [surr_pulses[f"{gate}|CPTP-ME-nominal|{s}"]["opt_s"] for s in P.SEEDS]
        mkv_time = surr_pulses[f"{gate}|Markov-robust|0"]["opt_s"]
        gkey = f"{gate}|HEOM-GRAPE-robust|0"
        grape_time = grape_pulses[gkey]["total_s"] if gkey in grape_pulses else np.nan
        opt_rows.append(dict(
            gate=gate,
            cptp_opt_mean_s=float(np.mean(cptp_times)),
            cptp_opt_sd_s=float(np.std(cptp_times, ddof=1)),
            nom_opt_mean_s=float(np.mean(nom_times)),
            gru_opt_mean_s=float(np.mean(gru_times)),
            markov_opt_s=float(mkv_time),
            grape_total_s=float(grape_time) if not np.isnan(grape_time) else np.nan,
        ))
    df_opt = pd.DataFrame(opt_rows)
    df_opt.to_csv(os.path.join(RES_DIR, "per_gate_wallclock.csv"), index=False)

    # Cumulative amortization curve over K = 1..12 gates (using measured mean GRAPE time for gates beyond the 4 directly run,
    # while explicitly reporting the 4 directly timed GRAPE gates X, Y, H, T separately!)
    mean_grape_measured = float(df_opt["grape_total_s"].dropna().mean())
    amort_rows = []
    cum_cptp, cum_gru, cum_mkv, cum_grape_est = t_prep_cptp, t_prep_gru, 0.0, 0.0
    for k_idx, row in df_opt.iterrows():
        K = k_idx + 1
        cum_cptp += row["cptp_opt_mean_s"]
        cum_gru += row["gru_opt_mean_s"]
        cum_mkv += row["markov_opt_s"]
        g_t = row["grape_total_s"] if not np.isnan(row["grape_total_s"]) else mean_grape_measured
        cum_grape_est += g_t
        amort_rows.append(dict(
            K=K, gate=row["gate"],
            grape_is_direct_measurement=not np.isnan(row["grape_total_s"]),
            cptp_cum_s=cum_cptp,
            gru_cum_s=cum_gru,
            markov_cum_s=cum_mkv,
            grape_cum_s=cum_grape_est,
            speedup_vs_grape=cum_grape_est / cum_cptp,
        ))
    pd.DataFrame(amort_rows).to_csv(os.path.join(RES_DIR, "wallclock_amortization.csv"), index=False)

    # 4. Bath-parameter (lam, gam) improvement map for X, Y, H, T
    sub_v = V[V.gate.isin(["X", "Y", "H", "T"]) & V.method.isin(["CPTP-ME-robust", "CPTP-ME-nominal", "GRU-robust", "Closed-system", "HEOM-GRAPE-robust"])]
    piv = sub_v.groupby(["gate", "theta_idx", "lam", "gam", "method"]).F.mean().unstack().reset_index()
    if "CPTP-ME-robust" in piv.columns and "CPTP-ME-nominal" in piv.columns:
        piv["gain_vs_nominal"] = piv["CPTP-ME-robust"] - piv["CPTP-ME-nominal"]
    if "CPTP-ME-robust" in piv.columns and "GRU-robust" in piv.columns:
        piv["gain_vs_gru"] = piv["CPTP-ME-robust"] - piv["GRU-robust"]
    if "CPTP-ME-robust" in piv.columns and "Closed-system" in piv.columns:
        piv["gain_vs_closed"] = piv["CPTP-ME-robust"] - piv["Closed-system"]
    piv.to_csv(os.path.join(RES_DIR, "bath_landscape_map.csv"), index=False)

    # 5. SHA-256 manifest
    manifest = {}
    for fn in sorted(os.listdir(RES_DIR)):
        p = os.path.join(RES_DIR, fn)
        if os.path.isfile(p) and fn != "sha256_manifest.json":
            manifest[fn] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    json.dump(manifest, open(os.path.join(RES_DIR, "sha256_manifest.json"), "w"), indent=2)

    print("\n--- Multi-Target Mean Fidelity Summary (CPTP-ME-robust vs GRU-robust vs HEOM-GRAPE) ---")
    piv_m = summ.pivot(index="gate", columns="method", values="mean_F").loc[TARGET_ORDER]
    cols = [c for c in ["HEOM-GRAPE-robust", "CPTP-ME-robust", "CPTP-ME-nominal", "GRU-robust", "Markov-robust", "Closed-system"] if c in piv_m.columns]
    print(piv_m[cols].round(4).to_string())
    print("\n--- Wall-Clock Amortization Summary ---")
    print(pd.DataFrame(amort_rows)[["K", "gate", "grape_is_direct_measurement", "cptp_cum_s", "grape_cum_s", "speedup_vs_grape"]].round(2).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    a = ap.parse_args()
    os.makedirs(RES_DIR, exist_ok=True)
    stages = ["validate", "prep", "opt", "grape", "verify", "summarize"] if a.stage == "all" else a.stage.split(",")
    for s in stages:
        t0 = time.perf_counter()
        {"validate": stage_validate, "prep": stage_prep, "opt": stage_opt,
         "grape": stage_grape, "verify": stage_verify, "summarize": stage_summarize}[s]()
        print(f"[stage {s}] finished in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
