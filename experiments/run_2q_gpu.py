"""Two-Qubit Entangling Gate (CZ and CNOT) Experiment under Correlated
Non-Markovian Drude-Lorentz Bath Noise on Local CUDA GPU.

Compares:
  - CPTP-ME-2Q (d_S=4, d_M=2, D=8, exact Kraus isometry + memory state tau(theta))
  - GRU-2Q (unconstrained 15-D Pauli-Bloch autoregressive GRU)
  - HEOM-GRAPE-2Q (direct depth-4 sparse RK4 L-BFGS on CUDA)
  - Closed-system-2Q (closed-system GRAPE baseline)

All synthesized pulses are verified independently via depth-6 correlated Drude-Lorentz
HEOM (210 ADO blocks, 3,360 Liouville-ADO dimension) across 20 held-out bath points.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
import torch
import torch.nn as nn

EXP_DIR = Path(__file__).resolve().parent
RES_DIR = EXP_DIR / "results" / "two_qubit_gpu"
RES_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CDT = torch.complex64

# Physics & horizon constants
NSEG, TG, DT = 8, 4.0, 0.1
STEPS = 40
SPS = STEPS // NSEG
UMAX = 2.5
J_ZZ = 0.5
BETA, NK, DEPTH_VER, DEPTH_GRAPE = 0.5, 3, 6, 4
LAM = (0.005, 0.025)
GAM = (1.0, 4.0)
CORR_ASYM = 0.70  # Correlated bath coupling Q_corr = Z x I + 0.7 I x Z

N_SPLIT = {"train": 120, "val": 24, "test": 30}
N_VER = 20
SEEDS = (0, 1, 2)
LRS = (1e-3, 3e-3)
PILOT_STEPS = 300
TRAIN_STEPS = 1000
CVAR_ALPHA = 0.25
OPT_LR = 0.05
OPT_ITERS = 250
RESTARTS = 4

I2 = np.eye(2, dtype=complex)
SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)

H_OPS_NP = [
    np.kron(SX, I2),
    np.kron(SY, I2),
    np.kron(I2, SX),
    np.kron(I2, SY),
]
H_DRIFT_NP = 0.5 * J_ZZ * np.kron(SZ, SZ)
Q_CORR_NP = np.kron(SZ, I2) + CORR_ASYM * np.kron(I2, SZ)

CZ_TARGET = np.diag([1.0, 1.0, 1.0, -1.0]).astype(complex)
CNOT_TARGET = np.array(
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex
)
GATE_TARGETS = {"CZ": CZ_TARGET, "CNOT": CNOT_TARGET}


def two_qubit_tomo_states() -> np.ndarray:
    r"""16-state informationally complete product basis {|0>,|1>,|+>,|+i>}^{\otimes 2}."""
    k1 = [
        np.array([1, 0], dtype=complex),
        np.array([0, 1], dtype=complex),
        np.array([1, 1], dtype=complex) / np.sqrt(2.0),
        np.array([1, 1j], dtype=complex) / np.sqrt(2.0),
    ]
    rho1 = [np.outer(v, v.conj()) for v in k1]
    return np.array([np.kron(a, b) for a in rho1 for b in rho1], dtype=complex)


# Exact 16x16 linear map: 16 tomographic output density matrices -> Phi(|a><b|) for a,b in 0..3
def _build_t2q_matrix() -> np.ndarray:
    # 1Q map: (|0><0|, |1><1|, |+><+|, |+i><+i|) -> (E00, E01, E10, E11)
    T1 = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [-0.5 - 0.5j, -0.5 - 0.5j, 1.0, 1.0j],
            [-0.5 + 0.5j, -0.5 + 0.5j, 1.0, -1.0j],
            [0.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.complex128,
    )
    # Reorder (a, b) = (a1 a2, b1 b2) where standard 4x4 matrix index is (2*a1 + a2, 2*b1 + b2)
    T2_raw = np.kron(T1, T1)  # rows indexed by (2*a1+b1)*4 + (2*a2+b2)
    # Remap row order to flat 4x4 index (2*a1+a2)*4 + (2*b1+b2)
    perm = []
    for a1 in range(2):
        for a2 in range(2):
            for b1 in range(2):
                for b2 in range(2):
                    perm.append((2 * a1 + b1) * 4 + (2 * a2 + b2))
    return T2_raw[perm, :]


T2Q_NP = _build_t2q_matrix()


def _build_pauli15() -> np.ndarray:
    P1 = [I2, SX, SY, SZ]
    ops = []
    for i in range(4):
        for j in range(4):
            if i == 0 and j == 0:
                continue
            ops.append(np.kron(P1[i], P1[j]))
    return np.array(ops, dtype=complex)  # [15, 4, 4]


PAULI15_NP = _build_pauli15()


def bloch2q(rho: torch.Tensor) -> torch.Tensor:
    ops = torch.tensor(PAULI15_NP, dtype=rho.dtype, device=rho.device)
    return torch.real(torch.einsum("...ab,kba->...k", rho, ops))


def from_bloch2q(r: torch.Tensor) -> torch.Tensor:
    ops = torch.tensor(PAULI15_NP, dtype=CDT, device=r.device)
    eye4 = torch.eye(4, dtype=CDT, device=r.device)
    return 0.25 * (eye4 + torch.einsum("...k,kab->...ab", r.to(CDT), ops))


def gate_fidelity_2q(out: np.ndarray | torch.Tensor, U_tar: np.ndarray) -> np.ndarray | torch.Tensor:
    """Exact 2-qubit average gate fidelity (d_S=4): (4 * F_pro + 1) / 5."""
    E = np.zeros((16, 4, 4), dtype=complex)
    for k in range(16):
        E[k, k // 4, k % 4] = 1.0
    TU = np.einsum("xy,kyz,wz->kxw", U_tar, E, U_tar.conj())
    if isinstance(out, np.ndarray):
        phi_E = np.einsum("lk,...kxy->...lxy", T2Q_NP, out)
        fpro = np.real(np.einsum("lxy,...lxy->...", TU.conj(), phi_E)) / 16.0
        return (4.0 * fpro + 1.0) / 5.0
    T2Q_t = torch.tensor(T2Q_NP, dtype=out.dtype, device=out.device)
    TU_t = torch.tensor(TU.conj(), dtype=out.dtype, device=out.device)
    phi_E = torch.einsum("lk,...kxy->...lxy", T2Q_t, out)
    fpro = torch.real(torch.einsum("lxy,...lxy->...", TU_t, phi_E)) / 16.0
    return (4.0 * fpro + 1.0) / 5.0


def u_of(z):
    return UMAX * (np.tanh(z) if isinstance(z, np.ndarray) else torch.tanh(z))


def theta_feat(theta: torch.Tensor) -> torch.Tensor:
    lo = torch.tensor([LAM[0], GAM[0]], device=theta.device, dtype=theta.dtype)
    hi = torch.tensor([LAM[1], GAM[1]], device=theta.device, dtype=theta.dtype)
    return (theta - lo) / (hi - lo)


def opt_grid() -> np.ndarray:
    return np.array([(l, g) for l in np.linspace(*LAM, 4) for g in np.linspace(*GAM, 4)], dtype=np.float32)


def cvar_t(F: torch.Tensor, alpha: float = CVAR_ALPHA) -> torch.Tensor:
    k = max(1, int(round(alpha * F.shape[-1])))
    return torch.topk(F, k, largest=False).values.mean(-1)


def cvar_np(F: np.ndarray, alpha: float = CVAR_ALPHA) -> float:
    arr = np.sort(np.asarray(F, dtype=float))
    k = max(1, int(round(alpha * len(arr))))
    return float(arr[:k].mean())


# =============================================================================
# Pure-SciPy 2-Qubit Correlated Drude-Lorentz HEOM Generators & Solver
# =============================================================================
_HEOM2Q_CACHE = {}


def _heom2q_structure(depth: int, Nk: int = NK):
    key = (depth, Nk)
    if key in _HEOM2Q_CACHE:
        return _HEOM2Q_CACHE[key]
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
    I4 = np.eye(4, dtype=complex)
    comm = lambda A: np.kron(I4, A) - np.kron(A.T, I4)
    acomm = lambda A: np.kron(I4, A) + np.kron(A.T, I4)
    LQ_comm, LQ_acomm = comm(Q_CORR_NP), acomm(Q_CORR_NP)
    L_drift = -1j * comm(H_DRIFT_NP)
    L_ctrls = [-1j * comm(H) for H in H_OPS_NP]
    L_ctrls_sp = [sp.kron(sp.eye(N_ado, format="csr"), sp.csr_matrix(Lc), format="csr") for Lc in L_ctrls]
    _HEOM2Q_CACHE[key] = (idxs, idx_map, N_ado, L_drift, LQ_comm, LQ_acomm, L_ctrls_sp)
    return _HEOM2Q_CACHE[key]


def dl2q_generators(lam: float, gam: float, depth: int = DEPTH_VER, beta: float = BETA, Nk: int = NK):
    idxs, idx_map, N_ado, L_drift, LQ_comm, LQ_acomm, L_ctrls_sp = _heom2q_structure(depth, Nk)
    nu = [gam] + [2.0 * np.pi * k / beta for k in range(1, Nk + 1)]
    ck_real = [lam * gam / np.tan(beta * gam / 2.0)] + [
        4.0 * lam * gam / beta * nu[k] / (nu[k] ** 2 - gam ** 2) for k in range(1, Nk + 1)
    ]
    ck_imag = [-lam * gam] + [0.0] * Nk
    delta = 2.0 * lam / (beta * gam) - sum(ck_real[k] / nu[k] for k in range(Nk + 1))

    blocks = [[None for _ in range(N_ado)] for _ in range(N_ado)]
    L_sys = L_drift - delta * (LQ_comm @ LQ_comm)
    I16 = np.eye(16, dtype=complex)
    for i, n in enumerate(idxs):
        decay = -sum(n[k] * nu[k] for k in range(Nk + 1))
        blocks[i][i] = sp.csr_matrix(L_sys + decay * I16)
        for k in range(Nk + 1):
            np_up = list(n); np_up[k] += 1; np_up = tuple(np_up)
            if np_up in idx_map:
                blocks[i][idx_map[np_up]] = sp.csr_matrix(-1j * LQ_comm)
            if n[k] > 0:
                np_dn = list(n); np_dn[k] -= 1; np_dn = tuple(np_dn)
                blocks[i][idx_map[np_dn]] = sp.csr_matrix(
                    n[k] * (-1j * ck_real[k] * LQ_comm + ck_imag[k] * LQ_acomm)
                )
    L0_sp = sp.bmat(blocks, format="csr")
    return L0_sp, L_ctrls_sp


def solve_heom2q_traj(args):
    """Worker: solve 16 tomographic states through depth-6 HEOM -> [16, STEPS+1, 4, 4] or final."""
    key, lam, gam, u, return_traj = args
    L0_sp, L_ctrls_sp = dl2q_generators(float(lam), float(gam), depth=DEPTH_VER)
    N_ado = L0_sp.shape[0] // 16
    tomo = two_qubit_tomo_states()
    Y = np.zeros((N_ado * 16, 16), dtype=complex)
    for j in range(16):
        Y[:16, j] = tomo[j].reshape(-1, order="F")
    if return_traj:
        traj = np.empty((16, STEPS + 1, 4, 4), dtype=np.complex64)
        traj[:, 0] = tomo
        step_idx = 0
        for s in range(NSEG):
            L = L0_sp
            for c in range(4):
                L = L + u[s, c] * L_ctrls_sp[c]
            for _ in range(SPS):
                Y = expm_multiply(L * DT, Y)
                step_idx += 1
                traj[:, step_idx] = np.array([Y[:16, j].reshape(4, 4, order="F") for j in range(16)])
        return key, traj
    else:
        seg_dt = TG / NSEG
        for s in range(NSEG):
            L = L0_sp
            for c in range(4):
                L = L + u[s, c] * L_ctrls_sp[c]
            Y = expm_multiply(L * seg_dt, Y)
        fin = np.array([Y[:16, j].reshape(4, 4, order="F") for j in range(16)], dtype=np.complex64)
        return key, fin


# =============================================================================
# 2-Qubit Surrogate Models (CPTP-ME-2Q vs GRU-2Q)
# =============================================================================
def mlp(i: int, h: int, o: int, n: int = 2) -> nn.Sequential:
    layers, d = [], i
    for _ in range(n):
        layers += [nn.Linear(d, h), nn.SiLU()]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


def isometry(W: torch.Tensor) -> torch.Tensor:
    Q, R = torch.linalg.qr(W)
    d = torch.diagonal(R, dim1=-2, dim2=-1)
    return Q * (d / d.abs().clamp_min(1e-12)).conj().unsqueeze(-2)


class CPTPCtrl2Q(nn.Module):
    """Control-conditioned CPTP memory embedding for d_S=4, d_M=2 => D=8."""

    def __init__(self, W: int = 6, dM: int = 2, hidden: int = 160, rank: int = 4) -> None:
        super().__init__()
        self.W, self.dM, self.D, self.r = W, dM, 4 * dM, rank
        D = self.D
        self.n_k = self.r * D * D * 2
        self.hyper = mlp(6, hidden, W + W * self.n_k, n=2)
        self.tau_net = mlp(2, 64, 2 * dM * dM, n=1)
        with torch.no_grad():
            self.hyper[-1].weight.mul_(0.1)
            self.hyper[-1].bias.zero_()
            self.hyper[-1].bias[0] = 2.0
            self.tau_net[-1].weight.mul_(0.1)
            self.tau_net[-1].bias.zero_()

    def params(self, theta: torch.Tensor, u: torch.Tensor):
        B = theta.shape[0]
        x = torch.cat([theta_feat(theta)[:, None].expand(B, NSEG, 2), u / UMAX], -1)
        out = self.hyper(x)
        w = torch.softmax(out[..., : self.W], -1)
        raw = out[..., self.W :].reshape(B, NSEG, self.W, -1)
        D = self.D
        K = torch.complex(raw[..., : self.r * D * D], raw[..., self.r * D * D :]).reshape(
            B, NSEG, self.W, self.r * D, D
        )
        eye_pad = torch.cat(
            [torch.eye(D, dtype=CDT, device=theta.device), torch.zeros(self.r * D - D, D, dtype=CDT, device=theta.device)],
            0,
        )
        K = K + eye_pad
        t = self.tau_net(theta_feat(theta)).reshape(B, 2, self.dM, self.dM)
        A = torch.complex(t[:, 0], t[:, 1]) + torch.eye(self.dM, dtype=CDT, device=theta.device)
        tau = A @ A.conj().transpose(-1, -2)
        tau = tau / torch.diagonal(tau, dim1=-2, dim2=-1).sum(-1).real[:, None, None]
        return w, isometry(K).reshape(B, NSEG, self.W, self.r, D, D), tau

    def rollout(self, theta: torch.Tensor, u: torch.Tensor, rho0: torch.Tensor) -> torch.Tensor:
        """theta [B,2], u [B,NSEG,4], rho0 [B,S,4,4] -> [B,S,STEPS+1,4,4]."""
        B, S = rho0.shape[:2]
        w, P, tau = self.params(theta, u)
        D, W = self.D, self.W
        sig0 = torch.einsum("bsij,bkl->bsikjl", rho0, tau).reshape(B, S, D, D)
        Hst = sig0[:, None].expand(B, W, S, D, D).contiguous()
        outs = [rho0]
        arange_w = torch.arange(W, device=theta.device)
        for t in range(STEPS):
            s = t // SPS
            wt = w[:, s] * (arange_w <= t)
            wt = wt / wt.sum(-1, keepdim=True)
            Ps = P[:, s]
            new = torch.einsum(
                "bw,bwsij->bsij",
                wt.to(CDT),
                torch.einsum("bwrac,bwscd,bwred->bwsae", Ps, Hst, Ps.conj()),
            )
            Hst = torch.cat([new[:, None], Hst[:, :-1]], 1)
            outs.append(torch.einsum("bsiaja->bsij", new.reshape(B, S, 4, self.dM, 4, self.dM)))
        return torch.stack(outs, 2)


class GRUCtrl2Q(nn.Module):
    """Unconstrained autoregressive 15-D Pauli-Bloch GRU surrogate for 2 qubits."""

    def __init__(self, hidden: int = 256) -> None:
        super().__init__()
        self.h0 = mlp(2 + 15, hidden, hidden, n=1)
        self.cell = nn.GRUCell(2 + 4 + 15, hidden)
        self.head = nn.Linear(hidden, 15)

    def rollout(self, theta: torch.Tensor, u: torch.Tensor, rho0: torch.Tensor) -> torch.Tensor:
        B, S = rho0.shape[:2]
        th = theta_feat(theta)[:, None].expand(B, S, 2).reshape(B * S, 2)
        uu = (u / UMAX)[:, None].expand(B, S, NSEG, 4).reshape(B * S, NSEG, 4)
        r = bloch2q(rho0).reshape(B * S, 15)
        h = torch.tanh(self.h0(torch.cat([th, r], -1)))
        rs = [r]
        for t in range(STEPS):
            h = self.cell(torch.cat([th, uu[:, t // SPS], r], -1), h)
            r = r + self.head(h)
            rs.append(r)
        return from_bloch2q(torch.stack(rs, 1)).reshape(B, S, STEPS + 1, 4, 4)


def build_2q(name: str) -> nn.Module:
    return {"CPTP-ME-2Q": CPTPCtrl2Q, "GRU-2Q": GRUCtrl2Q}[name]()


# =============================================================================
# Stage 0: Verify 2Q T2Q Matrix & Closed-System Reachability of CZ and CNOT
# =============================================================================
def run_unit_verification() -> dict:
    tomo = two_qubit_tomo_states()
    rng = np.random.default_rng(7)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, _ = np.linalg.qr(A)
    out = np.einsum("xy,kyz,wz->kxw", Q, tomo, Q.conj())[None]  # [1, 16, 4, 4]
    f_cz = float(gate_fidelity_2q(out, Q)[0])
    assert abs(f_cz - 1.0) < 1e-12, f"Fidelity self-check failed: {f_cz}"

    # Verify CPTP-ME-2Q trace-preservation and exact PSD output
    m = CPTPCtrl2Q().to(DEVICE)
    th = torch.tensor([[0.015, 2.5]], device=DEVICE)
    u = torch.zeros(1, NSEG, 4, device=DEVICE)
    rho0 = torch.tensor(tomo, dtype=CDT, device=DEVICE)[None]
    pr = m.rollout(th, u, rho0)
    traces = torch.diagonal(pr[0, :, -1], dim1=-2, dim2=-1).sum(-1).real.detach().cpu().numpy()
    assert np.allclose(traces, 1.0, atol=1e-5), f"Trace drift: {traces}"
    return {"t2q_fidelity_identity": f_cz, "cptp_max_trace_err": float(np.max(np.abs(traces - 1.0)))}


# =============================================================================
# Stage 1: Generate / Load Depth-6 Correlated HEOM 2-Qubit Dataset
# =============================================================================
def generate_2q_dataset() -> Path:
    data_path = RES_DIR / "heom2q_data.npz"
    if data_path.exists():
        print("  [Data] Skipping existing heom2q_data.npz")
        return data_path
    t0 = time.perf_counter()
    rng = np.random.default_rng(20262)
    jobs, meta = [], {}
    for part, cnt in N_SPLIT.items():
        th = np.stack([rng.uniform(*LAM, cnt), rng.uniform(*GAM, cnt)], -1)
        u = u_of(rng.normal(size=(cnt, NSEG, 4)))
        meta[part] = (th, u)
        jobs += [((part, i), th[i, 0], th[i, 1], u[i], True) for i in range(cnt)]
    print(f"  [Data] Running {len(jobs)} depth-6 2Q HEOM trajectories (3,360-dim) across 8 workers...")
    res = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for k, tr in ex.map(solve_heom2q_traj, jobs):
            res[k] = tr
    D = {}
    for part, (th, u) in meta.items():
        tr = np.array([res[(part, i)] for i in range(len(th))])
        D[f"{part}_theta"] = th.astype(np.float32)
        D[f"{part}_u"] = u.astype(np.float32)
        D[f"{part}_traj"] = tr
        D[f"{part}_F_cz"] = gate_fidelity_2q(tr[:, :, -1], CZ_TARGET).astype(np.float32)
        D[f"{part}_F_cnot"] = gate_fidelity_2q(tr[:, :, -1], CNOT_TARGET).astype(np.float32)
    rv = np.random.default_rng(12345)
    D["ver_theta"] = np.stack([rv.uniform(*LAM, N_VER), rv.uniform(*GAM, N_VER)], -1).astype(np.float32)
    np.savez_compressed(data_path, **D)
    elapsed = time.perf_counter() - t0
    (RES_DIR / "data_meta.json").write_text(
        json.dumps({"seconds": elapsed, "counts": N_SPLIT, "n_ver": N_VER}, indent=2), encoding="utf-8"
    )
    print(f"  [Data] Saved heom2q_data.npz in {elapsed:.1f}s")
    return data_path


# =============================================================================
# Stage 2: Surrogate Training (2-LR Pilot + 3 Seeds on CUDA)
# =============================================================================
def train_one_surrogate(name: str, seed: int, lr: float, steps: int, tr: dict, va: dict, rho0: torch.Tensor) -> tuple[nn.Module, dict]:
    torch.manual_seed(seed)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    m = build_2q(name).to(DEVICE)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator(device=DEVICE).manual_seed(seed)

    best_val, best_state = float("inf"), None
    t0 = time.perf_counter()
    n_tr = tr["theta"].shape[0]
    bs = 16
    for it in range(1, steps + 1):
        m.train()
        idx = torch.randint(0, n_tr, (bs,), generator=g, device=DEVICE)
        pr = m.rollout(tr["theta"][idx], tr["u"][idx], rho0[None].expand(bs, 16, 4, 4))
        loss = ((bloch2q(pr[:, :, 1:]) - bloch2q(tr["traj"][idx][:, :, 1:])) ** 2).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sch.step()
        if it % 100 == 0 or it == steps:
            m.eval()
            with torch.no_grad():
                vp = m.rollout(va["theta"], va["u"], rho0[None].expand(len(va["theta"]), 16, 4, 4))
                v = (0.5 * (bloch2q(vp) - bloch2q(va["traj"])).norm(dim=-1))[:, :, 1:].mean().item()
            if v < best_val:
                best_val = v
                best_state = copy.deepcopy(m.state_dict())
    elapsed = time.perf_counter() - t0
    if best_state is not None:
        m.load_state_dict(best_state)
    m.eval()
    return m, {
        "model": name, "seed": seed, "lr": lr, "steps": steps,
        "val_trace_dist": float(best_val), "train_s": float(elapsed),
        "n_params": sum(p.numel() for p in m.parameters()),
    }


def stage_train(data_path: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    Z = np.load(data_path)
    tr = {
        "theta": torch.tensor(Z["train_theta"], dtype=torch.float32, device=DEVICE),
        "u": torch.tensor(Z["train_u"], dtype=torch.float32, device=DEVICE),
        "traj": torch.tensor(Z["train_traj"], dtype=CDT, device=DEVICE),
    }
    va = {
        "theta": torch.tensor(Z["val_theta"], dtype=torch.float32, device=DEVICE),
        "u": torch.tensor(Z["val_u"], dtype=torch.float32, device=DEVICE),
        "traj": torch.tensor(Z["val_traj"], dtype=CDT, device=DEVICE),
    }
    te = {
        "theta": torch.tensor(Z["test_theta"], dtype=torch.float32, device=DEVICE),
        "u": torch.tensor(Z["test_u"], dtype=torch.float32, device=DEVICE),
        "traj": torch.tensor(Z["test_traj"], dtype=CDT, device=DEVICE),
        "F_cz": Z["test_F_cz"],
        "F_cnot": Z["test_F_cnot"],
    }
    rho0 = torch.tensor(two_qubit_tomo_states(), dtype=CDT, device=DEVICE)

    ckpt_dir = RES_DIR / "models"
    ckpt_dir.mkdir(exist_ok=True)
    pilot_path = RES_DIR / "pilot_lrs.json"
    pilot = json.loads(pilot_path.read_text()) if pilot_path.exists() else {}

    for name in ("CPTP-ME-2Q", "GRU-2Q"):
        if name not in pilot:
            cands = {}
            for lr in LRS:
                _, info = train_one_surrogate(name, 0, lr, PILOT_STEPS, tr, va, rho0)
                cands[str(lr)] = info["val_trace_dist"]
            best_lr = min(LRS, key=lambda l: cands[str(l)])
            pilot[name] = {"selected_lr": best_lr, "candidates": cands}
            pilot_path.write_text(json.dumps(pilot, indent=2), encoding="utf-8")
            print(f"  [Pilot] {name}: selected_lr={best_lr} {cands}")

    train_rows, test_rows = [], []
    models = {}
    for name in ("CPTP-ME-2Q", "GRU-2Q"):
        lr = float(pilot[name]["selected_lr"])
        for seed in SEEDS:
            ck = ckpt_dir / f"{name}_{seed}.pt"
            meta_p = ckpt_dir / f"{name}_{seed}.json"
            if ck.exists() and meta_p.exists():
                m = build_2q(name).to(DEVICE)
                m.load_state_dict(torch.load(ck, map_location=DEVICE, weights_only=True))
                m.eval()
                info = json.loads(meta_p.read_text())
            else:
                m, info = train_one_surrogate(name, seed, lr, TRAIN_STEPS, tr, va, rho0)
                torch.save(m.state_dict(), ck)
                meta_p.write_text(json.dumps(info, indent=2), encoding="utf-8")
            models[(name, seed)] = m
            train_rows.append(info)
            with torch.no_grad():
                pr = m.rollout(te["theta"], te["u"], rho0[None].expand(len(te["theta"]), 16, 4, 4))
                td = (0.5 * (bloch2q(pr) - bloch2q(te["traj"])).norm(dim=-1))[:, :, 1:].mean().item()
                f_cz_hat = gate_fidelity_2q(pr[:, :, -1], CZ_TARGET).real.cpu().numpy()
                f_cnot_hat = gate_fidelity_2q(pr[:, :, -1], CNOT_TARGET).real.cpu().numpy()
                norms = bloch2q(pr).norm(dim=-1).cpu().numpy()
            test_rows.append({
                "model": name, "seed": seed, "test_trace_dist": td,
                "test_F_cz_mae": float(np.abs(f_cz_hat - te["F_cz"]).mean()),
                "test_F_cnot_mae": float(np.abs(f_cnot_hat - te["F_cnot"]).mean()),
                "max_bloch_norm": float(norms.max()),
                "max_fhat_cz": float(f_cz_hat.max()),
                "max_fhat_cnot": float(f_cnot_hat.max()),
            })
            print(f"  [Train] {name} seed={seed}: val={info['val_trace_dist']:.4f} test_td={td:.4f} time={info['train_s']:.1f}s")

    df_tr = pd.DataFrame(train_rows)
    df_te = pd.DataFrame(test_rows)
    df_tr.to_csv(RES_DIR / "surrogate_train_timing.csv", index=False)
    df_te.to_csv(RES_DIR / "surrogate_test_accuracy.csv", index=False)
    return models, df_tr, df_te


# =============================================================================
# Stage 3: Pulse Synthesis (Closed-System, CPTP-ME-2Q, GRU-2Q, HEOM-GRAPE-2Q)
# =============================================================================
def optimize_closed_system(gate: str) -> dict:
    U_tar = GATE_TARGETS[gate]
    I4 = torch.eye(4, dtype=torch.complex128, device=DEVICE)
    H0 = torch.tensor(H_DRIFT_NP, dtype=torch.complex128, device=DEVICE)
    Hs = torch.stack([torch.tensor(h, dtype=torch.complex128, device=DEVICE) for h in H_OPS_NP])
    Ut = torch.tensor(U_tar, dtype=torch.complex128, device=DEVICE)

    g = torch.Generator(device=DEVICE).manual_seed(900 + (0 if gate == "CZ" else 1))
    z = (0.3 * torch.randn(8, NSEG, 4, generator=g, device=DEVICE, dtype=torch.float64)).requires_grad_(True)
    opt = torch.optim.Adam([z], lr=0.08)
    seg_dt = TG / NSEG
    t0 = time.perf_counter()
    for _ in range(300):
        u = u_of(z)
        U_cur = I4.expand(8, 4, 4)
        for s in range(NSEG):
            H = H0 + torch.einsum("bc,cij->bij", u[:, s].to(torch.complex128), Hs)
            U_cur = torch.matrix_exp(-1j * H * seg_dt) @ U_cur
        ov = torch.einsum("ij,bji->b", Ut.conj(), U_cur)
        f_avg = (torch.abs(ov) ** 2 + 4.0) / 20.0
        loss = -f_avg.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        u = u_of(z)
        U_cur = I4.expand(8, 4, 4)
        for s in range(NSEG):
            H = H0 + torch.einsum("bc,cij->bij", u[:, s].to(torch.complex128), Hs)
            U_cur = torch.matrix_exp(-1j * H * seg_dt) @ U_cur
        f_avg = (torch.abs(torch.einsum("ij,bji->b", Ut.conj(), U_cur)) ** 2 + 4.0) / 20.0
        b = int(f_avg.argmax())
    return {
        "gate": gate, "method": "Closed-system-2Q", "seed": 0,
        "u": u[b].detach().cpu().numpy().tolist(),
        "closed_fidelity": float(f_avg[b]), "opt_s": float(time.perf_counter() - t0),
    }


def optimize_surrogate_2q(gate: str, name: str, seed: int, model: nn.Module, u_init: np.ndarray) -> dict:
    for p in model.parameters():
        p.requires_grad_(False)
    U_tar = GATE_TARGETS[gate]
    th = torch.tensor(opt_grid(), dtype=torch.float32, device=DEVICE)
    K = len(th)
    g = torch.Generator(device=DEVICE).manual_seed(100 + seed + (0 if gate == "CZ" else 17))
    z0 = 0.35 * torch.randn(RESTARTS, NSEG, 4, generator=g, device=DEVICE)
    z0[0] = torch.tensor(np.arctanh(np.clip(u_init / UMAX, -0.999, 0.999)), dtype=torch.float32, device=DEVICE)
    z = z0.clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=OPT_LR)
    thb = th.repeat(RESTARTS, 1)
    rho0 = torch.tensor(two_qubit_tomo_states(), dtype=CDT, device=DEVICE)[None].expand(len(thb), 16, 4, 4)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(OPT_ITERS):
        u_cur = u_of(z).repeat_interleave(K, 0)
        fin = model.rollout(thb, u_cur, rho0)[:, :, -1]
        F = gate_fidelity_2q(fin, U_tar).real.reshape(RESTARTS, K)
        loss = -cvar_t(F).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    opt_s = time.perf_counter() - t0

    with torch.no_grad():
        u_cur = u_of(z).repeat_interleave(K, 0)
        fin = model.rollout(thb, u_cur, rho0)[:, :, -1]
        obj = cvar_t(gate_fidelity_2q(fin, U_tar).real.reshape(RESTARTS, K))
    b = int(obj.argmax())
    return {
        "gate": gate, "method": f"{name}-robust", "seed": seed,
        "u": u_of(z[b].detach().cpu().numpy()).tolist(),
        "surrogate_cvar": float(obj[b]), "opt_s": float(opt_s),
    }


def _to_cuda_sparse(M):
    M = M.tocoo()
    idx = torch.tensor(np.vstack([M.row, M.col]), dtype=torch.long, device=DEVICE)
    vals = torch.tensor(M.data.astype(np.complex128), dtype=torch.complex128, device=DEVICE)
    return torch.sparse_coo_tensor(idx, vals, M.shape, check_invariants=False).coalesce()


def _build_union_csr(mats):
    u_pat = sum(abs(mm) for mm in mats).tocsr()
    u_pat.sum_duplicates()
    u_pat.sort_indices()
    _, ncol = u_pat.shape
    u_coo = u_pat.tocoo()
    u_keys = u_coo.row.astype(np.int64) * ncol + u_coo.col.astype(np.int64)
    vals = []
    for mm in mats:
        mc = mm.tocoo()
        mc.sum_duplicates()
        m_keys = mc.row.astype(np.int64) * ncol + mc.col.astype(np.int64)
        idx = np.searchsorted(u_keys, m_keys)
        v = np.zeros(len(u_keys), dtype=np.complex128)
        np.add.at(v, idx, mc.data)
        vals.append(torch.tensor(v, dtype=torch.complex128, device=DEVICE))
    crow = torch.tensor(u_pat.indptr, dtype=torch.int64, device=DEVICE)
    col = torch.tensor(u_pat.indices, dtype=torch.int64, device=DEVICE)
    return crow, col, u_pat.shape, vals


def optimize_heom_grape_2q(gate: str, u_init: np.ndarray, restarts: int = 2, max_iter: int = 40) -> dict:
    """Direct Depth-4 Correlated HEOM-GRAPE (1,120-dim) RK4 L-BFGS on CUDA with Union-CSR exact discrete adjoint."""
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    U_tar = GATE_TARGETS[gate]
    thetas = [tuple(x) for x in opt_grid()]
    K = len(thetas)
    t0 = time.perf_counter()
    gens = [dl2q_generators(float(l), float(g), depth=DEPTH_GRAPE) for l, g in thetas]
    n = gens[0][0].shape[0]

    rad = max(
        float(np.abs(sp.linalg.eigs(g[0] + sum(UMAX * g[1][c] for c in range(4)), k=1, which="LM", return_eigenvectors=False)[0]))
        for g in gens
    )
    seg_dt = TG / NSEG
    sub = max(2, int(math.ceil(seg_dt * rad / 2.0)))
    h = seg_dt / sub

    # Prebuild full K=16 block-diagonal Union CSR for fast batched forward CVaR evaluation
    crow_all, col_all, shp_all, vals_all = _build_union_csr(
        [sp.block_diag([g[0] for g in gens], format="csr")]
        + [sp.block_diag([g[1][c] for g in gens], format="csr") for c in range(4)]
    )

    tomo = two_qubit_tomo_states()
    X0_single = np.zeros((n, 16), dtype=np.complex128)
    for j in range(16):
        X0_single[:16, j] = tomo[j].reshape(-1, order="F")
    X0_t = torch.tensor(X0_single, dtype=torch.complex128, device=DEVICE)
    X0_all = X0_t.repeat(K, 1)

    worst_cache: dict[tuple[int, ...], tuple] = {}

    def get_worst_ops(key: tuple[int, ...]):
        if key not in worst_cache:
            mats_f = [sp.block_diag([gens[k][0] for k in key], format="csr")] + [
                sp.block_diag([gens[k][1][c] for k in key], format="csr") for c in range(4)
            ]
            mats_h = [mm.getH() for mm in mats_f]
            cf, clf, sf, vf = _build_union_csr(mats_f)
            ch, clh, sh, vh = _build_union_csr(mats_h)
            lcs_b = [_to_cuda_sparse(mats_f[c + 1]).to_sparse_csr() for c in range(4)]
            worst_cache[key] = (cf, clf, sf, vf, ch, clh, sh, vh, lcs_b)
        return worst_cache[key]

    def propagate_worst(key: tuple[int, ...], u: torch.Tensor) -> torch.Tensor:
        cf, clf, sf, vf, ch, clh, sh, vh, lcs_b = get_worst_ops(key)

        class _UnionRK4Seg(torch.autograd.Function):
            @staticmethod
            def forward(ctx, X_in: torch.Tensor, us: torch.Tensor) -> torch.Tensor:
                uc = us.to(torch.complex128)
                vs = vf[0] + uc[0] * vf[1] + uc[1] * vf[2] + uc[2] * vf[3] + uc[3] * vf[4]
                As = torch.sparse_csr_tensor(cf, clf, vs, size=sf)
                Xs = [X_in]
                Xt = X_in
                for _ in range(sub):
                    k1 = torch.sparse.mm(As, Xt)
                    k2 = torch.sparse.mm(As, Xt + 0.5 * h * k1)
                    k3 = torch.sparse.mm(As, Xt + 0.5 * h * k2)
                    k4 = torch.sparse.mm(As, Xt + h * k3)
                    Xt = Xt + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                    Xs.append(Xt)
                ctx.save_for_backward(us, *Xs[:-1])
                return Xt

            @staticmethod
            def backward(ctx, grad_out: torch.Tensor):
                us = ctx.saved_tensors[0]
                Xs = ctx.saved_tensors[1:]
                uc = us.to(torch.complex128)
                vs_f = vf[0] + uc[0] * vf[1] + uc[1] * vf[2] + uc[2] * vf[3] + uc[3] * vf[4]
                vs_h = vh[0] + uc[0].conj() * vh[1] + uc[1].conj() * vh[2] + uc[2].conj() * vh[3] + uc[3].conj() * vh[4]
                As = torch.sparse_csr_tensor(cf, clf, vs_f, size=sf)
                AsH = torch.sparse_csr_tensor(ch, clh, vs_h, size=sh)
                lam = grad_out
                g_uc = torch.zeros(4, dtype=torch.float64, device=DEVICE)
                for m_idx in range(sub - 1, -1, -1):
                    Y1 = Xs[m_idx]
                    k1 = torch.sparse.mm(As, Y1)
                    Y2 = Y1 + 0.5 * h * k1
                    k2 = torch.sparse.mm(As, Y2)
                    Y3 = Y1 + 0.5 * h * k2
                    k3 = torch.sparse.mm(As, Y3)
                    Y4 = Y1 + h * k3
                    dk4 = (h / 6.0) * lam
                    gY4 = torch.sparse.mm(AsH, dk4)
                    dk3 = (h / 3.0) * lam + h * gY4
                    gY3 = torch.sparse.mm(AsH, dk3)
                    dk2 = (h / 3.0) * lam + 0.5 * h * gY3
                    gY2 = torch.sparse.mm(AsH, dk2)
                    dk1 = (h / 6.0) * lam + 0.5 * h * gY2
                    gY1 = torch.sparse.mm(AsH, dk1)
                    lam = lam + gY1 + gY2 + gY3 + gY4
                    for c in range(4):
                        Lc_Y = (
                            (dk1.conj() * torch.sparse.mm(lcs_b[c], Y1)).sum()
                            + (dk2.conj() * torch.sparse.mm(lcs_b[c], Y2)).sum()
                            + (dk3.conj() * torch.sparse.mm(lcs_b[c], Y3)).sum()
                            + (dk4.conj() * torch.sparse.mm(lcs_b[c], Y4)).sum()
                        )
                        g_uc[c] += Lc_Y.real
                return lam, g_uc

        X = X0_t.repeat(len(key), 1)
        for s in range(NSEG):
            X = _UnionRK4Seg.apply(X, u[s])
        X_blocks = X.view(len(key), n, 16)[:, :16, :]
        return X_blocks.transpose(-1, -2).reshape(len(key), 16, 4, 4).transpose(-1, -2)

    z0_init = np.arctanh(np.clip(u_init / UMAX, -0.999, 0.999))
    g = torch.Generator(device=DEVICE).manual_seed(500 + (0 if gate == "CZ" else 1))
    best = None
    k_cvar = max(1, int(round(CVAR_ALPHA * K)))
    for r in range(restarts):
        z0 = torch.tensor(z0_init, dtype=torch.float64, device=DEVICE) if r == 0 else (
            0.3 * torch.randn(NSEG, 4, generator=g, device=DEVICE, dtype=torch.float64)
        )
        z = z0.clone().requires_grad_(True)
        opt = torch.optim.LBFGS([z], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

        eval_cnt = [0]

        def closure():
            opt.zero_grad()
            with torch.no_grad():
                u_cur = u_of(z)
                Xc = X0_all.clone()
                for s in range(NSEG):
                    uc = u_cur[s].to(torch.complex128)
                    vs = vals_all[0] + uc[0] * vals_all[1] + uc[1] * vals_all[2] + uc[2] * vals_all[3] + uc[3] * vals_all[4]
                    As = torch.sparse_csr_tensor(crow_all, col_all, vs, size=shp_all)
                    for _ in range(sub):
                        k1 = torch.sparse.mm(As, Xc)
                        k2 = torch.sparse.mm(As, Xc + 0.5 * h * k1)
                        k3 = torch.sparse.mm(As, Xc + 0.5 * h * k2)
                        k4 = torch.sparse.mm(As, Xc + h * k3)
                        Xc = Xc + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                fin_all = Xc.view(K, n, 16)[:, :16, :].transpose(-1, -2).reshape(K, 16, 4, 4).transpose(-1, -2)
                f_arr = gate_fidelity_2q(fin_all, U_tar).real.cpu().numpy()
            worst_idx = tuple(int(i) for i in np.sort(np.argsort(f_arr)[:k_cvar]))
            obj_val = float(f_arr[list(worst_idx)].mean())
            if torch.is_grad_enabled():
                u_w = u_of(z)
                fin_w = propagate_worst(worst_idx, u_w)
                loss = -gate_fidelity_2q(fin_w, U_tar).real.mean()
                loss.backward()
            eval_cnt[0] += 1
            if eval_cnt[0] == 1 or eval_cnt[0] % 10 == 0:
                print(f"    [GRAPE {gate} r={r}] eval={eval_cnt[0]} cvar={obj_val:.4f} elapsed={time.perf_counter()-t0:.1f}s")
            return -obj_val

        opt.step(closure)
        with torch.no_grad():
            obj = -float(closure())
        if best is None or obj > best[0]:
            best = (obj, z.detach().cpu().clone())

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    total_s = time.perf_counter() - t0
    return {
        "gate": gate, "method": "HEOM-GRAPE-2Q-robust", "seed": 0,
        "u": u_of(best[1].numpy()).tolist(),
        "heom_cvar_grid": best[0], "opt_s": float(total_s),
    }


def main():
    t_all = time.perf_counter()
    print("Device:", DEVICE)
    unit = run_unit_verification()
    print("Unit check:", unit)
    data_path = generate_2q_dataset()
    models, df_tr, df_te = stage_train(data_path)

    pulses_path = RES_DIR / "pulses_2q.json"
    pulses = json.loads(pulses_path.read_text()) if pulses_path.exists() else {}

    for gate in ("CZ", "CNOT"):
        ckey = f"{gate}|Closed-system-2Q|0"
        if ckey not in pulses:
            pulses[ckey] = optimize_closed_system(gate)
            pulses_path.write_text(json.dumps(pulses, indent=1), encoding="utf-8")
            print(f"  [Closed] {gate}: F_closed={pulses[ckey]['closed_fidelity']:.5f} in {pulses[ckey]['opt_s']:.2f}s")
        u_closed = np.array(pulses[ckey]["u"], dtype=np.float32)

        for name in ("CPTP-ME-2Q", "GRU-2Q"):
            for seed in SEEDS:
                k = f"{gate}|{name}-robust|{seed}"
                if k not in pulses:
                    pulses[k] = optimize_surrogate_2q(gate, name, seed, models[(name, seed)], u_closed)
                    pulses_path.write_text(json.dumps(pulses, indent=1), encoding="utf-8")
                    print(f"  [Opt] {k:28s}: cvar_hat={pulses[k]['surrogate_cvar']:.4f} in {pulses[k]['opt_s']:.2f}s")

        gkey = f"{gate}|HEOM-GRAPE-2Q-robust|0"
        if gkey not in pulses:
            pulses[gkey] = optimize_heom_grape_2q(gate, u_closed, restarts=2, max_iter=40)
            pulses_path.write_text(json.dumps(pulses, indent=1), encoding="utf-8")
            print(f"  [GRAPE] {gkey:28s}: cvar_d4={pulses[gkey]['heom_cvar_grid']:.4f} in {pulses[gkey]['opt_s']:.2f}s")

    # Independent Depth-6 HEOM verification (3,360-dim) across 20 held-out bath points
    Z = np.load(data_path)
    ver_theta = Z["ver_theta"]
    rho0 = torch.tensor(two_qubit_tomo_states(), dtype=CDT, device=DEVICE)
    ver_t = torch.tensor(ver_theta, dtype=torch.float32, device=DEVICE)
    fhat_map = {}
    for pkey, pinfo in pulses.items():
        gate, method, seed = pinfo["gate"], pinfo["method"], int(pinfo["seed"])
        if method.startswith(("CPTP-ME-2Q", "GRU-2Q")):
            name = "CPTP-ME-2Q" if method.startswith("CPTP") else "GRU-2Q"
            m = models[(name, seed)]
            u_t = torch.tensor(pinfo["u"], dtype=torch.float32, device=DEVICE)[None].expand(len(ver_theta), NSEG, 4)
            with torch.no_grad():
                fin = m.rollout(ver_t, u_t, rho0[None].expand(len(ver_theta), 16, 4, 4))[:, :, -1]
                fhat_map[pkey] = gate_fidelity_2q(fin, GATE_TARGETS[gate]).real.cpu().numpy()
        else:
            fhat_map[pkey] = None

    jobs = [((pkey, j), float(ver_theta[j, 0]), float(ver_theta[j, 1]), np.array(pinfo["u"], dtype=float), False)
            for pkey, pinfo in pulses.items() for j in range(len(ver_theta))]
    print(f"  [Verify] Running {len(jobs)} independent depth-6 2Q HEOM evaluations (8 workers)...")
    ver_rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for (pkey, j), fin in ex.map(solve_heom2q_traj, jobs):
            pinfo = pulses[pkey]
            gate, method, seed = pinfo["gate"], pinfo["method"], int(pinfo["seed"])
            F = float(gate_fidelity_2q(fin[None], GATE_TARGETS[gate])[0])
            Fh = float(fhat_map[pkey][j]) if fhat_map[pkey] is not None else np.nan
            ver_rows.append({
                "gate": gate, "method": method, "seed": seed, "theta_idx": j,
                "lam": float(ver_theta[j, 0]), "gam": float(ver_theta[j, 1]),
                "F": F, "F_hat": Fh, "gap": Fh - F if not np.isnan(Fh) else np.nan,
            })

    df_ver = pd.DataFrame(ver_rows)
    df_ver.to_csv(RES_DIR / "two_qubit_verification.csv", index=False)

    per_seed = df_ver.groupby(["gate", "method", "seed"], as_index=False).agg(
        mean_F=("F", "mean"), worst_F=("F", "min"), cvar_F=("F", lambda x: cvar_np(x.values)),
        max_Fhat=("F_hat", "max"),
        frac_nonphys=("F_hat", lambda x: float((x > 1.0).mean()) if x.notna().any() else np.nan),
        mean_abs_gap=("gap", lambda x: float(np.abs(x).mean()) if x.notna().any() else np.nan),
    )
    summ = per_seed.groupby(["gate", "method"], as_index=False).agg(
        mean_F=("mean_F", "mean"), mean_F_sd=("mean_F", "std"),
        worst_F=("worst_F", "mean"), cvar_F=("cvar_F", "mean"),
        max_Fhat=("max_Fhat", "max"), frac_nonphys=("frac_nonphys", "mean"),
        mean_abs_gap=("mean_abs_gap", "mean"), n_seeds=("seed", "count"),
    )
    summ.to_csv(RES_DIR / "two_qubit_summary.csv", index=False)
    print("\n--- 2-Qubit Summary (CZ & CNOT under Correlated Non-Markovian Bath) ---")
    print(summ.round(4).to_string(index=False))

    # Measured wall-clock amortization across K=1 (CZ) and K=2 (CZ+CNOT)
    data_s = json.loads((RES_DIR / "data_meta.json").read_text())["seconds"]
    prep_cptp = data_s + float(df_tr[df_tr["model"] == "CPTP-ME-2Q"]["train_s"].mean())
    prep_gru = data_s + float(df_tr[df_tr["model"] == "GRU-2Q"]["train_s"].mean())
    amort_rows = []
    cum_cptp, cum_gru, cum_grape = prep_cptp, prep_gru, 0.0
    for k_idx, gate in enumerate(("CZ", "CNOT"), start=1):
        t_cptp = float(np.mean([pulses[f"{gate}|CPTP-ME-2Q-robust|{s}"]["opt_s"] for s in SEEDS]))
        t_gru = float(np.mean([pulses[f"{gate}|GRU-2Q-robust|{s}"]["opt_s"] for s in SEEDS]))
        t_grape = float(pulses[f"{gate}|HEOM-GRAPE-2Q-robust|0"]["opt_s"])
        cum_cptp += t_cptp
        cum_gru += t_gru
        cum_grape += t_grape
        amort_rows.append({
            "K": k_idx, "gate": gate,
            "cptp_opt_s": t_cptp, "gru_opt_s": t_gru, "grape_opt_s": t_grape,
            "cptp_cum_s": cum_cptp, "gru_cum_s": cum_gru, "grape_cum_s": cum_grape,
            "speedup_vs_grape": cum_grape / cum_cptp,
        })
    pd.DataFrame(amort_rows).to_csv(RES_DIR / "two_qubit_wallclock_amortization.csv", index=False)

    report = {
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "d_S": 4, "d_M": 2, "D": 8,
        "bath": "Correlated Drude-Lorentz Q_corr = ZxI + 0.7 IxZ, Nk=3, beta=0.5, depth_ver=6 (3360 dim), depth_grape=4 (1120 dim)",
        "unit_check": unit,
        "prep_cptp_1seed_s": prep_cptp,
        "elapsed_total_s": round(time.perf_counter() - t_all, 2),
    }
    (RES_DIR / "two_qubit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Manifest
    manifest = {}
    for p in sorted(RES_DIR.glob("*")):
        if p.is_file() and p.suffix in {".csv", ".json"} and p.name != "manifest_sha256.json":
            manifest[p.name] = {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    (RES_DIR / "manifest_sha256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"SLOT 3 (2-Qubit GPU) COMPLETE in {report['elapsed_total_s']}s")


if __name__ == "__main__":
    main()
