"""Programme theory T-A: capacity of finite-memory CPTP embeddings for spin-boson dynamics (constructive check).

Construction. HEOM (QD3SET-1) uses C_K(t) = sum_{k<=K} c_k exp(-nu_k t) (Drude-Lorentz, K Matsubara terms) plus a
Markovian terminator (collapse operator sqrt(2 delta) sigma_z). Fit C_K on t in [0, 20] by PHYSICAL pseudomodes,
C_M(t) = sum_j w_j exp(-(i Omega_j + Gamma_j / 2) t), w_j >= 0 (non-negative least squares on a dictionary, then the M
largest weights refitted). Each term is the zero-temperature correlation of a damped bosonic mode (frequency Omega_j,
Lindblad rate Gamma_j, coupling sqrt(w_j) sigma_z (a + a^dag)); truncating each mode at n Fock levels gives a Lindblad
generator L on C^2 (x) C^{n^M}; exp(L dt) is CPTP, so the construction is an exact member of the CPTP memory-embedding
class with W = 1, d_M = n^M, tau = vacuum. Its error against the QD3SET-1 reference is a constructive upper bound on the
best error achievable in the class at that memory dimension.

Obstruction found while testing: for Drude-Lorentz, Im C(0+) = -lambda gamma while every finite set of physical modes has
Im C(0) = 0; the 1/omega tail of J needs arbitrarily high-frequency modes.

Comparison: the learned amortized CPTP-ME (Paper 2, d_M = 2, W = 8, R1) on the same held-out test sets, same metric
(mean trace distance over t in (0, 20], dt = 0.1).
"""
import io
import json
import re
import time
import zipfile

import numpy as np
import qutip as qt
from qutip.solver.heom import DrudeLorentzBath
from scipy.optimize import nnls

ZIP = "F:/Quantum_Claude/paper2_nm/data/raw_qd3set/SB.zip"
SPLITS = "F:/Quantum_Claude/paper2_nm/ledgers/splits.json"
TE = "F:/Quantum_Claude/paper2_nm/results2/run/traj_errors.npz"
K_OF_BETA = {0.1: 2, 0.25: 3, 0.5: 3, 0.75: 4, 1.0: 5}
TG = np.round(np.arange(0, 20.0001, 0.05), 10)
TFIT = np.unique(np.concatenate([np.arange(0, 1, 0.005), TG]))


def params(name):
    p = dict(re.findall(r"(epsilon|Delta|lambda|gamma|beta)-([0-9.]+?)(?=_|$)", name))
    return float(p["epsilon"]), float(p["Delta"]), float(p["lambda"]), float(p["gamma"]), float(p["beta"])


def target(lam, gam, beta, t):
    bath = DrudeLorentzBath(qt.sigmaz(), lam=lam, gamma=gam, T=1 / beta, Nk=K_OF_BETA[beta])
    C = np.zeros_like(t, dtype=complex)  # C(t) = sum_R ck e^{-vk t} + i sum_I ck e^{-vk t} (QuTiP convention)
    for e in bath.exponents:
        k = e.type.name
        if k == "R":
            C += e.ck * np.exp(-e.vk * t)
        elif k == "I":
            C += 1j * e.ck * np.exp(-e.vk * t)
        elif k == "RI":
            C += (e.ck + 1j * e.ck2) * np.exp(-e.vk * t)
    delta, _ = bath.terminator()
    nus = np.array([float(np.real(e.vk)) for e in bath.exponents])
    return C, float(np.real(delta)), nus


def fit(C, M, gam, nus):
    wpos = np.geomspace(0.25, 30 * max(gam, 2), 30)
    Om = np.concatenate([-wpos[::-1], [0.0], wpos])
    Ga = np.geomspace(0.05, 4 * max(nus.max(), gam), 40)
    keys = [(o, g) for o in Om for g in Ga] + [(0.0, 2 * nu) for nu in nus]
    A = np.array([np.exp(-(1j * o + g / 2) * TFIT) for o, g in keys]).T
    q = np.sqrt(np.gradient(TFIT))[:, None]  # quadrature weights: least squares approximates the integral of |dC|^2
    Ar, b = np.vstack([q * A.real, q * A.imag]), np.concatenate([q[:, 0] * C.real, q[:, 0] * C.imag])
    w_all, _ = nnls(Ar, b, maxiter=20000)
    top = []
    for _ in range(M):  # greedy forward selection, each candidate scored by the weighted NNLS residual
        best = None
        for j in range(len(keys)):
            if j in top:
                continue
            w, r = nnls(Ar[:, top + [j]], b)
            if best is None or r < best[0]:
                best = (r, j)
        top.append(best[1])
    w, _ = nnls(Ar[:, top], b)
    err = np.abs(A[:, top] @ w - C)
    return [(keys[j][0], keys[j][1], wj) for j, wj in zip(top, w) if wj > 1e-12], float(np.trapezoid(err, TFIT)), int((w_all > 1e-8).sum())


def simulate(eps, Delta, modes, delta, ncut):
    M = len(modes)
    I2, Im = qt.qeye(2), qt.qeye(ncut)

    def op(sys_op, k=None, mode_op=None):
        return qt.tensor([sys_op] + [mode_op if j == k else Im for j in range(M)])

    a = [op(I2, k, qt.destroy(ncut)) for k in range(M)]
    sz = op(qt.sigmaz())
    H = eps * sz + Delta * op(qt.sigmax())
    c_ops = [np.sqrt(2 * delta) * sz] if delta > 0 else []
    for k, (Om, Ga, w) in enumerate(modes):
        H += Om * a[k].dag() * a[k] + np.sqrt(w) * sz * (a[k] + a[k].dag())
        c_ops.append(np.sqrt(Ga) * a[k])
    rho0 = qt.tensor([qt.basis(2, 0).proj()] + [qt.basis(ncut, 0).proj() for _ in range(M)])
    res = qt.mesolve(H, rho0, TG, c_ops, options={"store_states": True, "atol": 1e-8, "rtol": 1e-6, "nsteps": 500000, "progress_bar": False})
    return np.array([s.ptrace(0).full() for s in res.states])


def tdist(a, b):
    return np.array([0.5 * np.abs(np.linalg.eigvalsh(0.5 * ((x - y) + (x - y).conj().T))).sum() for x, y in zip(a, b)])


def main():
    z = zipfile.ZipFile(ZIP)
    test = json.load(open(SPLITS))["test"]
    T = dict(np.load(TE))
    learned = np.mean([T[f"R1|CPTP-ME (W8,dM2)|{s}|test"] for s in (0, 1, 2)], 0)  # [160, 201]
    picks = []
    for beta in (0.1, 0.25, 0.5, 0.75, 1.0, None):
        for slow in (True, False):
            for i, n in enumerate(test):
                e, D, l, g, b = params(n)
                if (beta is None or b == beta) and (g <= 2 if slow else g >= 6) and l >= 0.3 and (i, n) not in picks:
                    picks.append((i, n))
                    break
    picks = picks[:12]
    rows = []
    for i, name in picks:
        eps, Delta, lam, gam, beta = params(name)
        C, delta, nus = target(lam, gam, beta, TFIT)
        ref = np.load(io.BytesIO(z.read(f"SB/data/{name}.npy")), allow_pickle=False)[:, 1:].reshape(-1, 2, 2)
        n_ref = min(len(ref), len(TG))
        for M in (1, 2, 3, 4):
            modes, cerr, n_active = fit(C, M, gam, nus)
            for ncut in {1: (8, 12), 2: (6, 8), 3: (5, 6), 4: (4,)}[M]:
                t0 = time.time()
                rho = simulate(eps, Delta, modes, delta, ncut)
                td = tdist(rho[:n_ref:2], ref[:n_ref:2])  # dt = 0.1 as in Paper 2
                rows.append(dict(set=name, M=M, ncut=ncut, d_M=ncut ** M, corr_err_L1=cerr, nnls_active_modes=n_active,
                                 pseudomode_td_mean=float(td[1:].mean()), pseudomode_td_max=float(td.max()),
                                 learned_cptpme_dM2_td_mean=float(learned[i, 1:].mean()), seconds=time.time() - t0))
                print(rows[-1], flush=True)
                json.dump(rows, open(__file__.replace(".py", "_v2_12sets.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
