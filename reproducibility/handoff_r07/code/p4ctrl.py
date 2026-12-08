"""Paper 4: bath-robust X-gate control of a qubit in a non-Markovian Drude-Lorentz bath through a control-conditioned
CPTP memory surrogate, verified with HEOM. Contract: ledgers/experiment_contract.json (QIN-P4-v2).

Stages: gen, pilot, train, opt, es, verify, report.
Usage: python p4ctrl.py --out OUT [--stage all|...] [--quick] [--workers 4]

System: H(t) = u_x(t) sigma_x + u_y(t) sigma_y, |u| <= 2 (u = 2 tanh z), 8 segments over T = 4, dt = 0.1;
bath coupling sigma_z, Drude-Lorentz (lambda, gamma), beta = 0.5, 3 Matsubara terms + terminator, HEOM depth 6.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn

DEV = torch.device("cpu")
CDT = torch.complex64
NSEG, TG, DT = 8, 4.0, 0.1
STEPS = 40
SPS = STEPS // NSEG
UMAX, BETA, NK, DEPTH = 2.0, 0.5, 3, 6
LAM, GAM = (0.01, 0.05), (1.0, 4.0)
N_SPLIT = dict(train=150, val=30, test=40)
N_VER = 25
LRS, PILOT_STEPS, TRAIN_STEPS, SEEDS = (1e-3, 3e-3), 300, 1000, (0, 1, 2)
CVAR_ALPHA, OPT_LR, OPT_ITERS, RESTARTS = 0.25, 0.05, 300, 4
ES_BUDGET, ES_REF_BUDGET, ES_LAMBDA, ES_SIGMA0 = 150, 1500, 4, 0.5
SURR = ("CPTP-ME", "GRU")
Z0 = math.atanh(math.pi / 8 / UMAX)  # closed-system pulse: constant u_x = pi/8 (area pi/2 over T = 4)


# ============================================================================ physics helpers (numpy)
def tomo_states():
    k = [np.array([1, 0]), np.array([0, 1]), np.array([1, 1]) / np.sqrt(2), np.array([1, 1j]) / np.sqrt(2)]
    return np.array([np.outer(v, v.conj()) for v in k], dtype=complex)


SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)
U_TARGET = -1j * SX  # exp(-i pi/2 sigma_x)


def imgs_from_tomo(out):
    """out [..., 4, 2, 2] images of |0>,|1>,|+>,|+i> -> images of E00, E01, E10, E11."""
    E00, E11, Pp, Pi = out[..., 0, :, :], out[..., 1, :, :], out[..., 2, :, :], out[..., 3, :, :]
    a, b = 2 * Pp - E00 - E11, 2 * Pi - E00 - E11
    st = np if isinstance(out, np.ndarray) else torch
    return st.stack([E00, 0.5 * (a + 1j * b), 0.5 * (a - 1j * b), E11], -3)


def gate_fidelity(out):
    """average gate fidelity of the map given by final tomographic outputs out [..., 4, 2, 2] w.r.t. U_TARGET."""
    I = imgs_from_tomo(out)
    st = np if isinstance(out, np.ndarray) else torch
    U = U_TARGET if st is np else torch.tensor(U_TARGET, dtype=out.dtype)
    # F_pro = (1/d^2) sum_ij <U E_ij U^dag, Phi(E_ij)>_HS  with E_ij = |i><j|
    E = np.zeros((4, 2, 2), dtype=complex)
    for k, (i, j) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        E[k, i, j] = 1
    TU = np.einsum("xy,kyz,wz->kxw", U_TARGET, E, U_TARGET.conj())
    if st is np:
        fpro = np.real(np.einsum("kxy,...kxy->...", TU.conj(), I)) / 4
    else:
        fpro = torch.real(torch.einsum("kxy,...kxy->...", torch.tensor(TU.conj(), dtype=out.dtype), I)) / 4
    return (2 * fpro + 1) / 3


def u_of(z):
    return UMAX * (np.tanh(z) if isinstance(z, np.ndarray) else torch.tanh(z))


def theta_feat(theta):
    lo = torch.tensor([LAM[0], GAM[0]])
    hi = torch.tensor([LAM[1], GAM[1]])
    return (theta - lo) / (hi - lo)


def opt_grid():
    return np.array([(l, g) for l in np.linspace(*LAM, 4) for g in np.linspace(*GAM, 4)])


# ============================================================================ HEOM (QuTiP)
def heom(job):
    """job = (key, lam, gam, u [NSEG, 2]) -> (key, traj [4, STEPS+1, 2, 2], seconds)."""
    import qutip as qt
    from qutip.solver.heom import DrudeLorentzBath, HEOMSolver
    key, lam, gam, u = job
    t0 = time.time()
    seg = TG / NSEG
    fx = lambda t, a=np.array(u)[:, 0]: float(a[min(int(t / seg), NSEG - 1)])
    fy = lambda t, a=np.array(u)[:, 1]: float(a[min(int(t / seg), NSEG - 1)])
    H = qt.QobjEvo([[qt.sigmax(), fx], [qt.sigmay(), fy]])
    bath = DrudeLorentzBath(qt.sigmaz(), lam=lam, gamma=gam, T=1 / BETA, Nk=NK)
    _, term = bath.terminator()
    solver = HEOMSolver(qt.liouvillian(H) + term, bath, max_depth=DEPTH,
                        options={"nsteps": 50000, "store_states": True, "progress_bar": False, "atol": 1e-9, "rtol": 1e-7, "max_step": seg / 4})
    tl = np.round(np.arange(STEPS + 1) * DT, 10)
    out = np.array([[s.full() for s in solver.run(qt.Qobj(r), tl).states] for r in tomo_states()])
    return key, out, time.time() - t0


def heom_many(jobs, workers, pool=None):
    res = {}
    if pool is None:
        with Pool(workers) as p:
            return heom_many(jobs, workers, p)
    for key, out, el in pool.imap_unordered(heom, jobs):
        res[key] = (out, el)
    return res


# ============================================================================ surrogates (torch)
def mlp(i, h, o, n=2):
    layers, d = [], i
    for _ in range(n):
        layers += [nn.Linear(d, h), nn.SiLU()]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


def isometry(W):
    Q, R = torch.linalg.qr(W)
    d = torch.diagonal(R, dim1=-2, dim2=-1)
    return Q * (d / d.abs().clamp_min(1e-12)).conj().unsqueeze(-2)


P2 = torch.tensor(np.array([np.eye(2), SX, SY, SZ]), dtype=CDT)


def bloch(rho):
    return torch.real(torch.einsum("...ab,kba->...k", rho, P2[1:].to(rho.dtype)))


def from_bloch(r):
    return 0.5 * (P2[0] + torch.einsum("...k,kab->...ab", r.to(CDT), P2[1:]))


class CPTPCtrl(nn.Module):
    """Control-conditioned CPTP memory embedding (Paper 2 object): per segment s the hypernetwork maps
    (theta, u_s) to W CPTP channels on C^2 (x) C^dM and mixing weights; sigma_{t+1} = sum_k w_k Phi_k(sigma_{t-k}),
    sigma_0 = rho0 (x) tau(theta), rho_t = Tr_M sigma_t. Linear and CPTP in rho0 for every (theta, u)."""

    def __init__(self, W=8, dM=2, hidden=128, rank=None):
        super().__init__()
        self.W, self.dM, self.D = W, dM, 2 * dM
        D = self.D
        self.r = rank or D  # Kraus rank D (Paper 2 used D^2 only for its Doeblin certificate, not used here)
        self.n_k = self.r * D * D * 2
        self.hyper = mlp(4, hidden, W + W * self.n_k)
        self.tau_net = mlp(2, 64, 2 * dM * dM, n=1)
        with torch.no_grad():
            self.hyper[-1].weight.mul_(0.1)
            self.hyper[-1].bias.zero_()
            self.hyper[-1].bias[0] = 2.0
            self.tau_net[-1].weight.mul_(0.1)
            self.tau_net[-1].bias.zero_()

    def params(self, theta, u):
        B = theta.shape[0]
        x = torch.cat([theta_feat(theta)[:, None].expand(B, NSEG, 2), u / UMAX], -1)
        out = self.hyper(x)  # [B, NSEG, ...]
        w = torch.softmax(out[..., :self.W], -1)
        raw = out[..., self.W:].reshape(B, NSEG, self.W, -1)
        D = self.D
        K = torch.complex(raw[..., :self.r * D * D], raw[..., self.r * D * D:]).reshape(B, NSEG, self.W, self.r * D, D)
        K = K + torch.cat([torch.eye(D, dtype=CDT), torch.zeros(self.r * D - D, D, dtype=CDT)], 0)
        t = self.tau_net(theta_feat(theta)).reshape(B, 2, self.dM, self.dM)
        A = torch.complex(t[:, 0], t[:, 1]) + torch.eye(self.dM)
        tau = A @ A.conj().transpose(-1, -2)
        tau = tau / torch.diagonal(tau, dim1=-2, dim2=-1).sum(-1).real[:, None, None]
        return w, isometry(K).reshape(B, NSEG, self.W, self.r, D, D), tau

    def rollout(self, theta, u, rho0):
        """theta [B,2], u [B,NSEG,2], rho0 [B,S,2,2] -> rho [B,S,STEPS+1,2,2]."""
        B, S = rho0.shape[:2]
        w, P, tau = self.params(theta, u)
        D, W = self.D, self.W
        sig0 = torch.einsum("bsij,bkl->bsikjl", rho0, tau).reshape(B, S, D, D)
        Hst = sig0[:, None].expand(B, W, S, D, D).contiguous()
        outs = [rho0]
        for t in range(STEPS):
            s = t // SPS
            wt = w[:, s] * (torch.arange(W) <= t)
            wt = wt / wt.sum(-1, keepdim=True)
            Ps = P[:, s]
            new = torch.einsum("bw,bwsij->bsij", wt.to(CDT), torch.einsum("bwrac,bwscd,bwred->bwsae", Ps, Hst, Ps.conj()))
            Hst = torch.cat([new[:, None], Hst[:, :-1]], 1)
            outs.append(torch.einsum("bsiaja->bsij", new.reshape(B, S, 2, self.dM, 2, self.dM)))
        return torch.stack(outs, 2)


class GRUCtrl(nn.Module):
    """Autoregressive GRU conditioned on (theta, u_t), unconstrained Bloch increments (LSTM-control type)."""

    def __init__(self, hidden=128):
        super().__init__()
        self.h0 = mlp(2 + 3, hidden, hidden, n=1)
        self.cell = nn.GRUCell(2 + 2 + 3, hidden)
        self.head = nn.Linear(hidden, 3)

    def rollout(self, theta, u, rho0):
        B, S = rho0.shape[:2]
        th = theta_feat(theta)[:, None].expand(B, S, 2).reshape(B * S, 2)
        uu = (u / UMAX)[:, None].expand(B, S, NSEG, 2).reshape(B * S, NSEG, 2)
        r = bloch(rho0).reshape(B * S, 3)
        h = torch.tanh(self.h0(torch.cat([th, r], -1)))
        rs = [r]
        for t in range(STEPS):
            h = self.cell(torch.cat([th, uu[:, t // SPS], r], -1), h)
            r = r + self.head(h)
            rs.append(r)
        return from_bloch(torch.stack(rs, 1)).reshape(B, S, STEPS + 1, 2, 2)


class MarkovLindblad(nn.Module):
    """white-noise (Markovian) limit of the same bath: coherence decay rate 8 lambda / (gamma beta)."""

    def rollout_final(self, theta, u, rho0):
        lam, gam = theta[:, 0], theta[:, 1]
        kappa = (4 * lam / (gam * BETA)).to(torch.complex128)
        I2 = torch.eye(2, dtype=torch.complex128)
        sx, sy, sz = (torch.tensor(m, dtype=torch.complex128) for m in (SX, SY, SZ))
        S = torch.eye(4, dtype=torch.complex128).expand(theta.shape[0], 4, 4)
        for s in range(NSEG):
            H = u[:, s, 0, None, None].to(torch.complex128) * sx + u[:, s, 1, None, None].to(torch.complex128) * sy
            # row-major vec: vec(H rho) = (H (x) I) vec(rho), vec(rho H) = (I (x) H^T) vec(rho)
            L = -1j * (torch.einsum("bxy,zw->bxzyw", H, I2) - torch.einsum("xy,bwz->bxzyw", I2, H)).reshape(-1, 4, 4)
            L = L + kappa[:, None, None] * (torch.kron(sz, sz) - torch.eye(4, dtype=torch.complex128))
            S = torch.matrix_exp(L * (TG / NSEG)) @ S
        v = (S[:, None] @ rho0.to(torch.complex128).reshape(*rho0.shape[:2], 4, 1)).reshape(*rho0.shape)
        return v


def build(name):
    return {"CPTP-ME": CPTPCtrl, "GRU": GRUCtrl}[name]()


def surrogate_fidelity(model, theta, u):
    """predicted average gate fidelity for theta [B,2], u [B,NSEG,2] -> [B] (and final tomographic outputs)."""
    rho0 = torch.tensor(tomo_states(), dtype=CDT)[None].expand(theta.shape[0], 4, 2, 2)
    if isinstance(model, MarkovLindblad):
        fin = model.rollout_final(theta.double(), u.double(), rho0)
    else:
        fin = model.rollout(theta, u, rho0)[:, :, -1]
    return gate_fidelity(fin), fin


# ============================================================================ data and training
def load(out, part):
    Z = np.load(os.path.join(out, "data.npz"))
    return dict(theta=torch.tensor(Z[f"{part}_theta"], dtype=torch.float32), u=torch.tensor(Z[f"{part}_u"], dtype=torch.float32),
                traj=torch.tensor(Z[f"{part}_traj"], dtype=CDT), F=Z[f"{part}_F"])


def stage_gen(out, quick, workers):
    path = os.path.join(out, "data.npz")
    if os.path.exists(path):
        print("gen: exists")
        return
    t0 = time.time()
    rng = np.random.default_rng(4)
    sizes = dict(train=12, val=4, test=4) if quick else N_SPLIT
    jobs, meta = [], {}
    for part, m in sizes.items():
        th = np.stack([rng.uniform(*LAM, m), rng.uniform(*GAM, m)], -1)
        u = u_of(rng.normal(size=(m, NSEG, 2)))
        meta[part] = (th, u)
        jobs += [((part, i), th[i, 0], th[i, 1], u[i]) for i in range(m)]
    res = heom_many(jobs, workers)
    D = {}
    for part, (th, u) in meta.items():
        tr = np.array([res[(part, i)][0] for i in range(len(th))])
        D.update({f"{part}_theta": th, f"{part}_u": u, f"{part}_traj": tr, f"{part}_F": gate_fidelity(tr[:, :, -1])})
    rv = np.random.default_rng(12345)
    D["ver_theta"] = np.stack([rv.uniform(*LAM, N_VER), rv.uniform(*GAM, N_VER)], -1)
    np.savez_compressed(path, **D)
    meta = dict(sha256=hashlib.sha256(open(path, "rb").read()).hexdigest(), seconds=time.time() - t0, heom_runs=4 * len(jobs),
                heom_seconds=float(sum(v[1] for v in res.values())), counts={p: len(v[0]) for p, v in meta.items()})
    json.dump(meta, open(os.path.join(out, "data_meta.json"), "w"), indent=1)
    print("gen done", meta)


def val_error(model, d):
    with torch.no_grad():
        rho0 = torch.tensor(tomo_states(), dtype=CDT)[None].expand(len(d["theta"]), 4, 2, 2)
        pr = model.rollout(d["theta"], d["u"], rho0)
        return (0.5 * (bloch(pr) - bloch(d["traj"])).norm(dim=-1))[:, :, 1:].mean().item()


def train_job(args):
    out, name, seed, lr, steps, tag = args
    torch.set_num_threads(1)
    tr, va = load(out, "train"), load(out, "val")
    torch.manual_seed(seed)
    m = build(name)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed)
    rho0 = torch.tensor(tomo_states(), dtype=CDT)
    best, best_state, t0 = float("inf"), None, time.time()
    for it in range(1, steps + 1):
        i = torch.randint(0, len(tr["theta"]), (32,), generator=g)
        pr = m.rollout(tr["theta"][i], tr["u"][i], rho0[None].expand(32, 4, 2, 2))
        loss = ((bloch(pr[:, :, 1:]) - bloch(tr["traj"][i][:, :, 1:])) ** 2).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sch.step()
        if it % 100 == 0 or it == steps:
            v = val_error(m, va)
            if v < best:
                best, best_state = v, copy.deepcopy(m.state_dict())
    m.load_state_dict(best_state)
    if tag:
        os.makedirs(os.path.join(out, "models"), exist_ok=True)
        torch.save(m.state_dict(), os.path.join(out, "models", f"{tag}.pt"))
    return dict(model=name, seed=seed, lr=lr, steps=steps, val=best, train_s=time.time() - t0, n_params=sum(p.numel() for p in m.parameters()))


def save_json(out, fn, obj):
    tmp = os.path.join(out, fn + ".tmp")
    json.dump(obj, open(tmp, "w"), indent=1)
    os.replace(tmp, os.path.join(out, fn))


def stage_pilot(out, st, steps, workers):
    jobs = [(out, n, 0, lr, steps, None) for n in SURR for lr in LRS if f"{n}|{lr}" not in st.get("pilot", {})]
    with Pool(workers) as pool:
        for info in pool.imap_unordered(train_job, jobs):
            st.setdefault("pilot", {})[f"{info['model']}|{info['lr']}"] = info["val"]
            save_json(out, "state.json", st)
            print("pilot", info, flush=True)


def best_lr(st, name):
    return min(LRS, key=lambda lr: st["pilot"][f"{name}|{lr}"])


def stage_train(out, st, steps, seeds, workers):
    jobs = [(out, n, s, best_lr(st, n), steps, f"{n}_{s}") for s in seeds for n in SURR if f"{n}|{s}" not in st.get("runs", {})]
    with Pool(workers) as pool:
        for info in pool.imap_unordered(train_job, jobs):
            st.setdefault("runs", {})[f"{info['model']}|{info['seed']}"] = info
            save_json(out, "state.json", st)
            print("train", info, flush=True)


def load_surrogate(out, name, seed):
    if name == "Markov":
        return MarkovLindblad()
    m = build(name)
    m.load_state_dict(torch.load(os.path.join(out, "models", f"{name}_{seed}.pt")))
    m.eval()
    return m


# ============================================================================ optimisation
def cvar(F, alpha=CVAR_ALPHA):
    k = max(1, int(round(alpha * F.shape[-1])))
    return torch.topk(F, k, largest=False).values.mean(-1)


def optimise_job(args):
    """Adam on z (u = 2 tanh z) maximising the surrogate CVaR over the theta set; RESTARTS run as one batch
    (restart 0 starts from the closed-system pulse); the best restart by surrogate objective is returned."""
    out, name, seed, mode, iters = args
    torch.set_num_threads(1)
    m = load_surrogate(out, name, seed)
    for p in m.parameters():
        p.requires_grad_(False)
    th = torch.tensor(opt_grid() if mode == "robust" else np.array([[np.mean(LAM), np.mean(GAM)]]), dtype=torch.float32)
    K = len(th)
    g = torch.Generator().manual_seed(100 + seed)
    z0 = 0.5 * torch.randn(RESTARTS, NSEG, 2, generator=g)
    z0[0] = 0.0
    z0[0, :, 0] = Z0
    z = z0.clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=OPT_LR)
    thb = th.repeat(RESTARTS, 1)
    t0 = time.time()

    def objective():
        F, _ = surrogate_fidelity(m, thb, u_of(z).repeat_interleave(K, 0))
        return cvar(F.float().reshape(RESTARTS, K))

    for _ in range(iters):
        loss = -objective().sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        obj = objective()
    b = int(obj.argmax())
    return dict(method=f"{name}-{mode}", seed=seed, z=z[b].detach().numpy().tolist(), surrogate_obj=float(obj[b]),
                restart_objs=obj.tolist(), best_restart=b, opt_s=time.time() - t0)


def stage_opt(out, st, seeds, workers, iters):
    jobs = [(out, n, s, "robust", iters) for s in seeds for n in SURR] + [(out, "CPTP-ME", s, "nominal", iters) for s in seeds] + [(out, "Markov", 0, "robust", iters)]
    jobs = [j for j in jobs if f"{j[1]}-{j[3]}|{j[2]}" not in st.get("pulses", {})]
    with Pool(workers) as pool:
        for info in pool.imap_unordered(optimise_job, jobs):
            st.setdefault("pulses", {})[f"{info['method']}|{info['seed']}"] = info
            save_json(out, "state.json", st)
            print("opt", info["method"], info["seed"], round(info["surrogate_obj"], 4), f"{info['opt_s']:.0f}s", flush=True)


def es_run(thetas, budget, seed, workers, pool):
    """(1+lambda)-ES on z with HEOM objective CVaR_alpha over thetas; budget counted in gate evaluations."""
    rng = np.random.default_rng(200 + seed)
    k = len(thetas)

    def evaluate(zs):
        jobs = [((c, j), thetas[j][0], thetas[j][1], u_of(z)) for c, z in enumerate(zs) for j in range(k)]
        res = heom_many(jobs, workers, pool)
        F = np.array([[gate_fidelity(res[(c, j)][0][:, -1]) for j in range(k)] for c in range(len(zs))])
        return cvar(torch.tensor(F)).numpy()

    z = np.zeros((NSEG, 2))
    z[:, 0] = Z0
    f, used, sigma, hist, t0 = evaluate([z])[0], k, ES_SIGMA0, [], time.time()
    while used + ES_LAMBDA * k <= budget:
        kids = [z + sigma * rng.normal(size=z.shape) for _ in range(ES_LAMBDA)]
        fk = evaluate(kids)
        used += ES_LAMBDA * k
        ps = float((fk > f).mean())
        if fk.max() > f:
            z, f = kids[int(fk.argmax())], float(fk.max())
        sigma *= math.exp((ps - 0.2) / 0.8 / 3)
        hist.append((used, f, sigma))
    return dict(z=z.tolist(), heom_obj=f, gate_evals=used, heom_runs=4 * used, es_s=time.time() - t0, hist=hist)


def stage_es(out, st, seeds, workers, quick):
    grid = opt_grid()
    corners = grid[[0, 3, 12, 15]]
    b, bref = (12, 48) if quick else (ES_BUDGET, ES_REF_BUDGET)
    with Pool(workers) as pool:
        _stage_es(out, st, seeds, workers, grid, corners, b, bref, pool)


def _stage_es(out, st, seeds, workers, grid, corners, b, bref, pool):
    for s in seeds:
        key = f"ES-same-budget|{s}"
        if key not in st.get("pulses", {}):
            info = es_run(corners, b, s, workers, pool)
            st.setdefault("pulses", {})[key] = dict(method="ES-same-budget", seed=s, **info)
            save_json(out, "state.json", st)
            print("es", key, round(info["heom_obj"], 4), info["gate_evals"], f"{info['es_s']:.0f}s", flush=True)
    if "ES-10x-budget|0" not in st["pulses"]:
        info = es_run(grid, bref, 0, workers, pool)
        st["pulses"]["ES-10x-budget|0"] = dict(method="ES-10x-budget", seed=0, **info)
        save_json(out, "state.json", st)
        print("es ref", round(info["heom_obj"], 4), info["gate_evals"], f"{info['es_s']:.0f}s", flush=True)


# ============================================================================ verification and report
def stage_verify(out, st, workers):
    Z = np.load(os.path.join(out, "data.npz"))
    ver = Z["ver_theta"]
    pulses = dict(st["pulses"])
    i = int(np.argmax(Z["train_F"]))
    pulses["Best-of-data|0"] = dict(method="Best-of-data", seed=0, u=Z["train_u"][i].tolist())
    z = np.zeros((NSEG, 2))
    z[:, 0] = Z0
    pulses["Closed-system|0"] = dict(method="Closed-system", seed=0, z=z.tolist())
    U = {k: (np.array(v["u"]) if "u" in v else u_of(np.array(v["z"]))) for k, v in pulses.items()}
    jobs = [((k, j), ver[j][0], ver[j][1], U[k]) for k in U for j in range(len(ver))]
    t0 = time.time()
    res = heom_many(jobs, workers)
    rows = []
    surr_cache = {}
    for k in U:
        method, seed = k.split("|")
        Fh = None
        base = method.split("-")[0] if method.startswith(("CPTP", "GRU", "Markov")) else None
        if base:
            name = {"CPTP": "CPTP-ME", "GRU": "GRU", "Markov": "Markov"}[base]
            key = (name, int(seed))
            surr_cache.setdefault(key, load_surrogate(out, name, int(seed)))
            with torch.no_grad():
                Fh, fin = surrogate_fidelity(surr_cache[key], torch.tensor(ver, dtype=torch.float32), torch.tensor(U[k], dtype=torch.float32)[None].expand(len(ver), NSEG, 2))
            Fh = Fh.numpy()
        for j in range(len(ver)):
            F = float(gate_fidelity(res[(k, j)][0][:, -1]))
            rows.append(dict(method=method, seed=int(seed), theta_idx=j, lam=ver[j][0], gam=ver[j][1], F=F,
                             F_hat=float(Fh[j]) if Fh is not None else np.nan))
    import pandas as pd
    pd.DataFrame(rows).to_csv(os.path.join(out, "verification.csv"), index=False)
    print(f"verify done {time.time() - t0:.0f}s, {4 * len(jobs)} HEOM runs", flush=True)
    # surrogate accuracy on held-out random pulses and validity on the optimised pulses
    te = load(out, "test")
    rows = []
    for (name, seed) in [(n, s) for n in SURR for s in SEEDS if f"{n}|{s}" in st.get("runs", {})]:
        m = load_surrogate(out, name, seed)
        with torch.no_grad():
            rho0 = torch.tensor(tomo_states(), dtype=CDT)[None].expand(len(te["theta"]), 4, 2, 2)
            pr = m.rollout(te["theta"], te["u"], rho0)
            td = (0.5 * (bloch(pr) - bloch(te["traj"])).norm(dim=-1))[:, :, 1:].mean().item()
            Fh = gate_fidelity(pr[:, :, -1]).numpy()
            norms = bloch(pr).norm(dim=-1)
        rows.append(dict(model=name, seed=seed, test_td=td, test_F_abs_err=float(np.abs(Fh - te["F"]).mean()), max_bloch_norm=norms.max().item(),
                         invalid_frac=(norms > 1 + 1e-5).float().mean().item()))
    pd.DataFrame(rows).to_csv(os.path.join(out, "surrogate_test.csv"), index=False)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj, run = np.empty_like(p), 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def paired_boot(d, n=10000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    bm = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi), float(max(2 * min((bm <= 0).mean(), (bm >= 0).mean()), 1 / n))


def md(df, f=".4g"):
    cols = list(df.columns)
    L = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        L.append("| " + " | ".join(format(v, f) if isinstance(v, (float, np.floating)) else str(v) for v in r.values) + " |")
    return "\n".join(L)


def stage_report(out, st):
    import pandas as pd
    V = pd.read_csv(os.path.join(out, "verification.csv"))
    meta = json.load(open(os.path.join(out, "data_meta.json")))
    runs = pd.DataFrame(st["runs"].values())
    per_seed = V.groupby(["method", "seed"]).agg(mean_F=("F", "mean"), worst_F=("F", "min"), cvar_F=("F", lambda x: np.sort(x)[:max(1, round(CVAR_ALPHA * len(x)))].mean()),
                                                 mean_Fhat=("F_hat", "mean"), max_Fhat=("F_hat", "max")).reset_index()
    summ = per_seed.groupby("method").agg(mean_F=("mean_F", "mean"), worst_F=("worst_F", "mean"), worst_F_sd=("worst_F", "std"), cvar_F=("cvar_F", "mean"),
                                          max_Fhat=("max_Fhat", "max"), n_seeds=("seed", "count")).reset_index().sort_values("mean_F", ascending=False)
    # HEOM calls and wall-clock per controller
    data_runs = meta["heom_runs"]
    train_s = runs.groupby("model").train_s.sum().to_dict()
    cost = []
    for meth in summ.method:
        p = [v for v in st["pulses"].values() if v["method"] == meth]
        if meth.startswith("ES"):
            cost.append(dict(method=meth, heom_runs=np.mean([x["heom_runs"] for x in p]), wall_s=np.mean([x["es_s"] for x in p])))
        elif meth.startswith(("CPTP", "GRU")):
            nm = meth.split("-")[0] if meth.startswith("GRU") else "CPTP-ME"
            cost.append(dict(method=meth, heom_runs=data_runs, wall_s=meta["seconds"] + train_s.get(nm, 0) / len(SEEDS) + np.mean([x["opt_s"] for x in p])))
        elif meth.startswith("Markov"):
            cost.append(dict(method=meth, heom_runs=0, wall_s=np.mean([x["opt_s"] for x in p])))
        else:
            cost.append(dict(method=meth, heom_runs=data_runs if meth == "Best-of-data" else 0, wall_s=0.0))
    summ = summ.merge(pd.DataFrame(cost), on="method")
    L = ["# Paper 4 results\n", f"Data: {meta}\n", "## HEOM-verified gate fidelity over 25 held-out theta (seed-averaged)\n", md(summ)]
    L += ["\n## Per seed\n", md(per_seed)]
    L += ["\n## Surrogate training\n", md(runs.groupby("model")[["lr", "val", "train_s", "n_params"]].mean().reset_index())]
    L += ["\n## Surrogate accuracy on held-out random pulses\n", md(pd.read_csv(os.path.join(out, "surrogate_test.csv")).groupby("model").mean(numeric_only=True).reset_index())]
    inf = V.assign(I=1 - V.F).groupby(["method", "theta_idx"]).I.mean().unstack()
    ours = inf.loc["CPTP-ME-robust"].values
    fr = []
    for meth in inf.index:
        if meth == "CPTP-ME-robust":
            continue
        mu, lo, hi, p = paired_boot(inf.loc[meth].values - ours)
        fr.append(dict(comparator=meth, ours_infid=ours.mean(), comp_infid=inf.loc[meth].mean(), diff=mu, ci_lo=lo, ci_hi=hi, rel=mu / inf.loc[meth].mean(), p=p))
    F = pd.DataFrame(fr)
    F["p_holm"] = holm(F.p.values)
    F.to_csv(os.path.join(out, "stats_paired.csv"), index=False)
    L += ["\n## Paired bootstrap over held-out theta: infidelity(comparator) - infidelity(CPTP-ME-robust) (>0 favours CPTP-ME-robust; Holm)\n", md(F)]
    gap = V[V.method.isin(["CPTP-ME-robust", "GRU-robust", "CPTP-ME-nominal", "Markov-robust"])].assign(G=lambda d: d.F_hat - d.F)
    gs = gap.groupby(["method", "theta_idx"]).G.mean().unstack()
    gr = []
    for meth in gs.index:
        mu, lo, hi, p = paired_boot(gs.loc[meth].values)
        gr.append(dict(method=meth, mean_gap=mu, ci_lo=lo, ci_hi=hi, mean_abs_gap=gap[gap.method == meth].G.abs().mean(), max_Fhat=gap[gap.method == meth].F_hat.max()))
    if "GRU-robust" in gs.index:
        mu, lo, hi, p = paired_boot(gs.loc["GRU-robust"].abs().values - gs.loc["CPTP-ME-robust"].abs().values)
        gr.append(dict(method="|G| GRU - |G| CPTP", mean_gap=mu, ci_lo=lo, ci_hi=hi, mean_abs_gap=p, max_Fhat=np.nan))
    G = pd.DataFrame(gr)
    G.to_csv(os.path.join(out, "gap.csv"), index=False)
    L += ["\n## Surrogate-reality gap G = F_hat - F at the optimised pulse (last row: paired |G| difference, mean_abs_gap column holds p)\n", md(G)]
    open(os.path.join(out, "report.md"), "w").write("\n".join(L))
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", default="all")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seeds = (0,) if a.quick else SEEDS
    psteps, tsteps, iters = (5, 10, 5) if a.quick else (PILOT_STEPS, TRAIN_STEPS, OPT_ITERS)
    json.dump(dict(torch=torch.__version__, code_sha256=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(), quick=a.quick),
              open(os.path.join(a.out, "environment.json"), "w"), indent=1)
    sp = os.path.join(a.out, "state.json")
    st = json.load(open(sp)) if os.path.exists(sp) else {}
    stages = ["gen", "pilot", "train", "opt", "es", "verify", "report"] if a.stage == "all" else a.stage.split(",")
    for s in stages:
        t0 = time.time()
        {"gen": lambda: stage_gen(a.out, a.quick, a.workers), "pilot": lambda: stage_pilot(a.out, st, psteps, a.workers),
         "train": lambda: stage_train(a.out, st, tsteps, seeds, a.workers), "opt": lambda: stage_opt(a.out, st, seeds, a.workers, iters),
         "es": lambda: stage_es(a.out, st, seeds, a.workers, a.quick), "verify": lambda: stage_verify(a.out, st, a.workers),
         "report": lambda: stage_report(a.out, st)}[s]()
        print(f"stage {s} done {time.time() - t0:.1f}s", flush=True)
    print("PIPELINE FINISHED")


if __name__ == "__main__":
    main()
