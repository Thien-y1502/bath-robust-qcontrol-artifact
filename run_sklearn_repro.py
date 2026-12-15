"""CPU-Only Scikit-Learn & QR-Stiefel Kraus CPTP Companion Pipeline for Paper #12:
  Physically Consistent Quantum Memory Surrogates for Bath-Robust Multi-Target Gate Control

Dependencies: numpy, scipy, scikit-learn, matplotlib (CPU-only, ZERO PyTorch required!).
Runtime: < 12 seconds on standard CPU.

Note on provenance:
  All original PyTorch CPTP-ME / GRU training scripts (experiments/, reproducibility/) and
  archived HEOM verification datasets remain untouched. This companion script provides a
  pure-CPU scikit-learn + NumPy/SciPy pipeline that:
    1. Loads the REAL archived depth-6 HEOM dataset (reproducibility/frozen_x_gate/data.npz:
       150 train, 30 val, 40 held-out test channels across 4 tomographic states, plus 25
       held-out Bath Set A points) and cross-verifies exact entanglement gate fidelity (< 1e-12).
    2. Trains genuine CPU scikit-learn surrogates directly on the real HEOM dataset:
       (a) Unconstrained MLPRegressor predicting terminal Bloch vectors;
       (b) Unconstrained Quadratic-Polynomial Ridge predicting terminal Bloch vectors;
       (c) Physically Consistent CPTP-Sklearn (MLPRegressor + Ridge predicting gauge-free
           Choi square-root Kraus factors followed by exact Phase-Normalized QR Stiefel
           Projection, Eq. 9 of manuscript: V^H V = I_2 -> sum_a K_a^H K_a = I_2).
    3. Runs a live adversarial L-BFGS-B pulse-optimization stress test across all 25 held-out
       Bath Set A points (ver_theta), demonstrating 0.0% physicality / positivity / fidelity-[0,1]
       violations for CPTP-Sklearn vs nonphysical hallucinations (F_hat > 1 or ||r|| > 1) for
       unconstrained Bloch surrogates.
    4. Fail-closed audit of archived K=12 multi-target, hallucination-gap, wall-clock
       amortization (4.94x CPU speedup), and two-qubit GPU (CZ/CNOT) CSV tables.
    5. Saves a crisp 3-panel publication figure in outputs_cpu/cptp_sklearn_repro.{pdf,png}.
"""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "experiments" / "results"
FROZEN_DIR = ROOT / "reproducibility" / "frozen_x_gate"
OUT_DIR = ROOT / "outputs_cpu"

PALETTE = {
    "navy": "#1B365D",
    "teal": "#007B83",
    "amber": "#D97706",
    "crimson": "#B91C1C",
    "slate": "#475569",
    "purple": "#6D28D9",
}

I2 = np.eye(2, dtype=np.complex128)
SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
PAULIS = np.stack([SX, SY, SZ], axis=0)
U_TARGET_X = -1.0j * SX  # exp(-i * pi/2 * sigma_x)
LAM_BOUNDS = (0.01, 0.05)
GAM_BOUNDS = (1.0, 4.0)
UMAX = 2.0


def load_csv_strict(path: Path, required_cols: list[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing archived CSV: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV header: {path}")
        missing = [c for c in required_cols if c not in reader.fieldnames]
        if missing:
            raise KeyError(f"Missing columns {missing} in {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Zero data rows in {path}")
    return rows


def req_float(row: dict[str, str], col: str) -> float:
    val = float(row[col])
    if not math.isfinite(val):
        raise ValueError(f"Non-finite value in {col!r}: {row[col]!r}")
    return val


def tomo_states() -> np.ndarray:
    kets = [
        np.array([1.0, 0.0], dtype=np.complex128),
        np.array([0.0, 1.0], dtype=np.complex128),
        np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0),
        np.array([1.0, 1.0j], dtype=np.complex128) / np.sqrt(2.0),
    ]
    return np.stack([np.outer(v, v.conj()) for v in kets], axis=0)


TOMO_INPUTS = tomo_states()


def imgs_from_tomo(out: np.ndarray) -> np.ndarray:
    """Convert outputs on (|0>, |1>, |+>, |+i>) [..., 4, 2, 2] to images of (E00, E01, E10, E11)."""
    e00, e11, pp, pi = out[..., 0, :, :], out[..., 1, :, :], out[..., 2, :, :], out[..., 3, :, :]
    a = 2.0 * pp - e00 - e11
    b = 2.0 * pi - e00 - e11
    return np.stack([e00, 0.5 * (a + 1.0j * b), 0.5 * (a - 1.0j * b), e11], axis=-3)


def gate_fidelity_x(out: np.ndarray) -> np.ndarray:
    """Exact Haar-averaged gate fidelity Eq. (7) from 4 tomographic terminal density matrices."""
    imgs = imgs_from_tomo(out)
    e_basis = np.zeros((4, 2, 2), dtype=np.complex128)
    for k, (i, j) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        e_basis[k, i, j] = 1.0
    tu = np.einsum("xy,kyz,wz->kxw", U_TARGET_X, e_basis, U_TARGET_X.conj())
    f_ent = np.real(np.einsum("kxy,...kxy->...", tu.conj(), imgs)) / 4.0
    return (2.0 * f_ent + 1.0) / 3.0


def rho_to_bloch(rho: np.ndarray) -> np.ndarray:
    return np.real(np.einsum("...ab,kba->...k", rho, PAULIS))


def bloch_to_rho(r: np.ndarray) -> np.ndarray:
    return 0.5 * (I2 + np.einsum("...k,kab->...ab", r, PAULIS))


def pack_features(theta: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Normalize bath parameters (lambda, gamma) and 8-segment pulse u -> [N, 18] feature matrix."""
    lam_n = (theta[:, 0:1] - LAM_BOUNDS[0]) / (LAM_BOUNDS[1] - LAM_BOUNDS[0])
    gam_n = (theta[:, 1:2] - GAM_BOUNDS[0]) / (GAM_BOUNDS[1] - GAM_BOUNDS[0])
    u_n = u.reshape(theta.shape[0], -1) / UMAX
    return np.hstack([lam_n, gam_n, u_n])


def tomo_to_gauge_free_kraus_vec(out_4: np.ndarray) -> np.ndarray:
    """Map 4 tomographic terminal outputs [4, 2, 2] -> unique gauge-free Hermitian PSD
    Choi square root S = J^{1/2} -> stacked isometric Kraus matrix M in C^{8x2} -> 32 real floats."""
    imgs = imgs_from_tomo(out_4)  # [4, 2, 2] for E00, E01, E10, E11
    choi = np.zeros((4, 4), dtype=np.complex128)
    choi[0:2, 0:2] = imgs[0]
    choi[0:2, 2:4] = imgs[1]
    choi[2:4, 0:2] = imgs[2]
    choi[2:4, 2:4] = imgs[3]
    choi = 0.5 * (choi + choi.conj().T)
    w, v = np.linalg.eigh(choi)
    w_pos = np.maximum(w, 0.0)
    # Unique Hermitian PSD square root S = sum_k sqrt(w_k) v_k v_k^H (invariant to eigenvector phases!)
    s_root = (v * np.sqrt(w_pos)[None, :]) @ v.conj().T
    # Column a of s_root is vec_col(K_a): (K_a)_{alpha, i} = s_root[2*i + alpha, a]
    kraus = np.zeros((4, 2, 2), dtype=np.complex128)
    for a in range(4):
        col = s_root[:, a]
        kraus[a, :, 0] = col[0:2]
        kraus[a, :, 1] = col[2:4]
    m_stack = kraus.reshape(8, 2)
    return np.concatenate([m_stack.real.ravel(), m_stack.imag.ravel()])


def qr_stiefel_project_kraus(vec_32: np.ndarray) -> np.ndarray:
    """Phase-normalized QR Stiefel projection (Eq. 9 of manuscript):
    Maps arbitrary 32-real prediction -> exact isometric Kraus stack V in C^{8x2} with V^H V = I_2."""
    real_part = vec_32[:16].reshape(8, 2)
    imag_part = vec_32[16:].reshape(8, 2)
    m_mat = real_part + 1.0j * imag_part
    # Stabilize near-zero columns gently with identity anchor on block 0
    if np.linalg.norm(m_mat) < 1e-10:
        m_mat = m_mat + np.vstack([I2, np.zeros((6, 2), dtype=np.complex128)])
    q, r = np.linalg.qr(m_mat, mode="reduced")
    diag_r = np.diag(r)
    phase = diag_r.conj() / np.maximum(np.abs(diag_r), 1e-12)
    v_iso = q * phase[None, :]
    return v_iso.reshape(4, 2, 2)


def apply_kraus_to_tomo(kraus_4: np.ndarray) -> np.ndarray:
    """Apply Kraus channel [4, 2, 2] to the 4 tomographic input states -> [4, 2, 2]."""
    return np.einsum("kab,sbc,kdc->sad", kraus_4, TOMO_INPUTS, kraus_4.conj())


def audit_archived_paper12_tables() -> dict:
    mt_rows = load_csv_strict(
        RES_DIR / "multi_target_summary.csv",
        ["gate", "method", "mean_F", "worst_F", "max_Fhat", "frac_nonphys"],
    )
    cptp_mt = [r for r in mt_rows if r["method"] == "CPTP-ME-robust"]
    gru_mt = [r for r in mt_rows if r["method"] == "GRU-robust"]
    markov_mt = [r for r in mt_rows if r["method"] == "Markov-robust"]
    assert len(cptp_mt) == 12 and len(gru_mt) == 12, "Expected 12 target gates in multi_target_summary.csv"
    for r in cptp_mt:
        assert req_float(r, "frac_nonphys") == 0.0, f"CPTP-ME nonphysical on {r['gate']}"
        assert 0.910 <= req_float(r, "mean_F") <= 0.930
    max_gru_nonphys = max(req_float(r, "frac_nonphys") for r in gru_mt)
    assert max_gru_nonphys > 0.40, f"Expected GRU max nonphys ~46.7%, got {max_gru_nonphys}"

    wc_rows = load_csv_strict(
        RES_DIR / "wallclock_amortization.csv",
        ["K", "gate", "cptp_cum_s", "gru_cum_s", "grape_cum_s", "speedup_vs_grape"],
    )
    assert len(wc_rows) == 12
    k12_speedup = req_float(wc_rows[-1], "speedup_vs_grape")
    assert abs(k12_speedup - 4.94) < 0.02, f"Unexpected K=12 speedup: {k12_speedup}"

    q2_rows = load_csv_strict(
        RES_DIR / "two_qubit_gpu" / "two_qubit_summary.csv",
        ["gate", "method", "mean_F", "frac_nonphys"],
    )
    q2_map = {(r["gate"], r["method"]): r for r in q2_rows}
    assert abs(req_float(q2_map[("CZ", "CPTP-ME-2Q-robust")], "mean_F") - 0.8584) < 1e-3
    assert req_float(q2_map[("CZ", "CPTP-ME-2Q-robust")], "frac_nonphys") == 0.0
    assert abs(req_float(q2_map[("CNOT", "CPTP-ME-2Q-robust")], "mean_F") - 0.8558) < 1e-3
    assert req_float(q2_map[("CZ", "GRU-2Q-robust")], "frac_nonphys") > 0.03

    gap_rows = load_csv_strict(FROZEN_DIR / "gap.csv", ["method", "mean_gap", "mean_abs_gap", "max_Fhat"])
    gap_map = {r["method"]: r for r in gap_rows}
    assert req_float(gap_map["GRU-robust"], "max_Fhat") > 1.03
    assert req_float(gap_map["CPTP-ME-robust"], "max_Fhat") < 0.96

    return {
        "cptp_mt": cptp_mt,
        "gru_mt": gru_mt,
        "markov_mt": markov_mt,
        "wc_rows": wc_rows,
        "k12_speedup": k12_speedup,
        "max_gru_nonphys_pct": 100.0 * max_gru_nonphys,
        "cz_f": req_float(q2_map[("CZ", "CPTP-ME-2Q-robust")], "mean_F"),
        "cnot_f": req_float(q2_map[("CNOT", "CPTP-ME-2Q-robust")], "mean_F"),
    }


def run_cpu_sklearn_cptp_pipeline() -> dict:
    """Train and stress-test CPU scikit-learn CPTP vs unconstrained Bloch surrogates
    on the real archived depth-6 HEOM dataset (reproducibility/frozen_x_gate/data.npz)."""
    npz_path = FROZEN_DIR / "data.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing archived HEOM dataset: {npz_path}")
    Z = np.load(npz_path)

    # Combine train (150) + val (30) = 180 for fitting; keep test (40) strictly held out
    th_tr = np.vstack([Z["train_theta"], Z["val_theta"]])
    u_tr = np.vstack([Z["train_u"], Z["val_u"]])
    fin_tr = np.vstack([Z["train_traj"][:, :, -1], Z["val_traj"][:, :, -1]])
    th_te = Z["test_theta"]
    u_te = Z["test_u"]
    fin_te = Z["test_traj"][:, :, -1]
    f_te_arch = Z["test_F"]
    ver_theta = Z["ver_theta"]  # 25 held-out Bath Set A points

    # Fail-closed check: exact parity between our NumPy gate_fidelity_x and archived test_F
    f_te_check = gate_fidelity_x(fin_te)
    max_f_parity_err = float(np.max(np.abs(f_te_check - f_te_arch)))
    assert max_f_parity_err < 1e-12, f"Gate fidelity parity mismatch: {max_f_parity_err}"

    X_tr = pack_features(th_tr, u_tr)
    X_te = pack_features(th_te, u_te)

    # Target 1: 12 terminal Bloch coordinates [N, 12]
    Y_bloch_tr = rho_to_bloch(fin_tr).reshape(len(th_tr), 12)
    Y_bloch_te = rho_to_bloch(fin_te).reshape(len(th_te), 12)

    # Target 2: 32 gauge-free Choi square-root Kraus coordinates [N, 32]
    Y_kraus_tr = np.stack([tomo_to_gauge_free_kraus_vec(fin_tr[i]) for i in range(len(th_tr))], axis=0)

    # Verify exact CPTP channel reconstruction from gauge-free Kraus targets on training set
    max_recon_err = 0.0
    for i in range(10):
        k4 = qr_stiefel_project_kraus(Y_kraus_tr[i])
        out_rec = apply_kraus_to_tomo(k4)
        max_recon_err = max(max_recon_err, float(np.max(np.abs(out_rec - fin_tr[i]))))
    assert max_recon_err < 1e-10, f"Gauge-free Kraus target reconstruction error: {max_recon_err}"

    # Fit Model A: Unconstrained scikit-learn MLPRegressor on Bloch vectors
    scaler_x = StandardScaler().fit(X_tr)
    Xs_tr = scaler_x.transform(X_tr)
    Xs_te = scaler_x.transform(X_te)

    mlp_bloch = MLPRegressor(
        hidden_layer_sizes=(48,),
        activation="tanh",
        solver="adam",
        learning_rate_init=5e-3,
        batch_size=36,
        alpha=0.15,
        max_iter=800,
        n_iter_no_change=25,
        tol=1e-4,
        random_state=42,
    ).fit(Xs_tr, Y_bloch_tr)

    # Fit Model B: Unconstrained scikit-learn Quadratic Polynomial Ridge on Bloch vectors
    poly_x = PolynomialFeatures(degree=2, include_bias=False).fit(Xs_tr)
    Xp_tr = poly_x.transform(Xs_tr)
    Xp_te = poly_x.transform(Xs_te)
    ridge_bloch = Ridge(alpha=15.0).fit(Xp_tr, Y_bloch_tr)

    # Fit Model C: Physically Consistent CPTP-Sklearn (Ridge + MLPRegressor + QR Stiefel Projection)
    ridge_kraus = Ridge(alpha=20.0).fit(Xp_tr, Y_kraus_tr)
    mlp_kraus = MLPRegressor(
        hidden_layer_sizes=(48,),
        activation="tanh",
        solver="adam",
        learning_rate_init=5e-3,
        batch_size=36,
        alpha=0.30,
        max_iter=800,
        n_iter_no_change=25,
        tol=1e-4,
        random_state=42,
    ).fit(Xs_tr, Y_kraus_tr)

    # Fast exact NumPy forward helpers matching fitted scikit-learn models bit-for-bit
    x_mean, x_scale = scaler_x.mean_, scaler_x.scale_
    p_idx_i, p_idx_j = np.triu_indices(Xs_tr.shape[1])

    def fast_scale(x: np.ndarray) -> np.ndarray:
        return (x - x_mean) / x_scale

    def fast_poly2(xs: np.ndarray) -> np.ndarray:
        # Matches PolynomialFeatures(degree=2, include_bias=False) column order
        quad = xs[..., p_idx_i] * xs[..., p_idx_j]
        return np.concatenate([xs, quad], axis=-1)

    def fast_mlp(mdl: MLPRegressor, xs: np.ndarray) -> np.ndarray:
        h = np.tanh(xs @ mdl.coefs_[0] + mdl.intercepts_[0])
        return h @ mdl.coefs_[1] + mdl.intercepts_[1]

    def fast_ridge(mdl: Ridge, xp: np.ndarray) -> np.ndarray:
        return xp @ mdl.coef_.T + mdl.intercept_

    # Fail-closed parity check between fast NumPy helpers and scikit-learn .predict()
    assert np.allclose(fast_mlp(mlp_bloch, Xs_te), mlp_bloch.predict(Xs_te), atol=1e-12)
    assert np.allclose(fast_ridge(ridge_bloch, fast_poly2(Xs_te)), ridge_bloch.predict(Xp_te), atol=1e-12)
    assert np.allclose(fast_mlp(mlp_kraus, Xs_te), mlp_kraus.predict(Xs_te), atol=1e-12)
    assert np.allclose(fast_ridge(ridge_kraus, fast_poly2(Xs_te)), ridge_kraus.predict(Xp_te), atol=1e-12)

    def predict_cptp_tomo(X_in: np.ndarray) -> tuple[np.ndarray, float]:
        xs = fast_scale(X_in)
        raw = 0.5 * fast_ridge(ridge_kraus, fast_poly2(xs)) + 0.5 * fast_mlp(mlp_kraus, xs)
        outs = np.zeros((len(X_in), 4, 2, 2), dtype=np.complex128)
        max_comp_err = 0.0
        for i in range(len(X_in)):
            k4 = qr_stiefel_project_kraus(raw[i])
            comp = np.einsum("kba,kbc->ac", k4.conj(), k4)
            max_comp_err = max(max_comp_err, float(np.linalg.norm(comp - I2)))
            outs[i] = apply_kraus_to_tomo(k4)
        return outs, max_comp_err

    def eval_bloch_model(mode: str, X_in: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xs = fast_scale(X_in)
        raw = fast_mlp(mlp_bloch, xs) if mode == "mlp" else fast_ridge(ridge_bloch, fast_poly2(xs))
        r_pred = raw.reshape(len(X_in), 4, 3)
        rho_pred = bloch_to_rho(r_pred)
        f_pred = gate_fidelity_x(rho_pred)
        max_r_norm = np.max(np.linalg.norm(r_pred, axis=-1), axis=-1)
        return f_pred, max_r_norm, r_pred

    # 1. Held-out test evaluation (40 unseen depth-6 HEOM bath-pulse channels)
    f_te_mlp, r_te_mlp, bl_te_mlp = eval_bloch_model("mlp", X_te)
    f_te_rdg, r_te_rdg, bl_te_rdg = eval_bloch_model("ridge", X_te)
    rho_te_cptp, max_comp_te = predict_cptp_tomo(X_te)
    f_te_cptp = gate_fidelity_x(rho_te_cptp)
    bl_te_cptp = rho_to_bloch(rho_te_cptp)
    r_te_cptp = np.max(np.linalg.norm(bl_te_cptp, axis=-1), axis=-1)

    assert max_comp_te < 1e-13, f"CPTP-Sklearn Kraus completeness violated: {max_comp_te}"
    assert np.all((f_te_cptp >= -1e-12) & (f_te_cptp <= 1.0 + 1e-12))
    assert float(np.max(r_te_cptp)) <= 1.0 + 1e-12

    # 2. Adversarial pulse-optimization stress test across all 25 held-out Bath Set A points (ver_theta)
    # Maximize surrogate-predicted X-gate fidelity over bounded pulses u in [-2, 2]^16 using L-BFGS-B
    bounds = [(-UMAX, UMAX)] * 16
    u_init = np.zeros((8, 2), dtype=float)
    u_init[:, 0] = math.pi / 8.0  # closed-system X-gate pulse

    def run_pulse_opt_stress(mode: str) -> tuple[np.ndarray, np.ndarray, float]:
        f_opts, r_opts = [], []
        worst_comp = 0.0
        rng_opt = np.random.default_rng(123)
        for th in ver_theta:
            th_n = np.array([(th[0] - LAM_BOUNDS[0]) / (LAM_BOUNDS[1] - LAM_BOUNDS[0]),
                             (th[1] - GAM_BOUNDS[0]) / (GAM_BOUNDS[1] - GAM_BOUNDS[0])])

            def neg_fid(u_flat: np.ndarray) -> float:
                x_row = np.concatenate([th_n, u_flat / UMAX])[None, :]
                xs = fast_scale(x_row)
                if mode == "cptp":
                    raw = 0.5 * fast_ridge(ridge_kraus, fast_poly2(xs)) + 0.5 * fast_mlp(mlp_kraus, xs)
                    k4 = qr_stiefel_project_kraus(raw[0])
                    out4 = apply_kraus_to_tomo(k4)[None, ...]
                    return -float(gate_fidelity_x(out4)[0])
                raw = fast_mlp(mlp_bloch, xs) if mode == "mlp" else fast_ridge(ridge_bloch, fast_poly2(xs))
                r_p = raw.reshape(1, 4, 3)
                return -float(gate_fidelity_x(bloch_to_rho(r_p))[0])

            # 2 fast starts (closed-system + perturbed) via L-BFGS-B
            best_u = u_init.ravel()
            best_val = neg_fid(best_u)
            for s_idx in range(2):
                u0 = u_init.ravel() if s_idx == 0 else np.clip(u_init.ravel() + rng_opt.normal(0.0, 0.7, size=16), -UMAX, UMAX)
                res = minimize(neg_fid, u0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 25, "ftol": 1e-4})
                if res.fun < best_val:
                    best_val = res.fun
                    best_u = res.x

            x_best = pack_features(th[None, :], best_u.reshape(1, 8, 2))
            if mode == "cptp":
                out4, c_err = predict_cptp_tomo(x_best)
                worst_comp = max(worst_comp, c_err)
                f_val = float(gate_fidelity_x(out4)[0])
                r_val = float(np.max(np.linalg.norm(rho_to_bloch(out4), axis=-1)))
            else:
                f_arr, r_arr, _ = eval_bloch_model(mode, x_best)
                f_val, r_val = float(f_arr[0]), float(r_arr[0])
            f_opts.append(f_val)
            r_opts.append(r_val)
        return np.asarray(f_opts), np.asarray(r_opts), worst_comp

    f_opt_cptp, r_opt_cptp, comp_opt = run_pulse_opt_stress("cptp")
    f_opt_mlp, r_opt_mlp, _ = run_pulse_opt_stress("mlp")
    f_opt_rdg, r_opt_rdg, _ = run_pulse_opt_stress("ridge")

    # Strict physicality assertions on CPTP-Sklearn (0% violation guarantee)
    cptp_viol_pct = 100.0 * float(np.mean((f_opt_cptp > 1.0 + 1e-9) | (f_opt_cptp < -1e-9) | (r_opt_cptp > 1.0 + 1e-9)))
    mlp_viol_pct = 100.0 * float(np.mean((f_opt_mlp > 1.0 + 1e-6) | (r_opt_mlp > 1.0 + 1e-6)))
    rdg_viol_pct = 100.0 * float(np.mean((f_opt_rdg > 1.0 + 1e-6) | (r_opt_rdg > 1.0 + 1e-6)))
    assert cptp_viol_pct == 0.0 and comp_opt < 1e-13, f"CPTP-Sklearn physicality failed! viol={cptp_viol_pct}%, comp={comp_opt}"
    assert mlp_viol_pct > 0.0 or rdg_viol_pct > 0.0, "Expected unconstrained Bloch surrogate to violate physicality under pulse opt!"

    return {
        "max_f_parity_err": max_f_parity_err,
        "max_comp_err": max(max_comp_te, comp_opt),
        "test_mae": {
            "CPTP-Sklearn": float(mean_absolute_error(f_te_arch, f_te_cptp)),
            "Unconstrained MLP": float(mean_absolute_error(f_te_arch, f_te_mlp)),
            "Unconstrained Ridge": float(mean_absolute_error(f_te_arch, f_te_rdg)),
        },
        "test_bloch_rmse": {
            "CPTP-Sklearn": float(np.sqrt(np.mean((bl_te_cptp.reshape(len(th_te), 12) - Y_bloch_te) ** 2))),
            "Unconstrained MLP": float(np.sqrt(np.mean((bl_te_mlp.reshape(len(th_te), 12) - Y_bloch_te) ** 2))),
            "Unconstrained Ridge": float(np.sqrt(np.mean((bl_te_rdg.reshape(len(th_te), 12) - Y_bloch_te) ** 2))),
        },
        "opt_f": {"CPTP-Sklearn": f_opt_cptp, "Unconstrained MLP": f_opt_mlp, "Unconstrained Ridge": f_opt_rdg},
        "opt_r": {"CPTP-Sklearn": r_opt_cptp, "Unconstrained MLP": r_opt_mlp, "Unconstrained Ridge": r_opt_rdg},
        "opt_viol_pct": {"CPTP-Sklearn": cptp_viol_pct, "Unconstrained MLP": mlp_viol_pct, "Unconstrained Ridge": rdg_viol_pct},
    }


def save_summary_figure(arch: dict, sk: dict) -> list[Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9.5,
    })

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7), dpi=200)

    # Panel (a): Live CPU scikit-learn adversarial pulse-opt physicality audit (25 Bath Set A points)
    ax = axes[0]
    ax.axhspan(1.0, 1.55, color="#FEE2E2", alpha=0.65, zorder=0, label=r"Nonphysical ($\widehat{F}>1$ or $\|r\|>1$)")
    ax.axvspan(1.0, 2.25, color="#FEE2E2", alpha=0.35, zorder=0)
    ax.axhline(1.0, color=PALETTE["crimson"], ls="--", lw=1.1)
    ax.axvline(1.0, color=PALETTE["crimson"], ls="--", lw=1.1)
    ax.scatter(
        np.minimum(sk["opt_r"]["Unconstrained Ridge"], 2.15),
        np.minimum(sk["opt_f"]["Unconstrained Ridge"], 1.48),
        color=PALETTE["amber"], marker="^", s=34, alpha=0.85,
        label=f"Ridge Bloch ({sk['opt_viol_pct']['Unconstrained Ridge']:.0f}% viol.)",
    )
    ax.scatter(
        np.minimum(sk["opt_r"]["Unconstrained MLP"], 2.15),
        np.minimum(sk["opt_f"]["Unconstrained MLP"], 1.48),
        color=PALETTE["crimson"], marker="x", s=36, lw=1.5,
        label=f"MLP Bloch ({sk['opt_viol_pct']['Unconstrained MLP']:.0f}% viol.)",
    )
    ax.scatter(
        sk["opt_r"]["CPTP-Sklearn"], sk["opt_f"]["CPTP-Sklearn"],
        color=PALETTE["teal"], marker="o", s=36, edgecolor="#0F172A", lw=0.4, zorder=5,
        label="CPTP-Sklearn (0% viol.)",
    )
    ax.set_xlim(0.55, 2.22)
    ax.set_ylim(0.55, 1.52)
    ax.set_xlabel(r"Max Bloch radius $\max_j \|\widehat{\mathbf{r}}_j\|_2$")
    ax.set_ylabel(r"Predicted $X$-gate fidelity $\widehat{F}$")
    ax.set_title("(a) Live CPU Pulse-Opt Physicality Audit", fontsize=10, pad=6)
    ax.legend(frameon=False, fontsize=7.3, loc="lower right")
    ax.grid(alpha=0.22, lw=0.6)

    # Panel (b): Archived K=12 multi-target depth-6 HEOM fidelities (multi_target_summary.csv)
    ax = axes[1]
    gates = [r["gate"].replace("_pi3", r"($\frac{\pi}{3}$)").replace("_2pi3", r"($\frac{2\pi}{3}$)") for r in arch["cptp_mt"]]
    f_cptp = [req_float(r, "mean_F") for r in arch["cptp_mt"]]
    f_gru = [req_float(r, "mean_F") for r in arch["gru_mt"]]
    f_mkv = [req_float(r, "mean_F") for r in arch["markov_mt"]]
    xg = np.arange(len(gates))
    ax.plot(xg, f_cptp, "o-", color=PALETTE["teal"], lw=2.0, ms=4.5, label="CPTP-ME-robust (0% viol.)")
    ax.plot(xg, f_gru, "s--", color=PALETTE["crimson"], lw=1.6, ms=4.0, label=f"GRU-robust (up to {arch['max_gru_nonphys_pct']:.1f}% viol.)")
    ax.plot(xg, f_mkv, "^:", color=PALETTE["slate"], lw=1.5, ms=4.0, label="Markov-robust")
    ax.set_xticks(xg)
    ax.set_xticklabels(gates, rotation=42, ha="right", fontsize=7.2)
    ax.set_ylim(0.77, 0.945)
    ax.set_ylabel("Depth-6 HEOM Mean Fidelity $F$")
    ax.set_title("(b) Archived $K=12$ Multi-Target HEOM", fontsize=10, pad=6)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    ax.grid(alpha=0.22, lw=0.6)

    # Panel (c): Archived cumulative CPU wall-clock amortization (K=1..12)
    ax = axes[2]
    ks = [int(r["K"]) for r in arch["wc_rows"]]
    t_grape = [req_float(r, "grape_cum_s") / 60.0 for r in arch["wc_rows"]]
    t_cptp = [req_float(r, "cptp_cum_s") / 60.0 for r in arch["wc_rows"]]
    ax.plot(ks, t_grape, "o-", color=PALETTE["crimson"], lw=1.9, ms=4.5, label="Direct HEOM-GRAPE")
    ax.plot(ks, t_cptp, "s-", color=PALETTE["teal"], lw=2.0, ms=4.5, label="CPTP-ME (amortized)")
    ax.annotate(
        f"{arch['k12_speedup']:.2f}x speedup\nat K=12",
        xy=(12, t_cptp[-1]), xytext=(6.8, 92),
        arrowprops=dict(arrowstyle="->", lw=0.9, color=PALETTE["navy"]),
        fontsize=8.2, color=PALETTE["navy"],
    )
    ax.set_xlabel("Number of compiled target gates $K$")
    ax.set_ylabel("Cumulative 1-Thread CPU Time (min)")
    ax.set_title("(c) Archived Multi-Target Amortization", fontsize=10, pad=6)
    ax.legend(frameon=False, fontsize=8.0, loc="upper left")
    ax.grid(alpha=0.22, lw=0.6)

    fig.tight_layout(w_pad=1.8)
    pdf_path = OUT_DIR / "cptp_sklearn_repro.pdf"
    png_path = OUT_DIR / "cptp_sklearn_repro.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return [pdf_path, png_path]


def main() -> None:
    t0 = time.perf_counter()
    print("=== Paper #12 CPU Scikit-Learn Companion & Provenance Audit (Bath-Robust QControl) ===")
    arch = audit_archived_paper12_tables()
    print(f"[PASS] Archived CSVs verified: K=12 CPTP-ME 0% nonphys vs GRU up to {arch['max_gru_nonphys_pct']:.1f}% nonphys; "
          f"CPU speedup={arch['k12_speedup']:.2f}x; 2Q CZ={arch['cz_f']:.4f}, CNOT={arch['cnot_f']:.4f}")

    sk = run_cpu_sklearn_cptp_pipeline()
    print(f"[PASS] Real HEOM data.npz parity err={sk['max_f_parity_err']:.2e} | "
          f"QR-Stiefel Kraus completeness err={sk['max_comp_err']:.2e}")
    print("  Held-out 40-channel HEOM test accuracy & 25-point adversarial pulse-opt physicality:")
    for name in ("CPTP-Sklearn", "Unconstrained MLP", "Unconstrained Ridge"):
        print(
            f"  {name:20s} | test F MAE={sk['test_mae'][name]:.4f} | Bloch RMSE={sk['test_bloch_rmse'][name]:.4f} | "
            f"opt max F_hat={float(np.max(sk['opt_f'][name])):.4f} | max ||r||={float(np.max(sk['opt_r'][name])):.4f} | "
            f"viol={sk['opt_viol_pct'][name]:5.1f}%"
        )

    outs = save_summary_figure(arch, sk)
    elapsed = time.perf_counter() - t0
    print(f"\n[OK] Saved outputs: {', '.join(str(p.relative_to(ROOT)) for p in outs)} ({elapsed:.2f} s)")


if __name__ == "__main__":
    main()
