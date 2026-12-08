# Tier-2 Local CPU Execution Report (`08_J28_Bath_Robust`)

**Date:** 2026-12-08  
**Script:** `experiments/run_local_upgrades.py` (`py -3.12`)  
**Hardware / Runtime:** 12th Gen Intel Core i9-12950HX (16 physical cores / 24 logical processors); `numpy 2.2.6`, `scipy 1.18.1`, `torch 2.15.0+cpu`, `pandas 3.1.0`; single-thread pinning (`torch.set_num_threads(1)`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) for all optimization and training timing runs.  
**Execution Status:** `EXECUTED_LOCAL_CPU` (1-qubit multi-target amortization, HEOM-GRAPE benchmark, and depth-6 HEOM verification); `USER_EXECUTION_REQUIRED` strictly for optional 2-qubit CNOT/CZ extension (`experiments/two_qubit_cnot_colab.ipynb`, excluded from `main.tex`).

## 1. Solver Validation Against Frozen QuTiP Depth-6 Ground Truth (`solver_validation.csv`)
- **40 frozen random bath-pulse test cases (`data.npz`):** Pure-SciPy Drude–Lorentz depth-6 HEOM (`210` ADO blocks, matrix dim `840`, `expm_multiply`) matches QuTiP adaptive integration to `max |F_scipy - F_qutip| = 1.959e-05`, `mean = 5.958e-06`.
- **25 Bath Set A points (`CPTP-ME-robust|0`, `verification.csv`):** `max |F_scipy - F_qutip| = 1.799e-05`, `mean = 4.401e-06`.
- **Depth-4 RK4 HEOM generator check (`grape_check.json`):** Matches `0.4692121940592994` to `1e-16` (`0.4692121940592993`).

## 2. One-Time Preparation Wall-Clock Cost (`prep_timing.json`)
- **880-trajectory depth-6 HEOM dataset generation (`220` pairs $\times$ `4` tomographic states, 4 workers):** `84.08 s` (`336.34 s` 1-thread equivalent).
- **1,000-step `CPTP-ME` surrogate training (1 thread, 150,992 params):** `369.79 s` (validation trace distance `0.01260`).
- **1,000-step `GRU` surrogate training (1 thread, 70,275 params):** `145.89 s` (validation trace distance `0.03557`).
- **Combined 1-seed `CPTP-ME` prep (`4w data + 1t train`):** `453.87 s` (`1,193.45 s` if counting 3 training seeds; `706.11 s` strict 1-thread accounting).

## 3. Multi-Target Gate Amortization ($K=12$ Gates, 3,400 Depth-6 HEOM Verifications)
- **Target Catalog:** `X`, `Y`, `H`, `SX`, `SY`, `S`, `T`, `Rx_pi3`, `Rx_2pi3`, `Ry_pi3`, `Ry_2pi3`, `U_tilt`.
- **Depth-6 HEOM Fidelity (`multi_target_summary.csv`, 25 held-out Bath Set A points):**
  - `CPTP-ME-robust` (3 seeds/gate): `0.9159` (`Ry_2pi3`) to `0.9227` (`Rx_pi3`, `Ry_pi3`); composite gates `H = 0.9211`, `S = 0.9197`, non-Clifford `T = 0.9218`.
  - `CPTP-ME-robust` achieves statistically supported infidelity reductions (`p_holm <= 0.0005`, 10,000-resample paired bath bootstrap) over `GRU-robust` (`23.4%` to `36.8%`), `CPTP-ME-nominal` (`2.5%` to `9.5%`), `Markov-robust` (`43.8%` to `63.0%`), and `Closed-system` (`49.8%` to `53.4%`) across **all 12/12 gates**.
  - `HEOM-GRAPE-robust` (depth-4 RK4 L-BFGS, 2 restarts, `seed=0` directly executed on `X, Y, H, T`): `0.9278` (`X`), `0.9297` (`Y`), `0.9266` (`H`), `0.9205` (`T`).
- **Hallucination Gap (`hallucination_gap_summary.csv`):**
  - `CPTP-ME-robust`: `0/900` (`0.0%`) evaluations exceed `1.0` (`max F_hat = 0.9503`), mean `|G| = 0.0095–0.0122`.
  - `GRU-robust`: nonphysical `F_hat > 1.0` occurs on `2.7%` (`S`) to `46.7%` (`Ry_pi3`) of evaluations (`max F_hat = 1.0507` on `U_tilt`), with mean `|G| = 0.0700–0.1075`.

## 4. Measured CPU Wall-Clock Amortization (`wallclock_amortization.csv`)
- **Per-gate `CPTP-ME-robust` synthesis (`time.perf_counter()`, 1 thread):** `172.29 s` (`X`) to `219.74 s` (`H`), mean `204.35 s`.
- **Per-gate `HEOM-GRAPE-robust` (`time.perf_counter()`, 1 thread):** `1,245.19 s` (`X`), `1,363.98 s` (`Y`), `1,095.76 s` (`H`), `1,080.36 s` (`T`), mean `1,196.32 s`.
- **Cumulative Wall-Clock Speedup (1-seed prep `453.87 s`):** `1.99x` at $K=1$ (`626.2 s` vs `1,245.2 s`), `3.14x` at $K=2$, `3.52x` at $K=3$, `4.44x` at $K=7$, and **`4.94x` at $K=12$** (`2,906.1 s` vs `14,355.9 s`). Under 3-seed training prep (`1,193.45 s`), crossover occurs at $K=2$ (`1,571.2 s` vs `2,609.2 s`, `1.66x`) reaching **`3.94x` at $K=12$**.

## 5. Artifacts & Reproducibility Integrity
All CSVs and JSONs reside in `experiments/results/` with verified SHA-256 checksums in `experiments/results/sha256_manifest.json`.
