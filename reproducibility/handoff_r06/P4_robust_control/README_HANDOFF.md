# HANDOFF — Paper "Bath-robust quantum control through a completely positive surrogate of non-Markovian dynamics" (programme paper P4)

Prepared 2026-10-26 for the writing agent. Everything stated here is backed by a file in this package; file paths
are relative to this package. Read sections 1-6 before choosing claims; section 8 lists what may and may not be
claimed. House writing rules: see AGENTS.md (included) — scientific article style, no "we/our", no "it/its",
"Equation/Figure/Table" never at sentence start, no manual bold/italics in prose, citations next to the claim.

---------------------------------------------------------------------------------------------------------------
## 0. One-paragraph summary (what was done and found)
A qubit is driven by piecewise-constant controls while coupled to a non-Markovian Drude-Lorentz bath whose
parameters (coupling lambda, cutoff gamma) are uncertain within a box. Exact dynamics come from the hierarchical
equations of motion (HEOM). A control-conditioned surrogate that is linear and completely positive (CPTP) in the
initial state by construction (the "CPTP memory embedding", CPTP-ME, from programme paper P2) is trained on 880 HEOM
trajectories of random pulses, then used to optimise X-gate pulses for the worst 25% of the bath box (CVaR).
Every pulse is verified with HEOM on held-out bath parameters. Result: the surrogate-optimised pulses reach the same
verified fidelity as GRAPE with exact gradients through HEOM (0.929 vs 0.929 on a fresh bath draw; 0.9217 vs 0.9223
on the held-out set) using 10-20x fewer HEOM propagations, and beat HEOM-in-the-loop CMA-ES with 6.8x the HEOM budget
by 35% in infidelity. An unconstrained recurrent surrogate (GRU, LSTM-control type) trained on the same data is
exploited by the optimiser: it predicts infeasible fidelities up to 1.032 and its pulses are 35-41% worse.
The robust objective adds only a small gain over nominal optimisation (-6% infidelity).

---------------------------------------------------------------------------------------------------------------
## 1. Problem, gap and positioning
Problem. Optimal control of a qubit in a structured non-Markovian bath needs the spectral density, which is uncertain
in experiments; robust control must optimise worst-case or risk-sensitive fidelity over the bath uncertainty set.
Exact solvers (HEOM) inside a robust optimisation loop are expensive (many bath points x many iterations); neural
surrogates are cheap but (i) are usually trained at a fixed bath, (ii) predict only observables, and (iii) can be
exploited by the optimiser where they are wrong or unphysical (fidelities > 1).
Gap (typed in ledgers/novelty_ledger.json): access/resource gap (robustness over non-Markovian bath spectra is
expensive with exact solvers) + guarantee gap (no surrogate-based robust controller with physically consistent
predictions and exact verification).
Closest work (ledgers/literature_ledger.json; verify metadata before citing — verification_status PARTIAL):
* LSTM-predicted dynamics for control, Phys. Rev. A (2026), arXiv 2602.04480 — fixed bath, no robustness, no validity.
* Forked PINN for non-Markovian dynamics and control, arXiv 2607.12567 (2026) — soft physics, no HEOM verification.
* Robust gate preparation in open environments, arXiv 2410.01161 (2024) — Lindblad, robust over coupling strength.
* Risk-sensitive GRAPE, Phys. Rev. A 104, 012422 (2021) — robust objective (credited for CVaR-type objective).
* Sampling-based learning control of inhomogeneous ensembles, Phys. Rev. A 89, 023402 (2014) — ensemble control
  (robust objective = ensemble control; credited).
* Conservative objective models, ICML 2021 — offline model-based optimisation / surrogate exploitation (credited).
* HEOM optimal control, New J. Phys. (2018), doi 10.1088/1367-2630/aab651 — exact non-Markovian control, no robustness.
Novelty decision: SURVIVES_DOCUMENTED_SEARCH_BOUNDARY (3 search rounds incl. equivalence searches). The surviving
differentiator: robust (over bath spectra) control through a physically consistent amortized surrogate with exact
HEOM verification, plus measured exploitation of an unconstrained surrogate. Not novel per se: CVaR/robust
objectives, surrogate-based control, the surrogate class (from P2).

---------------------------------------------------------------------------------------------------------------
## 2. Physical model and data (code/p4ctrl.py; ledgers/contract_v2.py; results/run/data_meta.json)
* System Hamiltonian H(t) = u_x(t) sigma_x + u_y(t) sigma_y; controls piecewise constant over 8 segments, total time
  T = 4, output step dt = 0.1 (40 steps); amplitude bound |u| <= 2 via u = 2 tanh(z).
* Bath: Drude-Lorentz J(w) = 2 lambda gamma w / (w^2 + gamma^2), coupling operator sigma_z, inverse temperature
  beta = 0.5, 3 Matsubara terms + terminator, HEOM depth 6 (QuTiP 5.3.1 HEOMSolver). Depth 5 vs 8 differ by
  <= 2e-4 in a pre-check (AM1).
* Uncertainty box Theta: lambda in [0.01, 0.05], gamma in [1, 4]. (v1 contract box lambda in [0.2, 0.6] was
  abandoned before data because coherence is destroyed within T = 4; see ledgers/iteration_log.json AM1.)
* Target: X gate U = exp(-i pi/2 sigma_x); metric: average gate fidelity of the map reconstructed from the outputs
  of 4 tomographic inputs |0>, |1>, |+>, |+i> (exact for linear maps).
* Training data: 150 train / 30 val / 40 test (theta, pulse) samples, theta uniform in the box, z ~ N(0, 1) per
  segment and axis; 4 tomographic trajectories each: 880 HEOM runs, sha256 11e6cc72... (data.npz).
* Robust objective: CVaR_0.25 (mean of the worst 4) of the predicted fidelity over a 4x4 grid of Theta.
* Verification: every pulse simulated with HEOM depth 6 on 25 held-out bath points (seed 12345) and, for the
  final comparison, on a fresh draw of 25 bath points (seed 777) generated after all methods were frozen.

---------------------------------------------------------------------------------------------------------------
## 3. Methods (all in code/)
Proposed: CPTP-ME (control-conditioned CPTP memory embedding). For segment s the hypernetwork maps
(theta, u_s) to W = 8 CPTP channels on C^2 (x) C^{d_M} (d_M = 2, Kraus rank 4 via a QR isometry) and mixing weights;
sigma_{t+1} = sum_k w_k Phi_k(sigma_{t-k}); sigma_0 = rho0 (x) tau(theta); rho_t = Tr_M sigma_t. Linear and CPTP in
rho0 for every (theta, u) by construction. Training: Bloch MSE over 40-step rollouts of the 4 tomographic inputs,
Adam, 1000 steps, batch 32, LR 3e-3 (pilot {1e-3, 3e-3} x 300 steps on validation), cosine schedule, best-val
checkpoint, seeds 0-2. Validation errors 0.0072-0.0118 (mean trace distance).
Optimiser (surrogate methods): Adam lr 0.05 on z, 300 iterations, 4 restarts in one batch (restart 0 from the
closed-system pulse), best restart by surrogate objective.
Baselines (roles fixed in the contract before data):
| Baseline | Role | Description | Budget |
|---|---|---|---|
| GRU-robust | closest (LSTM-control type) | autoregressive GRU conditioned on (theta, u_t), unconstrained Bloch increments, same data/steps/optimiser | same 880 trajectories |
| CPTP-ME-nominal | ablation | same surrogate, optimised at the box centre only | same |
| Markov-robust | closest (Markovian robust control) | white-noise Lindblad model of the same bath (coherence decay 8 lambda/(gamma beta)), same optimiser | 0 HEOM calls |
| ES-same-budget | simple same-budget | (1+4)-ES directly on HEOM, CVaR on the 4 box corners, 148 gate evaluations | equal HEOM budget |
| ES-10x-budget | reference | (1+4)-ES, 16-point grid, 1488 gate evaluations | 10x |
| Best-of-data | one-line heuristic | best training pulse by its single-theta fidelity | 0 extra |
| Closed-system | textbook | constant u_x = pi/8 | 0 |
| CMA-ES same / 10x budget (DEV1, post-hoc) | strong derivative-free | pycma 4.5.0, default population, sigma0 0.5, 4-corner CVaR, 144 / 1488 gate evaluations | 1x / 10x |
| GRAPE-HEOM-robust (DEV2, post-hoc) | exact-model optimal control | HEOM generator affine in u extracted from QuTiP, RK4 in torch with exact autograd gradients, L-BFGS (strong Wolfe), 2 restarts, same CVaR on the 4x4 grid; optimised at depth 4 (implementation within 1e-5 of QuTiP at depth 4, 4e-5 of depth 6), verified at depth 6 | ~1.7e4 depth-4 propagations per seed |
Post-hoc baselines are logged (ledgers/iteration_log.json DEV1, DEV2) and confirmed on the fresh bath draw.

---------------------------------------------------------------------------------------------------------------
## 4. Theory (notes/01_direction_novelty_theory.md section 4; code/redteam_T2.json)
T1 (consistency under control; construction-level, label as proposition/remark, not a deep theorem). For every
control sequence and bath parameter the predicted map is linear and CPTP; predicted state and gate fidelities lie in
[0, 1] and are attained by a physical process. An unconstrained surrogate can return F_hat > 1 (observed: 1.032).
T2 (verification bound; elementary). For pure targets and any Hermitian unit-trace prediction,
|F - F_hat| <= D(rho, rho_hat) (trace distance); numerical red team PASS (code/redteam_T2.json, max violation
-1.5e-5 i.e. none). Hence verified worst-case fidelity >= predicted worst-case minus the maximal prediction error.
A certified bound over the continuous box would need a Lipschitz constant of F in theta — NOT derived; only finite
verification sets are claimed (claim C6).
Programme lemma (programme paper P2, Pi-1): for linear surrogates the error on any input state is bounded by
(1 + 2 sqrt 2) x the maximal error on the 4 tomographic inputs, so the gate-fidelity error of the CPTP surrogate is
controlled by its tomographic errors; nonlinear surrogates have no such certificate.

---------------------------------------------------------------------------------------------------------------
## 5. Results (results/run/FINAL_TABLES_P4.md is the master table; per-theta data in the CSVs)
Held-out bath set (25 theta) — mean / worst-case verified fidelity (seed-averaged; 3 seeds unless noted):
| Method | mean F | worst F | HEOM calls |
|---|---|---|---|
| GRAPE-HEOM-robust (exact gradients) | 0.9223 | 0.8667 | ~1.7e4 (depth 4) |
| CPTP-ME-robust (proposed) | 0.9217 | 0.8652 | 880 |
| CPTP-ME-nominal | 0.9169 | 0.8596 | 880 |
| CMA-ES 10x budget (2 seeds) | 0.8802 | 0.8204 | 5952 |
| GRU-robust | 0.8799 | 0.8140 | 880 |
| Markov-robust | 0.8608 | 0.7800 | 0 |
| ES same budget | 0.8479 | 0.7570 | 592 |
| Closed-system pulse | 0.8338 | 0.7129 | 0 |
| Best training pulse | 0.8302 | 0.7741 | 880 |
| ES 10x budget | 0.8288 | 0.7380 | 5952 |
| CMA-ES same budget | 0.8122 | 0.7454 | 576 |
Fresh bath draw (seed 777, 25 theta; all pulses frozen): GRAPE 0.9290 / CPTP-ME-robust 0.9290 (parity, p = 0.90) /
CPTP-ME-nominal 0.9236 / CMA-10x 0.8827 / GRU 0.8787 / Markov 0.8542 / ES-same 0.8396 / Best-of-data 0.8303 /
ES-10x 0.8201 / Closed-system 0.8190 / CMA-same 0.8096 (results/run/confirm_fresh_stats.csv, grape_verification.csv).
Paired statistics (bootstrap over theta, 10,000 resamples, Holm): CPTP-ME-robust has lower infidelity than every
comparator except GRAPE (Holm p <= 0.001; relative reductions 35% vs CMA-10x, 35% vs GRU, 44% vs Markov, 49% vs ES,
53-58% vs simple heuristics, 6% vs nominal). Versus GRAPE: +0.7% infidelity on held-out (p = 0.004), parity on the
fresh draw (p = 0.90). Full table: results/run/final_paired_vs_cptp.csv.
Exploitation (results/run/gap.csv): mean predicted-minus-verified fidelity at the optimum: CPTP-ME -0.005 (mean
|gap| 0.011), GRU +0.094 (max predicted 1.032), Markov -0.041; paired |gap| difference GRU - CPTP 0.083
(CI 0.079-0.087).
Surrogate accuracy on 40 held-out random pulses (results/run/surrogate_test.csv): CPTP-ME mean trace distance 0.0087,
gate-fidelity error 0.0029, all states valid; GRU 0.037, 0.0128, 6.3% invalid states (Bloch norm up to 1.11).
Negative/weak results to report: robust vs nominal gain is small; wall-clock of the surrogate pipeline (~17 CPU-min
training + optimisation) is not favourable against CMA-ES on this cheap single-qubit HEOM — the advantage is in HEOM
calls; the frozen (1+4)-ES degrades with more budget (weak baseline, kept as reported reference).

---------------------------------------------------------------------------------------------------------------
## 6. Iteration history (ledgers/iteration_log.json) — must be disclosed honestly
* AM1 (before data): bath box moved to weak coupling, second control axis, same-budget ES, best-of-data and
  closed-system baselines added, finite-difference HEOM GRAPE removed (unaffordable), AIQD surrogate dropped.
* DEV1 (after verification): CMA-ES added because the ES reference was weak; confirmed on the fresh bath draw.
* DEV2 (after verification; user-approved): GRAPE with exact gradients through HEOM added; parity with the
  surrogate on the fresh draw.
* Implementation notes: Kraus rank D (not D^2) in the control surrogate (contract config "kraus_rank": 4); GRAPE
  memory fix (shared columns, mathematically identical); all compute on Colab/local CPU as logged.

---------------------------------------------------------------------------------------------------------------
## 7. Figures suggested (each with its data source)
1. Schematic: data (HEOM, random pulses) -> CPTP surrogate -> CVaR optimisation over Theta -> HEOM verification
   (TikZ; every arrow = real data flow).
2. Verified fidelity per bath point (scatter: x = held-out theta index or (lambda, gamma) map, y = F) for
   CPTP-ME-robust, GRAPE, CMA-10x, GRU, Markov (verification_with_cma.csv, grape_verification.csv).
3. Fidelity vs HEOM calls (Pareto: x log HEOM calls, y mean/worst F) for all methods (FINAL_TABLES_P4.md).
4. Predicted vs verified fidelity at the optimum (exploitation): CPTP vs GRU (verification.csv F_hat, F).
5. Optional: optimised pulse shapes u_x(t), u_y(t) for CPTP-ME vs GRAPE (state.json pulses z, grape_seed*.json z).

---------------------------------------------------------------------------------------------------------------
## 8. Claims (ledgers/claim_ledger.json is authoritative; summary)
Allowed: C1 (beats every derivative-free / Markovian / heuristic / unconstrained-surrogate challenger, incl. CMA-ES at
6.8x budget; confirmed on fresh draw); C7 (parity with exact-gradient GRAPE through HEOM at 10-20x fewer HEOM
propagations); C2 (unconstrained surrogate exploited; infeasible fidelities); C3 (robust objective: modest gain);
C5 (surrogate accuracy); C4 (cost in HEOM calls, not wall-clock); C6 (no certified continuous-box bound).
Prohibited wording: "optimal control", "globally optimal", "better than GRAPE", "certified robust control",
"faster than HEOM optimisation" (wall-clock), "scalable to many qubits", "quantum advantage".
Central bounded claim suggestion: "Optimising through a completely positive, control-conditioned surrogate of
non-Markovian dynamics reaches the verified fidelity of exact-gradient optimal control through HEOM with an order of
magnitude fewer exact-solver propagations, whereas an unconstrained surrogate of the same data is exploited."
Limitations to state: single qubit; narrow bath box; one temperature; finite verification sets; GRAPE optimised at
depth 4; HEOM cheap here, so cost advantage measured in solver calls.

---------------------------------------------------------------------------------------------------------------
## 9. Reproduce
Local CPU or Colab: `python code/p4ctrl.py --out RUN --workers 4` (stages gen, pilot, train, opt, es, verify,
report); `python code/cma_check.py --out RUN`; `python code/confirm_fresh.py --out RUN`; GRAPE:
`bash code/run_colab_grape.sh` (check, opt seeds 0-2, verify). QuTiP 5.3.1, torch >= 2.11, pycma 4.5.0.
Code hashes: ledgers/code_sha256.txt. Programme context: programme/PROGRAMME_PLAN.md, programme/theory/.

## 10. Package index
code/ (p4ctrl.py core pipeline; cma_check.py; confirm_fresh.py; p4_grape.py; run_colab_grape.sh; redteam_T2.json)
ledgers/ (contract v1 backup + v2, novelty, literature, assumptions, metric registry, formula-code map, data audit,
iteration log, claim ledger)
notes/ (01 direction-novelty-theory; 02 result forensics)
results/run/ (data.npz, models/, state.json, report.md, FINAL_TABLES_P4.md, all CSV/JSON results)
programme/ (programme plan and core theory status), AGENTS.md (house rules), PROGRAM_STATUS.md
