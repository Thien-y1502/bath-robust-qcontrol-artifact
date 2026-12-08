# Paper 4 — Bath-robust quantum control through physically consistent amortized surrogates
State: CANDIDATE -> PRIOR_ART_SEARCHED -> EQUIVALENCE_SEARCHED (2026-10-25). Depends on Paper 2 (amortized CPTP memory surrogate).

## 1. Problem
Optimal control of a qubit in a non-Markovian bath requires the bath spectral density, which is uncertain in experiments. Robust control must maximise the worst-case (or risk-sensitive) fidelity over a set of bath parameters Θ. Exact HEOM-in-the-loop optimisation over Θ is expensive; neural surrogates are fast, but an optimiser drives controls toward regions where the surrogate is wrong (surrogate exploitation), and unconstrained surrogates can report fidelities that no physical evolution can reach.

## 2. Closest work
| Work | Bath model | Robust over bath? | Surrogate | Physical validity | Verified on exact dynamics |
|---|---|---|---|---|---|
| LSTM-predicted dynamics for control (PRA 2026; arXiv 2602.04480) | non-Markovian (unspecified) | no | LSTM | not enforced | not stated |
| Forked PINN for non-Markovian dynamics and control (arXiv 2607.12567) | Lorentz–Drude | no | PINN | soft | learned |
| Robust gate preparation in open environments (arXiv 2410.01161) | Lindblad | yes (coupling strength) | none (Legendre expansion) | exact Lindblad | yes |
| Approximate open-GRAPE robust control (arXiv 2603.05249) | Lindblad / decoherence | Hamiltonian uncertainty | none | exact | yes |
| Risk-sensitive GRAPE (Ge & Wu, PRA 104, 012422, 2021) | generic | yes (sampling) | none | exact | yes |
| HEOM optimal control (NJP 2018, doi 10.1088/1367-2630/aab651); Krotov non-Markovian (arXiv 1203.6128) | spin-boson / HEOM | no | none | exact | yes |
| Process-tensor control unification (2024) | general | no | process tensor | yes | — |
| Distributionally robust surrogate optimal control (arXiv 2105.10070; classical systems) | — | yes | surrogate + Wasserstein sets | — | — |
Gap (typed): access/resource gap (robustness over non-Markovian bath spectra is unaffordable with exact solvers) + guarantee gap (no surrogate-based robust control with physically consistent predictions and exact verification).

## 3. Technical object
Control-conditioned amortized CPTP memory surrogate (Paper 2 object with the control amplitude u_t entering the hypernetwork at each step): rho_hat_T = Tr_M sigma_T(theta, u, rho0), linear and CPTP for every (theta, u). Robust objective: max_u CVaR_alpha / min over theta in Theta of F_hat(u, theta), F = average gate fidelity from the predicted dynamical map (4 tomographic rollouts) or state-transfer fidelity.

## 4. Theory (to lock)
T1 (consistency under control; construction-level). For every control sequence u and bath parameter theta the predicted map is linear and CPTP; predicted state and average gate fidelities lie in [0,1] and are attained by a physical (CPTP) evolution. An unconstrained surrogate can return F_hat > 1 or Choi matrices that are not PSD, which an optimiser can exploit.
T2 (verified robust certificate). For any surrogate, F(u,theta) >= F_hat(u,theta) - eps(u,theta) with eps = sup_{rho0} D(rho_T, rho_hat_T) (state fidelity) or the diamond-norm-type deviation bound for gate fidelity; hence min_theta F(u,theta) >= min_theta F_hat(u,theta) - sup_theta eps. With a finite verification set {theta_j} plus Lipschitz continuity of F in theta (bounded by the bath-coupling derivative of HEOM generators, to be derived), a certified lower bound on the worst-case true fidelity follows from finitely many HEOM verifications. Status: DERIVED; Lipschitz constant needs a rigorous derivation or must be replaced by an empirical grid statement (decide before freeze).
T3 (exploitation index). Define the surrogate–reality gap G = F_hat(u*) - F(u*) at the surrogate optimum; prediction: G is larger for unconstrained surrogates and for controls far from the training control distribution. Purely empirical (no theorem claimed).

## 5. Reviewer-2 attacks and decisive evidence
1. "GRAPE on HEOM directly is exact; why a surrogate?" -> report HEOM-in-the-loop cost for the robust objective (|Theta| x iterations) vs surrogate cost; include HEOM-GRAPE on a small Theta as an oracle baseline.
2. "Any surrogate plus final verification works." -> measure the gap G across surrogates (CPTP vs LSTM-type vs AIQD-type) at their own optima.
3. "Robust Lindblad control is enough." -> baseline: robust GRAPE on a Markovian (Lindblad/Redfield) approximation, verified on HEOM.
4. "Single-qubit spin-boson is a toy." -> non-claim beyond single qubit; state the boundary.

## 6. Compact experiment (budget <= 30-40 min T4 incl. HEOM)
Spin-boson qubit, control u(t) sigma_x piecewise constant (8 segments, T = 4/Delta); Theta: lambda in [0.2, 0.6], gamma in [2, 6], beta = 0.5. Data: 150 (theta, random pulse) samples x 4 tomographic states via QuTiP HEOM (depth chosen by the Paper-2 screening rule). Surrogates: CPTP-ME (control-conditioned), LSTM (closest prior), AIQD-type direct map; 3 seeds. Controllers: surrogate robust optimisation (CVaR over 16 theta samples), Markovian robust GRAPE, nominal (non-robust) GRAPE on HEOM at the centre theta (oracle-nominal). Verification: HEOM at 25 held-out theta per optimised pulse. Metrics: worst-case and mean true fidelity, gap G, wall-clock.

## 7. Novelty decision
SURVIVES_DOCUMENTED_SEARCH_BOUNDARY (moderate). Credited: robust control methods, surrogate-based control, Paper 2 surrogate. Unresolved risk: HEOM-gradient robust control papers under other terms ("hierarchical equations of motion" + "robust pulse").
