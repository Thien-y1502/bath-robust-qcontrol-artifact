# Programme core theory — statements, proofs, verification status (2026-10-25)

Programme object: a learned family Theta x U -> {Lambda_{theta,u}(t)} of dynamical maps (or memory embeddings), each
member linear and CPTP in the initial state by construction. All statements below are about that object.
Severity rule (Q1 OS): construction-level facts are labelled LEMMA and credited; only statements that distinguish the
method or bound what it can do are candidate THEOREMS.

## Pi-1 Unseen-input certificate (LEMMA; PROVEN; VERIFIED on real data)
Statement. Lambda, Lambda_hat linear on 2x2 matrices; rho = sum_i c_i rho_i with the tomographic inputs
{|0><0|, |1><1|, |+><+|, |+i><+i|} (c_0 = (1 - r_x - r_y + r_z)/2, c_1 = (1 - r_x - r_y - r_z)/2, c_+ = r_x, c_i = r_y).
Then D(Lambda_hat(rho), Lambda(rho)) <= K(rho) max_i D(Lambda_hat(rho_i), Lambda(rho_i)) with K(rho) = sum |c_i| <= 1 + 2 sqrt(2).
Proof: linearity + triangle inequality; K maximised on the sphere at r = -(1, 1, 0)/sqrt(2).
Consequence: for linear surrogates, error on every unseen initial state is certified by the measured error on 4 inputs;
no such certificate exists for nonlinear surrogates.
Verification (verify_TB_unseen_bound.json, Paper 2 D2 test, 3 seeds, 201 times, 2 unseen states):
CPTP-ME 0 / 38,400 violations (median lhs/bound 0.46); GRU 8.4%, Banchi RNN 13.9%, AIQD 16.6% violations.
Extension (Paper 4): average gate fidelity is linear in the map, so |F_hat - F| is bounded by the same tomographic errors.
Credit: elementary linear algebra; the operational use as a certificate for learned surrogates is the contribution.

## Pi-2 Single-input non-identifiability (LEMMA; PROVEN)
Statement. For any pure rho_0 there exist CPTP maps Phi_1 (identity) and Phi_2 (replacement channel onto rho_0) with
Phi_1(rho_0) = Phi_2(rho_0) and D(Phi_1(rho_perp), Phi_2(rho_perp)) = 1. Hence training on one initial state cannot bound
the error on any other state, however small the training error.
Empirical counterpart (Paper 2): R1 (single-state) CPTP-ME error on unseen states 0.0212 vs 0.0100 for R2 (multi-state);
simpler R1 models generalise better (non-identifiability makes the extra capacity unconstrained).

## Pi-3 Non-expansiveness / linear error accumulation (LEMMA; PROVEN; NOT DISCRIMINATING on dissipative tasks)
Statement. If exact and learned one-step maps are positive and trace preserving on the embedding space (history-buffer
updates are convex mixtures of CPTP maps, hence non-expansive in max-over-slots trace norm), the rollout error after T
steps is at most the sum of one-step defects; an unconstrained step with Lipschitz constant L > 1 admits L^T growth.
Check on Paper 2 (verify_TC_error_growth.json): error growth (t in (15,20] vs (5,10]) is 1.18 for CPTP-ME and <= 1 for
unconstrained autoregressive GRU / Banchi RNN; only the non-autoregressive direct map (AIQD) grows (x2-2.5).
Decision: keep as lemma; NOT a headline claim (dissipative contraction makes all autoregressive models stable here).

## Pi-4 Capacity of finite-memory CPTP embeddings (CANDIDATE THEOREM; constructive check running)
Question. What memory dimension d_M does a CPTP embedding need to approximate spin-boson reduced dynamics to accuracy
epsilon, and how does a learned embedding compare with physics-constructed ones?
Upper-bound construction: physical pseudomodes (positive Lorentzian decomposition of the thermal correlation function,
Tamascelli et al. 2018/2019; error control via correlation-function bounds of Mascherpa et al. PRL 2017, Liu & Lu,
Quantum 2025, Huang-Lin-Park-Zhu 2024) truncated at n Fock levels -> member of the class with d_M = n^M.
Obstruction (OBSERVED, provable): Drude-Lorentz has Im C(0+) = -lambda gamma, while any finite set of physical modes has
Im C(0) = 0; the 1/omega spectral tail requires unbounded mode frequencies, so constructive capacity converges slowly.
Result file: verify_TA_capacity.json / _summary.csv (6 held-out Paper 2 test sets, mean trace distance, dt = 0.1):
the learned amortized embedding (d_M = 2) is 5-30x more accurate than the best constructed embedding (up to M = 4
modes, d_M <= 81) on 5 of 6 sets; the constructed one wins only for the fast, high-temperature bath (gamma = 8,
beta = 0.1: 0.0040 vs 0.0055). Status: OBSERVED. Caveats (must bound any claim): greedy positive-mode fit, Fock cutoff
3-8, no optimisation of the constructed embedding against the dynamics; the comparison bounds simple constructive
embeddings, not the optimal CP embedding. Paper A2 must add a d_M sweep of learned models, larger cutoffs, and lower
bounds (memory-dimension witnesses) before any theorem-level claim.

## Pi-5 Symmetry (LEMMA, prior art credited) — Paper 3: covariant collision channels (3-dim affine family; Rudnicki 2026),
canonicalisation (Kaba et al. 2023); exact equivariance verified to 5.5e-15.

## Pi-6 Metric validity (PROVEN) — Paper 6: linearity-defect bound delta/2 and Choi-negativity bound, tight; red-team PASS.
