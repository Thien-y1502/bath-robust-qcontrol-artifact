# Paper 4 — result forensics (frozen run QIN-P4-v2 + DEV1), 2026-10-25

Source of truth: results/run/ (report.md, verification.csv, stats_paired.csv, gap.csv, surrogate_test.csv, state.json,
cma_pulses.json, cma_stats.csv, verification_with_cma.csv, confirm_fresh_stats.csv). Data sha 11e6cc72 (880 HEOM runs).
Compute: local CPU, 4 workers (pipeline ~45 min incl. 10x ES; CMA-ES DEV1 ~30 min; confirmation ~3 min).
Ledgers: contract v2, iteration log (AM1, DEV1), claim ledger, data audit PASS.

## RQ by RQ
| RQ | Verdict | Evidence (25 held-out theta; fresh draw in brackets) |
|---|---|---|
| RQ1 robust CPTP vs challengers | SUPPORTED (C1) | mean F 0.922 [0.929], worst 0.865 [0.863]; infidelity -35% vs 10x-budget CMA-ES (0.880 [0.883]), -58% vs equal-budget CMA-ES, -44% vs Markov robust, -54% vs best-of-data, -53% vs closed-system; Holm p < 0.001 |
| RQ2 exploitation gap | SUPPORTED (C2) | GRU predicts F up to 1.032, gap +0.094; CPTP gap -0.005 (mean abs 0.011) |
| RQ3 robust vs nominal | SUPPORTED, modest (C3) | infidelity -5.9% [-7.1%], worst 0.865 vs 0.860 |
| RQ4 cost | PARTIALLY SUPPORTED (C4) | 880 vs 5,952 HEOM trajectories for a better pulse; wall-clock not favourable on single-qubit HEOM |

## Adversarial findings
1. The frozen (1+4)-ES reference was weak (worse with 10x budget); replaced as the strong challenger by CMA-ES
   (DEV1). The claim survives against CMA-ES with 10x budget and is confirmed on a fresh bath draw.
2. The CMA-ES objective used the 4 box corners (same as the frozen ES); a 16-point objective at even larger budget was
   not tested. The claim is therefore bounded to "at up to 6.8x the HEOM budget of the surrogate pipeline".
3. Robustness gain over nominal is small because the bath box is narrow; the value of the robust objective is not a
   headline.
4. Single-qubit HEOM is cheap; the practical value claim must be phrased in HEOM calls and transfer to expensive
   solvers is untested.
5. No certified worst-case bound over the continuous box (verification set only).

## Verdict
CONDITIONALLY_READY for writing. Bounded central claim: "Optimising through a control-conditioned completely positive
surrogate yields bath-robust pulses whose HEOM-verified fidelity exceeds HEOM-in-the-loop CMA-ES at 6.8x the HEOM
budget, while an unconstrained surrogate of the same data is exploited to infeasible fidelities."
Assessed strength: fairly strong for a methods paper (PRApplied / npj QI / Quantum level); single-qubit scope stated.
