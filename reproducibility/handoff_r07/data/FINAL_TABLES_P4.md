# Paper 4 final tables (all HEOM-verified at depth 6; fidelity = average X-gate fidelity)

heom_calls = single-trajectory HEOM propagations used to obtain the pulse (surrogate methods: their 880 training trajectories; ES/CMA: gate evaluations x 4 inputs; GRAPE: objective evaluations x 16 bath points x 2 (forward+adjoint-equivalent) x 4 inputs at depth 4).


## held-out (25 theta, seed 12345)

| method | mean_F | worst_F | worst_sd | n_seeds | heom_calls |
|---|---|---|---|---|---|
| GRAPE-HEOM-robust | 0.9223 | 0.8667 | 0.004834 | 3 | 1.715e+04 |
| CPTP-ME-robust | 0.9217 | 0.8652 | 0.003111 | 3 | 880 |
| CPTP-ME-nominal | 0.9169 | 0.8596 | 0.003136 | 3 | 880 |
| CMA-10x-budget | 0.8802 | 0.8204 | 0.01093 | 2 | 5952 |
| GRU-robust | 0.8799 | 0.814 | 0.02844 | 3 | 880 |
| Markov-robust | 0.8608 | 0.78 | nan | 1 | 0 |
| ES-same-budget | 0.8479 | 0.757 | 0.01084 | 3 | 592 |
| Closed-system | 0.8338 | 0.7129 | nan | 1 | 0 |
| Best-of-data | 0.8302 | 0.7741 | nan | 1 | 880 |
| ES-10x-budget | 0.8288 | 0.738 | nan | 1 | 5952 |
| CMA-same-budget | 0.8122 | 0.7454 | 0.02191 | 3 | 576 |

Paired bootstrap over theta (10,000 resamples): infidelity(comparator) - infidelity(CPTP-ME-robust); > 0 favours CPTP-ME-robust; Holm within set.

| comparator | infid_comparator | infid_CPTP | diff | ci_lo | ci_hi | rel_to_comparator | p | p_holm |
|---|---|---|---|---|---|---|---|---|
| Best-of-data | 0.1698 | 0.07826 | 0.09153 | 0.08625 | 0.09743 | 0.5391 | 0.0001 | 0.001 |
| CMA-10x-budget | 0.1198 | 0.07826 | 0.04157 | 0.03761 | 0.04598 | 0.3469 | 0.0001 | 0.001 |
| CMA-same-budget | 0.1878 | 0.07826 | 0.1096 | 0.1024 | 0.1175 | 0.5833 | 0.0001 | 0.001 |
| CPTP-ME-nominal | 0.08312 | 0.07826 | 0.004867 | 0.004091 | 0.0057 | 0.05855 | 0.0001 | 0.001 |
| Closed-system | 0.1662 | 0.07826 | 0.0879 | 0.07064 | 0.1074 | 0.529 | 0.0001 | 0.001 |
| ES-10x-budget | 0.1712 | 0.07826 | 0.09297 | 0.08054 | 0.1068 | 0.543 | 0.0001 | 0.001 |
| ES-same-budget | 0.1521 | 0.07826 | 0.07388 | 0.06165 | 0.08746 | 0.4856 | 0.0001 | 0.001 |
| GRAPE-HEOM-robust | 0.07773 | 0.07826 | -0.0005303 | -0.0008408 | -0.0001748 | -0.006823 | 0.0042 | 0.0042 |
| GRU-robust | 0.1201 | 0.07826 | 0.04182 | 0.035 | 0.04946 | 0.3483 | 0.0001 | 0.001 |
| Markov-robust | 0.1392 | 0.07826 | 0.0609 | 0.0498 | 0.07308 | 0.4376 | 0.0001 | 0.001 |

## fresh draw (25 theta, seed 777)

| method | mean_F | worst_F | worst_sd | n_seeds | heom_calls |
|---|---|---|---|---|---|
| GRAPE-HEOM-robust | 0.929 | 0.8644 | 0.004677 | 3 | 1.715e+04 |
| CPTP-ME-robust | 0.929 | 0.8629 | 0.003032 | 3 | 880 |
| CPTP-ME-nominal | 0.9236 | 0.8574 | 0.003097 | 3 | 880 |
| CMA-10x-budget | 0.8827 | 0.8226 | 0.01201 | 2 | 5952 |
| GRU-robust | 0.8787 | 0.8058 | 0.03689 | 3 | 880 |
| Markov-robust | 0.8542 | 0.7712 | nan | 1 | 0 |
| ES-same-budget | 0.8396 | 0.7487 | 0.009921 | 3 | 592 |
| Best-of-data | 0.8303 | 0.7691 | nan | 1 | 880 |
| ES-10x-budget | 0.8201 | 0.7307 | nan | 1 | 5952 |
| Closed-system | 0.819 | 0.7021 | nan | 1 | 0 |
| CMA-same-budget | 0.8096 | 0.7398 | 0.01514 | 3 | 576 |

Paired bootstrap over theta (10,000 resamples): infidelity(comparator) - infidelity(CPTP-ME-robust); > 0 favours CPTP-ME-robust; Holm within set.

| comparator | infid_comparator | infid_CPTP | diff | ci_lo | ci_hi | rel_to_comparator | p | p_holm |
|---|---|---|---|---|---|---|---|---|
| Best-of-data | 0.1697 | 0.07103 | 0.09871 | 0.09166 | 0.1059 | 0.5815 | 0.0001 | 0.001 |
| CMA-10x-budget | 0.1173 | 0.07103 | 0.04632 | 0.04084 | 0.05193 | 0.3947 | 0.0001 | 0.001 |
| CMA-same-budget | 0.1904 | 0.07103 | 0.1194 | 0.1099 | 0.129 | 0.627 | 0.0001 | 0.001 |
| CPTP-ME-nominal | 0.07643 | 0.07103 | 0.005398 | 0.004361 | 0.006467 | 0.07063 | 0.0001 | 0.001 |
| Closed-system | 0.181 | 0.07103 | 0.1099 | 0.08641 | 0.1334 | 0.6075 | 0.0001 | 0.001 |
| ES-10x-budget | 0.1799 | 0.07103 | 0.1089 | 0.09197 | 0.1258 | 0.6052 | 0.0001 | 0.001 |
| ES-same-budget | 0.1604 | 0.07103 | 0.08933 | 0.07264 | 0.1061 | 0.557 | 0.0001 | 0.001 |
| GRAPE-HEOM-robust | 0.07101 | 0.07103 | -2.296e-05 | -0.000383 | 0.0003515 | -0.0003233 | 0.904 | 0.904 |
| GRU-robust | 0.1213 | 0.07103 | 0.05022 | 0.04072 | 0.05984 | 0.4142 | 0.0001 | 0.001 |
| Markov-robust | 0.1458 | 0.07103 | 0.07481 | 0.05976 | 0.0897 | 0.513 | 0.0001 | 0.001 |

## Surrogate-reality gap at the optimised pulse (held-out)

| method | mean_gap | ci_lo | ci_hi | mean_abs_gap | max_Fhat |
|---|---|---|---|---|---|
| CPTP-ME-nominal | -0.003551 | -0.008739 | 0.001209 | 0.01065 | 0.9511 |
| CPTP-ME-robust | -0.005386 | -0.01036 | -0.0006315 | 0.01084 | 0.9496 |
| GRU-robust | 0.09389 | 0.09112 | 0.09661 | 0.09389 | 1.032 |
| Markov-robust | -0.04119 | -0.05307 | -0.03102 | 0.04119 | 0.9137 |
| |G| GRU - |G| CPTP | 0.0833 | 0.07942 | 0.08702 | 0.0001 | nan |

## Surrogate accuracy on 40 held-out random pulses

| model | seed | test_td | test_F_abs_err | max_bloch_norm | invalid_frac |
|---|---|---|---|---|---|
| CPTP-ME | 0 | 0.01015 | 0.00326 | 1 | 0 |
| CPTP-ME | 1 | 0.006793 | 0.002246 | 1 | 0 |
| CPTP-ME | 2 | 0.009186 | 0.003098 | 1 | 0 |
| GRU | 0 | 0.03658 | 0.01105 | 1.103 | 0.06311 |
| GRU | 1 | 0.03814 | 0.01506 | 1.134 | 0.06387 |
| GRU | 2 | 0.03578 | 0.01236 | 1.102 | 0.06265 |

## GRAPE-HEOM runs (depth-4 generator, L-BFGS, 2 restarts)

| seed | cvar_grid | total_s | restarts |
|---|---|---|---|
| 0 | 0.8801 | 1182 | [(0.8703, 75), (0.8801, 63)] |
| 1 | 0.8703 | 1120 | [(0.8703, 75), (0.8447, 56)] |
| 2 | 0.8703 | 1161 | [(0.8703, 75), (0.8581, 58)] |

## GRAPE implementation check

```
{
 "depth": 4,
 "max_abs_diff_vs_qutip_same_depth": 9.95924627654593e-06,
 "max_abs_diff_vs_depth6": 4.2502088678099464e-05,
 "n_ado_dim": 280,
 "rk4_substeps": 38,
 "F_mine": 0.4692121940592994,
 "F_qutip_depth6": 0.4692014993469907
}
```