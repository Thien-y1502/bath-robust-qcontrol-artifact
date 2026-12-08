# Paper 4 results

Data: {'sha256': '11e6cc729a5ec467587f328c3f9843583ef8cdb9a3e5ea9a66710c7db58b42c1', 'seconds': 97.35610461235046, 'heom_runs': 880, 'heom_seconds': 343.3581418991089, 'counts': {'train': 150, 'val': 30, 'test': 40}}

## HEOM-verified gate fidelity over 25 held-out theta (seed-averaged)

| method | mean_F | worst_F | worst_F_sd | cvar_F | max_Fhat | n_seeds | heom_runs | wall_s |
|---|---|---|---|---|---|---|---|---|
| CPTP-ME-robust | 0.9217 | 0.8652 | 0.003111 | 0.8808 | 0.9496 | 3 | 880 | 1021 |
| CPTP-ME-nominal | 0.9169 | 0.8596 | 0.003136 | 0.8747 | 0.9511 | 3 | 880 | 806 |
| GRU-robust | 0.8799 | 0.814 | 0.02844 | 0.8292 | 1.032 | 3 | 880 | 431 |
| Markov-robust | 0.8608 | 0.78 | nan | 0.8021 | 0.9137 | 1 | 0 | 13.88 |
| ES-same-budget | 0.8479 | 0.757 | 0.01084 | 0.783 | nan | 3 | 592 | 60.05 |
| Closed-system | 0.8338 | 0.7129 | nan | 0.7519 | nan | 1 | 0 | 0 |
| Best-of-data | 0.8302 | 0.7741 | nan | 0.7869 | nan | 1 | 880 | 0 |
| ES-10x-budget | 0.8288 | 0.738 | nan | 0.7645 | nan | 1 | 5952 | 668 |

## Per seed

| method | seed | mean_F | worst_F | cvar_F | mean_Fhat | max_Fhat |
|---|---|---|---|---|---|---|
| Best-of-data | 0 | 0.8302 | 0.7741 | 0.7869 | nan | nan |
| CPTP-ME-nominal | 0 | 0.9175 | 0.8612 | 0.8761 | 0.9116 | 0.945 |
| CPTP-ME-nominal | 1 | 0.9146 | 0.856 | 0.8711 | 0.9103 | 0.9511 |
| CPTP-ME-nominal | 2 | 0.9185 | 0.8616 | 0.8769 | 0.9181 | 0.951 |
| CPTP-ME-robust | 0 | 0.9209 | 0.8649 | 0.8803 | 0.9136 | 0.9439 |
| CPTP-ME-robust | 1 | 0.9196 | 0.8622 | 0.8778 | 0.9138 | 0.9493 |
| CPTP-ME-robust | 2 | 0.9248 | 0.8684 | 0.8844 | 0.9217 | 0.9496 |
| Closed-system | 0 | 0.8338 | 0.7129 | 0.7519 | nan | nan |
| ES-10x-budget | 0 | 0.8288 | 0.738 | 0.7645 | nan | nan |
| ES-same-budget | 0 | 0.8569 | 0.7694 | 0.7938 | nan | nan |
| ES-same-budget | 1 | 0.8452 | 0.752 | 0.779 | nan | nan |
| ES-same-budget | 2 | 0.8415 | 0.7496 | 0.7762 | nan | nan |
| GRU-robust | 0 | 0.9043 | 0.8465 | 0.8613 | 0.9903 | 1.032 |
| GRU-robust | 1 | 0.8684 | 0.7937 | 0.8116 | 0.9762 | 1.011 |
| GRU-robust | 2 | 0.867 | 0.8018 | 0.8147 | 0.9549 | 1.004 |
| Markov-robust | 0 | 0.8608 | 0.78 | 0.8021 | 0.8196 | 0.9137 |

## Surrogate training

| model | lr | val | train_s | n_params |
|---|---|---|---|---|
| CPTP-ME | 0.003 | 0.009988 | 658.1 | 1.51e+05 |
| GRU | 0.003 | 0.03704 | 263.7 | 7.028e+04 |

## Surrogate accuracy on held-out random pulses

| model | seed | test_td | test_F_abs_err | max_bloch_norm | invalid_frac |
|---|---|---|---|---|---|
| CPTP-ME | 1 | 0.008709 | 0.002868 | 1 | 0 |
| GRU | 1 | 0.03683 | 0.01283 | 1.113 | 0.06321 |

## Paired bootstrap over held-out theta: infidelity(comparator) - infidelity(CPTP-ME-robust) (>0 favours CPTP-ME-robust; Holm)

| comparator | ours_infid | comp_infid | diff | ci_lo | ci_hi | rel | p | p_holm |
|---|---|---|---|---|---|---|---|---|
| Best-of-data | 0.07826 | 0.1698 | 0.09153 | 0.08625 | 0.09743 | 0.5391 | 0.0001 | 0.0007 |
| CPTP-ME-nominal | 0.07826 | 0.08312 | 0.004867 | 0.004091 | 0.0057 | 0.05855 | 0.0001 | 0.0007 |
| Closed-system | 0.07826 | 0.1662 | 0.0879 | 0.07064 | 0.1074 | 0.529 | 0.0001 | 0.0007 |
| ES-10x-budget | 0.07826 | 0.1712 | 0.09297 | 0.08054 | 0.1068 | 0.543 | 0.0001 | 0.0007 |
| ES-same-budget | 0.07826 | 0.1521 | 0.07388 | 0.06165 | 0.08746 | 0.4856 | 0.0001 | 0.0007 |
| GRU-robust | 0.07826 | 0.1201 | 0.04182 | 0.035 | 0.04946 | 0.3483 | 0.0001 | 0.0007 |
| Markov-robust | 0.07826 | 0.1392 | 0.0609 | 0.0498 | 0.07308 | 0.4376 | 0.0001 | 0.0007 |

## Surrogate-reality gap G = F_hat - F at the optimised pulse (last row: paired |G| difference, mean_abs_gap column holds p)

| method | mean_gap | ci_lo | ci_hi | mean_abs_gap | max_Fhat |
|---|---|---|---|---|---|
| CPTP-ME-nominal | -0.003551 | -0.008739 | 0.001209 | 0.01065 | 0.9511 |
| CPTP-ME-robust | -0.005386 | -0.01036 | -0.0006315 | 0.01084 | 0.9496 |
| GRU-robust | 0.09389 | 0.09112 | 0.09661 | 0.09389 | 1.032 |
| Markov-robust | -0.04119 | -0.05307 | -0.03102 | 0.04119 | 0.9137 |
| |G| GRU - |G| CPTP | 0.0833 | 0.07942 | 0.08702 | 0.0001 | nan |