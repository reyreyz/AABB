# Two-grid E vs E′: statistics

sparse E′ = recommended fixed rule (RS/RSd v3, SA/UA/PW v5, AIR v9). Strict counting: we lose whenever the baseline ρ is smaller; tie = identical ρ.

## 2D, n=64² (174 pairs)

| | exact E′ | sparse E′ |
|---|---|---|
| vs E: better / tie / worse | 160 / 2 / 12 | 163 / 2 / 9 |
| vs E_best: better / tie / worse | 146 / 5 / 23 | 141 / 5 / 28 |
| median ρ (E 0.335, E_best 0.144) | 0.004 | 0.035 |
| hard pairs (E_best ≥ 0.1): n | 94 | 94 |
| hard: halved (ρ′ ≤ E_best/2) | 91 | 78 |
| hard: ÷10 | 61 | 20 |
| hard: geometric-mean factor ρ(E_best)/ρ′ | 29.8 | 5.9 |
| median nnz/col P | — | 12.8 |

work-normalised, ρ_E ≥ 0.2 (95 pairs): sparse E′ more digits per unit work on 95; speed-up median 4.7×, min 1.11×, max 44253.0×

measured cycles to 1e-8 (zero initial guess), sparse E′ vs E_best (best measured variant): fewer on 128, equal on 27, more on 19 (16 of these by 1–2); median saving where fewer 5 (non-converged E_best counted at 1000); E_best not converged in 1000 cycles on 2, sparse E′ on 0

per method (sparse E′): better/tie/worse vs E_best, median ρ E_best → ρ′

- RS   26 / 1 / 2,  0.022 → 0.000
- RSd  26 / 1 / 2,  0.022 → 0.000
- AIR  20 / 2 / 7,  0.022 → 0.000
- SA   21 / 0 / 8,  0.138 → 0.108
- UA   24 / 0 / 5,  0.669 → 0.108
- PW   24 / 1 / 4,  0.535 → 0.097

## 3D, n=16³ (66 pairs)

| | exact E′ | sparse E′ |
|---|---|---|
| vs E: better / tie / worse | 65 / 0 / 1 | 65 / 0 / 1 |
| vs E_best: better / tie / worse | 63 / 0 / 3 | 56 / 0 / 10 |
| median ρ (E 0.433, E_best 0.192) | 0.009 | 0.037 |
| hard pairs (E_best ≥ 0.1): n | 39 | 39 |
| hard: halved (ρ′ ≤ E_best/2) | 35 | 31 |
| hard: ÷10 | 18 | 4 |
| hard: geometric-mean factor ρ(E_best)/ρ′ | 16.4 | 4.4 |
| median nnz/col P | — | 11.9 |

work-normalised, ρ_E ≥ 0.2 (39 pairs): sparse E′ more digits per unit work on 39; speed-up median 3.3×, min 1.61×, max 1167.5×

measured cycles to 1e-8 (zero initial guess), sparse E′ vs E_best (best measured variant): fewer on 53, equal on 10, more on 3 (3 of these by 1–2); median saving where fewer 5 (non-converged E_best counted at 1000); E_best not converged in 1000 cycles on 2, sparse E′ on 0

per method (sparse E′): better/tie/worse vs E_best, median ρ E_best → ρ′

- RS   10 / 0 / 1,  0.020 → 0.001
- RSd  10 / 0 / 1,  0.020 → 0.001
- AIR  7 / 0 / 4,  0.011 → 0.005
- SA   9 / 0 / 2,  0.552 → 0.221
- UA   10 / 0 / 1,  0.581 → 0.221
- PW   10 / 0 / 1,  0.430 → 0.067
