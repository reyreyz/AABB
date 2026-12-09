# Two-grid E vs E′: statistics

sparse E′ = recommended fixed rule (RS/RSd v3, SA/UA/PW v5, AIR v7 in 2D / v2 in 3D). Tie band |Δρ| ≤ 2e-3.

## 2D m=64 (174 pairs)

| | exact E′ | sparse E′ |
|---|---|---|
| vs E: better / tie / worse | 140 / 34 / 0 | 139 / 34 / 1 |
| vs E_best: better / tie / worse | 132 / 41 / 1 | 125 / 35 / 14 |
| median ρ (E 0.335, E_best 0.142) | 0.004 | 0.037 |
| hard pairs (E_best ≥ 0.1): n | 94 | 94 |
| hard: halved (ρ′ ≤ E_best/2) | 91 | 78 |
| hard: ÷10 | 61 | 20 |
| hard: geometric-mean factor ρ(E_best)/ρ′ | 29.6 | 5.3 |
| median nnz/col P | — | 12.8 |

work-normalised, ρ_E ≥ 0.2 (95 pairs): sparse E′ more digits per unit work on 95; speed-up median 4.5×, min 1.11×, max 44253.0×

per method (sparse E′): better/tie/worse vs E_best, median ρ E_best → ρ′

- RS   23 / 5 / 1,  0.022 → 0.000
- RSd  23 / 5 / 1,  0.022 → 0.000
- AIR  15 / 13 / 1,  0.022 → 0.004
- SA   19 / 3 / 7,  0.119 → 0.108
- UA   22 / 4 / 3,  0.669 → 0.108
- PW   23 / 5 / 1,  0.535 → 0.097

## 3D m=16 (66 pairs)

| | exact E′ | sparse E′ |
|---|---|---|
| vs E: better / tie / worse | 64 / 2 / 0 | 64 / 2 / 0 |
| vs E_best: better / tie / worse | 57 / 9 / 0 | 53 / 9 / 4 |
| median ρ (E 0.433, E_best 0.192) | 0.009 | 0.043 |
| hard pairs (E_best ≥ 0.1): n | 39 | 39 |
| hard: halved (ρ′ ≤ E_best/2) | 35 | 31 |
| hard: ÷10 | 18 | 4 |
| hard: geometric-mean factor ρ(E_best)/ρ′ | 16.4 | 4.3 |
| median nnz/col P | — | 11.9 |

work-normalised, ρ_E ≥ 0.2 (39 pairs): sparse E′ more digits per unit work on 39; speed-up median 3.3×, min 1.61×, max 1167.5×

per method (sparse E′): better/tie/worse vs E_best, median ρ E_best → ρ′

- RS   10 / 1 / 0,  0.020 → 0.001
- RSd  10 / 1 / 0,  0.020 → 0.001
- AIR  5 / 3 / 3,  0.011 → 0.007
- SA   8 / 2 / 1,  0.552 → 0.221
- UA   10 / 1 / 0,  0.581 → 0.221
- PW   10 / 1 / 0,  0.430 → 0.067
