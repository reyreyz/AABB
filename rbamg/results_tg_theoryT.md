# Two-grid smoothing ladder, m = 32

## symmetric (aniso, jump), RS, RSd, SA, UA, PW (55 pairs)

| cycle | median rho | rho >= 0.5 | median W/cycle | median W/digit | W/digit vs pyamg: better / worse |
|---|---|---|---|---|---|
| pyamg as shipped (baseline P, R, T) | 0.693 | 37 | 5.74 | 34.4 | 0 / 0 |
| flowed P, R + T | 0.288 | 12 | 6.72 | 12.5 | 36 / 7 |
| flowed P, R + T + pointwise Q-sweeps (theory) | 0.165 | 10 | 8.15 | 11.1 | 46 / 1 |
| flowed P, R, method layout, pointwise | 0.261 | 12 | 6.15 | 11.5 | 46 / 2 |
| method as used (line-block) | 0.091 | 0 | 6.15 | 6.4 | 54 / 0 |

## symmetric (aniso, jump), AIR (11 pairs)

| cycle | median rho | rho >= 0.5 | median W/cycle | median W/digit | W/digit vs pyamg: better / worse |
|---|---|---|---|---|---|
| pyamg as shipped (baseline P, R, T) | 0.334 | 2 | 4.11 | 9.7 | 0 / 0 |
| flowed P, R + T | 0.078 | 0 | 4.68 | 4.2 | 8 / 2 |
| flowed P, R + T + pointwise Q-sweeps (theory) | 0.018 | 0 | 5.79 | 3.7 | 11 / 0 |
| flowed P, R, method layout, pointwise | 0.040 | 0 | 4.79 | 3.4 | 11 / 0 |
| method as used (line-block) | 0.032 | 0 | 4.79 | 3.3 | 11 / 0 |

## nonsymmetric (convdiff, transport, heatflux), RS, RSd, SA, UA, PW (12 pairs)

| cycle | median rho | rho >= 0.5 | median W/cycle | median W/digit | W/digit vs pyamg: better / worse |
|---|---|---|---|---|---|
| pyamg as shipped (baseline P, R, T) | 0.045 | 1 | 6.22 | 5.1 | 0 / 0 |
| flowed P, R + T | 0.065 | 0 | 7.35 | 6.4 | 2 / 4 |
| flowed P, R + T + pointwise Q-sweeps (theory) | 0.015 | 0 | 8.95 | 3.9 | 8 / 2 |
| flowed P, R, method layout, pointwise | 0.030 | 0 | 6.95 | 4.0 | 8 / 2 |
| method as used (line-block) | 0.014 | 0 | 6.96 | 3.1 | 8 / 2 |

## nonsymmetric (convdiff, transport, heatflux), AIR (3 pairs)

| cycle | median rho | rho >= 0.5 | median W/cycle | median W/digit | W/digit vs pyamg: better / worse |
|---|---|---|---|---|---|
| pyamg as shipped (baseline P, R, T) | 0.005 | 0 | 4.06 | 1.6 | 0 / 0 |
| flowed P, R + T | 0.005 | 0 | 4.33 | 1.6 | 0 / 0 |
| flowed P, R + T + pointwise Q-sweeps (theory) | 0.000 | 0 | 5.43 | 1.4 | 1 / 2 |
| flowed P, R, method layout, pointwise | 0.002 | 0 | 4.52 | 1.7 | 1 / 0 |
| method as used (line-block) | 0.000 | 0 | 4.52 | 0.3 | 1 / 0 |

