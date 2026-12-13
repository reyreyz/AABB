# Two-grid, m = 32: flowed transfers with pyamg's pre/post smoothing

## symmetric (aniso, jump), RS, RSd, SA, UA, PW (55 pairs)

| cycle | median rho | rho >= 0.5 | median W/cycle | median W/digit |
|---|---|---|---|---|
| ours as used (line-block GS on A and Q) | 0.091 | 0 | 6.15 | 6.4 |
| ours as used, no post | 0.177 | 2 | 4.42 | 6.6 |
| flowed P,R + pyamg smoothing | 0.288 | 12 | 6.72 | 12.5 |
| flowed P,R + pyamg smoothing, no post | 0.484 | 27 | 4.72 | 15.3 |
| pyamg as shipped | 0.693 | 37 | 5.74 | 34.4 |

pyamg smoothing vs ours (W/digit, per pair): median ratio 1.71, ours better by >10% on 55, pyamg smoothing better on 0;
flowed P,R + pyamg smoothing vs pyamg as shipped: median ratio 0.55, better on 36, worse on 7

## symmetric (aniso, jump), AIR (11 pairs)

| cycle | median rho | rho >= 0.5 | median W/cycle | median W/digit |
|---|---|---|---|---|
| ours as used (line-block GS on A and Q) | 0.032 | 0 | 4.79 | 3.3 |
| ours as used, no post | 1.000 | 11 | 3.14 | inf |
| flowed P,R + pyamg smoothing | 0.078 | 0 | 4.68 | 4.2 |
| flowed P,R + pyamg smoothing, no post | 1.000 | 11 | 3.14 | inf |
| pyamg as shipped | 0.334 | 2 | 4.11 | 9.7 |

pyamg smoothing vs ours (W/digit, per pair): median ratio 1.29, ours better by >10% on 7, pyamg smoothing better on 0;
flowed P,R + pyamg smoothing vs pyamg as shipped: median ratio 0.67, better on 8, worse on 2

## nonsymmetric (convdiff, transport, heatflux), RS, RSd, SA, UA, PW (55 pairs)

| cycle | median rho | rho >= 0.5 | median W/cycle | median W/digit |
|---|---|---|---|---|
| ours as used (line-block GS on A and Q) | 0.004 | 0 | 7.10 | 3.4 |
| ours as used, no post | 0.062 | 0 | 5.36 | 5.4 |
| flowed P,R + pyamg smoothing | 0.062 | 4 | 7.53 | 6.9 |
| flowed P,R + pyamg smoothing, no post | 0.199 | 6 | 5.53 | 8.4 |
| pyamg as shipped | 0.063 | 14 | 6.00 | 5.2 |

pyamg smoothing vs ours (W/digit, per pair): median ratio 1.55, ours better by >10% on 44, pyamg smoothing better on 3;
flowed P,R + pyamg smoothing vs pyamg as shipped: median ratio 0.95, better on 26, worse on 17

## nonsymmetric (convdiff, transport, heatflux), AIR (11 pairs)

| cycle | median rho | rho >= 0.5 | median W/cycle | median W/digit |
|---|---|---|---|---|
| ours as used (line-block GS on A and Q) | 0.000 | 0 | 4.52 | 0.3 |
| ours as used, no post | 1.000 | 11 | 2.87 | inf |
| flowed P,R + pyamg smoothing | 0.007 | 2 | 4.33 | 1.9 |
| flowed P,R + pyamg smoothing, no post | 1.000 | 11 | 2.87 | inf |
| pyamg as shipped | 0.007 | 2 | 4.06 | 1.8 |

pyamg smoothing vs ours (W/digit, per pair): median ratio 0.99, ours better by >10% on 5, pyamg smoothing better on 0;
flowed P,R + pyamg smoothing vs pyamg as shipped: median ratio 1.04, better on 1, worse on 2

