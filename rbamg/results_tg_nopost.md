# Two-grid: effect of removing the post-smoothing

## 2D, m = 32 (56 pairs)

### flowed method

| variant | median rho | rho >= 1 | median W/cycle | median W/digit |
|---|---|---|---|---|
| full | 0.050 | 0 | 6.04 | 5.1 |
| nopost | 0.180 | 9 | 4.26 | 7.5 |
| nopre | 0.132 | 0 | 4.42 | 4.6 |
| allpre | 0.050 | 0 | 6.04 | 5.1 |

no post-smoothing vs full: rho ratio log(rho_nopost)/log(rho_full) median 0.76 (1 = same per cycle, 0.5 = half the digits);
W/digit nopost better by >10%: 25, within 10%: 16, worse by >10%: 6, nopost diverges/stalls where full converges: 9
check: max |rho_allpre - rho_full| = 7.4e-11 ; symmetric non-AIR pairs max |rho_nopost - rho_nopre| = 3.2e-11

| method | median rho full | median rho nopost | median W/digit full | median W/digit nopost |
|---|---|---|---|---|
| RS | 0.023 | 0.069 | 3.8 | 3.9 |
| RSd | 0.017 | 0.048 | 3.5 | 3.7 |
| AIR | 0.034 | 1.000 | 3.4 | inf |
| SA | 0.191 | 0.291 | 9.4 | 7.7 |
| UA | 0.191 | 0.291 | 9.4 | 7.7 |
| PW | 0.155 | 0.233 | 8.0 | 6.9 |

### pyamg as shipped

| variant | median rho | rho >= 1 | median W/cycle | median W/digit |
|---|---|---|---|---|
| full | 0.660 | 0 | 5.72 | 31.3 |
| nopost | 0.921 | 9 | 3.72 | 98.6 |
| nopre | 0.764 | 0 | 3.74 | 30.6 |
| allpre | 0.660 | 0 | 5.72 | 31.3 |

no post-smoothing vs full: rho ratio log(rho_nopost)/log(rho_full) median 0.63 (1 = same per cycle, 0.5 = half the digits);
W/digit nopost better by >10%: 15, within 10%: 13, worse by >10%: 19, nopost diverges/stalls where full converges: 9
check: max |rho_allpre - rho_full| = 1.2e-03 ; symmetric non-AIR pairs max |rho_nopost - rho_nopre| = 4.2e-03

| method | median rho full | median rho nopost | median W/digit full | median W/digit nopost |
|---|---|---|---|---|
| RS | 0.284 | 0.358 | 11.1 | 9.1 |
| RSd | 0.228 | 0.284 | 9.4 | 7.5 |
| AIR | 0.438 | 1.000 | 11.2 | inf |
| SA | 0.820 | 0.882 | 66.5 | 68.2 |
| UA | 0.915 | 0.952 | 138.6 | 156.7 |
| PW | 0.706 | 0.772 | 36.1 | 30.8 |

