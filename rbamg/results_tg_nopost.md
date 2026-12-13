# Two-grid: effect of removing the post-smoothing

## 2D symmetric (aniso, jump), m = 32 (66 pairs)

### flowed method

| variant | median rho | rho >= 1 | median W/cycle | median W/digit |
|---|---|---|---|---|
| full | 0.050 | 0 | 6.05 | 5.1 |
| nopost | 0.207 | 11 | 4.37 | 7.4 |
| nopre | 0.132 | 0 | 4.49 | 4.6 |
| allpre | 0.050 | 0 | 6.05 | 5.1 |

no post-smoothing vs full: rho ratio log(rho_nopost)/log(rho_full) median 0.76 (1 = same per cycle, 0.5 = half the digits);
W/digit nopost better by >10%: 28, within 10%: 21, worse by >10%: 6, nopost diverges/stalls where full converges: 11
check: max |rho_allpre - rho_full| = 7.4e-11 ; symmetric non-AIR pairs max |rho_nopost - rho_nopre| = 3.2e-11

| method | median rho full | median rho nopost | median W/digit full | median W/digit nopost |
|---|---|---|---|---|
| RS | 0.018 | 0.048 | 3.5 | 3.7 |
| RSd | 0.013 | 0.042 | 3.5 | 3.6 |
| AIR | 0.032 | 1.000 | 3.3 | inf |
| SA | 0.153 | 0.248 | 7.4 | 7.4 |
| UA | 0.153 | 0.248 | 7.4 | 7.4 |
| PW | 0.161 | 0.263 | 8.0 | 7.6 |

### pyamg as shipped

| variant | median rho | rho >= 1 | median W/cycle | median W/digit |
|---|---|---|---|---|
| full | 0.591 | 0 | 5.72 | 24.8 |
| nopost | 0.894 | 11 | 3.72 | 74.1 |
| nopre | 0.653 | 0 | 3.74 | 19.9 |
| allpre | 0.591 | 0 | 5.72 | 24.8 |

no post-smoothing vs full: rho ratio log(rho_nopost)/log(rho_full) median 0.63 (1 = same per cycle, 0.5 = half the digits);
W/digit nopost better by >10%: 18, within 10%: 13, worse by >10%: 24, nopost diverges/stalls where full converges: 11
check: max |rho_allpre - rho_full| = 2.7e-03 ; symmetric non-AIR pairs max |rho_nopost - rho_nopre| = 4.2e-03

| method | median rho full | median rho nopost | median W/digit full | median W/digit nopost |
|---|---|---|---|---|
| RS | 0.162 | 0.278 | 8.0 | 7.9 |
| RSd | 0.215 | 0.274 | 9.1 | 7.3 |
| AIR | 0.334 | 1.000 | 9.7 | inf |
| SA | 0.774 | 0.812 | 56.5 | 47.4 |
| UA | 0.912 | 0.946 | 133.0 | 139.3 |
| PW | 0.700 | 0.771 | 35.2 | 30.6 |

## 2D nonsymmetric (convdiff, transport, heatflux), m = 32 (66 pairs)

### flowed method

| variant | median rho | rho >= 1 | median W/cycle | median W/digit |
|---|---|---|---|---|
| full | 0.001 | 0 | 6.92 | 1.7 |
| nopost | 0.146 | 11 | 4.90 | 7.1 |
| nopre | 0.025 | 0 | 5.00 | 3.4 |
| allpre | 0.001 | 0 | 6.92 | 1.8 |

no post-smoothing vs full: rho ratio log(rho_nopost)/log(rho_full) median 0.55 (1 = same per cycle, 0.5 = half the digits);
W/digit nopost better by >10%: 13, within 10%: 4, worse by >10%: 38, nopost diverges/stalls where full converges: 11
check: max |rho_allpre - rho_full| = 1.6e-05 ; symmetric non-AIR pairs max |rho_nopost - rho_nopre| = 0.0e+00

| method | median rho full | median rho nopost | median W/digit full | median W/digit nopost |
|---|---|---|---|---|
| RS | 0.000 | 0.000 | 0.6 | 0.8 |
| RSd | 0.000 | 0.000 | 0.6 | 0.8 |
| AIR | 0.000 | 1.000 | 0.3 | inf |
| SA | 0.089 | 0.242 | 7.5 | 9.5 |
| UA | 0.089 | 0.242 | 7.5 | 9.5 |
| PW | 0.027 | 0.120 | 5.3 | 6.7 |

### pyamg as shipped

| variant | median rho | rho >= 1 | median W/cycle | median W/digit |
|---|---|---|---|---|
| full | 0.045 | 0 | 5.85 | 5.1 |
| nopost | 0.357 | 11 | 3.85 | 9.6 |
| nopre | 0.199 | 0 | 4.03 | 6.9 |
| allpre | 0.045 | 0 | 5.85 | 5.1 |

no post-smoothing vs full: rho ratio log(rho_nopost)/log(rho_full) median 0.56 (1 = same per cycle, 0.5 = half the digits);
W/digit nopost better by >10%: 12, within 10%: 11, worse by >10%: 32, nopost diverges/stalls where full converges: 11
check: max |rho_allpre - rho_full| = 6.5e-04 ; symmetric non-AIR pairs max |rho_nopost - rho_nopre| = 0.0e+00

| method | median rho full | median rho nopost | median W/digit full | median W/digit nopost |
|---|---|---|---|---|
| RS | 0.035 | 0.199 | 4.7 | 6.9 |
| RSd | 0.035 | 0.199 | 4.7 | 6.9 |
| AIR | 0.007 | 1.000 | 1.8 | inf |
| SA | 0.141 | 0.339 | 7.4 | 9.1 |
| UA | 0.541 | 0.638 | 21.1 | 18.6 |
| PW | 0.318 | 0.339 | 11.7 | 8.1 |

