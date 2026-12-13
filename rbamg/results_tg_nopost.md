# Two-grid: effect of removing the post-smoothing

## 2D, m = 32 (20 pairs)

### flowed method

| variant | median rho | rho >= 1 | median W/cycle | median W/digit |
|---|---|---|---|---|
| full | 0.079 | 0 | 6.18 | 5.2 |
| nopost | 0.177 | 3 | 4.20 | 6.0 |
| nopre | 0.138 | 0 | 4.63 | 4.8 |
| allpre | 0.079 | 0 | 6.18 | 5.2 |

no post-smoothing vs full: rho ratio log(rho_nopost)/log(rho_full) median 0.75 (1 = same per cycle, 0.5 = half the digits);
W/digit nopost better by >10%: 7, within 10%: 9, worse by >10%: 1, nopost diverges/stalls where full converges: 3
check: max |rho_allpre - rho_full| = 1.9e-15 ; symmetric non-AIR pairs max |rho_nopost - rho_nopre| = 6.9e-14

| method | median rho full | median rho nopost | median W/digit full | median W/digit nopost |
|---|---|---|---|---|
| RS | 0.073 | 0.131 | 6.1 | 5.9 |
| RSd | 0.055 | 0.113 | 5.6 | 5.7 |
| AIR | 0.035 | 1.000 | 3.8 | inf |
| SA | 0.107 | 0.180 | 6.4 | 5.6 |
| UA | 0.107 | 0.180 | 6.4 | 5.6 |
| PW | 0.041 | 0.116 | 4.4 | 4.5 |

### pyamg as shipped

| variant | median rho | rho >= 1 | median W/cycle | median W/digit |
|---|---|---|---|---|
| full | 0.618 | 0 | 5.72 | 27.4 |
| nopost | 0.894 | 3 | 3.72 | 74.1 |
| nopre | 0.690 | 0 | 3.73 | 23.2 |
| allpre | 0.618 | 0 | 5.72 | 27.4 |

no post-smoothing vs full: rho ratio log(rho_nopost)/log(rho_full) median 0.63 (1 = same per cycle, 0.5 = half the digits);
W/digit nopost better by >10%: 5, within 10%: 5, worse by >10%: 7, nopost diverges/stalls where full converges: 3
check: max |rho_allpre - rho_full| = 9.4e-04 ; symmetric non-AIR pairs max |rho_nopost - rho_nopre| = 1.3e-03

| method | median rho full | median rho nopost | median W/digit full | median W/digit nopost |
|---|---|---|---|---|
| RS | 0.500 | 0.573 | 28.9 | 26.8 |
| RSd | 0.554 | 0.601 | 65.9 | 66.4 |
| AIR | 0.187 | 1.000 | 6.3 | inf |
| SA | 0.820 | 0.882 | 66.5 | 68.2 |
| UA | 0.878 | 0.924 | 94.8 | 97.3 |
| PW | 0.693 | 0.769 | 34.4 | 30.4 |

