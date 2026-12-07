# Twins as optimizations of a conventional two-grid method (fixed P, R = P^T, M); twin_optimizes.py

### Poisson (n = 961, n_c = 481, k = 2, omega = 0.67)

| method | ‖E‖₂ | ‖E^6‖₂ | factor ‖E^6‖^(1/6) | cost/cycle (nnz A) | rel. cost | work per digit (nnz A) |
|---|---|---|---|---|---|---|
| conventional M (P, R=P^T, Jacobi) | 0.157 | 2.66e-06 | 0.118 | 8.7 | 1.00 | 9.3 |
| twin, Q0 (Z = 0)  [rho(K)=0.333] | 0.151 | 2.1e-06 | 0.113 | 13.6 | 1.56 | 14.3 |
| twin, sparse LS Z (d1)  [rho(K)=0.333] | 0.151 | 2.1e-06 | 0.113 | 13.6 | 1.56 | 14.3 |
| twin, sparse LS Z (d2)  [rho(K)=0.333] | 0.153 | 2.31e-06 | 0.115 | 42.4 | 4.89 | 45.1 |
| twin, canonical (dense Z)  [rho(K)=0.333] | 0.151 | 2.1e-06 | 0.113 | 13.6 | 1.56 | 14.3 |

### Poisson (n = 961, n_c = 481, k = 1, omega = 0.67)

| method | ‖E‖₂ | ‖E^6‖₂ | factor ‖E^6‖^(1/6) | cost/cycle (nnz A) | rel. cost | work per digit (nnz A) |
|---|---|---|---|---|---|---|
| conventional M (P, R=P^T, Jacobi) | 0.466 | 0.00174 | 0.347 | 7.5 | 1.00 | 16.2 |
| twin, Q0 (Z = 0)  [rho(K)=0.333] | 0.461 | 0.00172 | 0.346 | 11.0 | 1.47 | 23.8 |
| twin, sparse LS Z (d1)  [rho(K)=0.333] | 0.461 | 0.00172 | 0.346 | 11.0 | 1.47 | 23.8 |
| twin, sparse LS Z (d2)  [rho(K)=0.333] | 0.465 | 0.0018 | 0.349 | 23.5 | 3.16 | 51.4 |
| twin, canonical (dense Z)  [rho(K)=0.333] | 0.461 | 0.00172 | 0.346 | 11.0 | 1.47 | 23.8 |

### upwind stagnation (Example 1 type), eps = 1e-3 (n = 961, n_c = 514, k = 2, omega = 0.80)

| method | ‖E‖₂ | ‖E^6‖₂ | factor ‖E^6‖^(1/6) | cost/cycle (nnz A) | rel. cost | work per digit (nnz A) |
|---|---|---|---|---|---|---|
| conventional M (P, R=P^T, Jacobi) | 1.39 | 0.224 | 0.779 | 7.9 | 1.00 | 72.8 |
| twin, Q0 (Z = 0)  [rho(K)=0.279] | 1.11 | 0.000369 | 0.268 | 16.8 | 2.13 | 29.4 |
| twin, sparse LS Z (d1)  [rho(K)=0.311] | 1.15 | 0.000305 | 0.259 | 19.2 | 2.43 | 32.7 |
| twin, sparse LS Z (d2)  [rho(K)=0.328] | 1 | 0.000205 | 0.243 | 29.7 | 3.76 | 48.3 |
| twin, canonical (dense Z)  [rho(K)=0.574] | 1.02 | 0.006 | 0.426 | 244.8 | 31.03 | 661.1 |

### centered constant flow, Pe 1.5 (n = 961, n_c = 481, k = 2, omega = 0.80)

| method | ‖E‖₂ | ‖E^6‖₂ | factor ‖E^6‖^(1/6) | cost/cycle (nnz A) | rel. cost | work per digit (nnz A) |
|---|---|---|---|---|---|---|
| conventional M (P, R=P^T, Jacobi) | 0.727 | 0.0045 | 0.406 | 8.5 | 1.00 | 21.6 |
| twin, Q0 (Z = 0)  [rho(K)=0.251] | 0.584 | 0.00307 | 0.381 | 20.8 | 2.45 | 49.5 |
| twin, sparse LS Z (d1)  [rho(K)=0.251] | 0.584 | 0.00307 | 0.381 | 20.8 | 2.45 | 49.5 |
| twin, sparse LS Z (d2)  [rho(K)=0.510] | 0.617 | 0.00235 | 0.365 | 38.1 | 4.50 | 86.9 |
| twin, canonical (dense Z)  [rho(K)=0.574] | 0.673 | 0.00269 | 0.373 | 366.6 | 43.32 | 855.9 |

### anisotropic diffusion 0.01 (grid aligned) (n = 961, n_c = 465, k = 2, omega = 0.67)

| method | ‖E‖₂ | ‖E^6‖₂ | factor ‖E^6‖^(1/6) | cost/cycle (nnz A) | rel. cost | work per digit (nnz A) |
|---|---|---|---|---|---|---|
| conventional M (P, R=P^T, Jacobi) | 0.158 | 2.89e-06 | 0.119 | 6.9 | 1.00 | 7.5 |
| twin, Q0 (Z = 0)  [rho(K)=0.340] | 0.139 | 2.38e-06 | 0.116 | 11.1 | 1.60 | 11.9 |
| twin, sparse LS Z (d1)  [rho(K)=0.340] | 0.139 | 2.38e-06 | 0.116 | 11.1 | 1.60 | 11.9 |
| twin, sparse LS Z (d2)  [rho(K)=0.340] | 0.139 | 2.4e-06 | 0.116 | 18.5 | 2.66 | 19.7 |
| twin, canonical (dense Z)  [rho(K)=0.340] | 0.139 | 2.38e-06 | 0.116 | 367.0 | 52.82 | 391.5 |
