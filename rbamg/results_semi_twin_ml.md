# Example 2 multilevel: semi-Markovian S (Alg. 7.2) vs its Markovian twin on the same hierarchy

Config C2 (L=3, tauR=0.01, split_theta=0.3, tau=1e-2, omega=0.9, k0=2, k1=4, refine=0, nref=2); residual 1e-8.
Twin: k F-Jacobi sweeps -> R r -> coarse -> x_C += e, x_F += S_k e (no full sweeps, history or shift). semi_twin_ml.py.

| flow | m | n | method | levels | factor | cycles | WU/cycle | WU total | op.cx | time |
|---|---|---|---|---|---|---|---|---|---|---|
| const | 127 | 16129 | S | 12 | 0.01 | 4 | 180 | 722 | 7.95 | 0.1s |
| const | 127 | 16129 | twin | 12 | 0.01 | 4 | 76 | 305 | 7.95 | 0.1s |
| shear | 127 | 16129 | S | 12 | 0.00999 | 5 | 147 | 736 | 6.44 | 0.1s |
| shear | 127 | 16129 | twin | 12 | 0.00999 | 5 | 65 | 324 | 6.44 | 0.0s |
| const | 255 | 65025 | S | 14 | 0.0106 | 5 | 190 | 949 | 8.29 | 0.7s |
| const | 255 | 65025 | twin | 14 | 0.0107 | 5 | 80 | 398 | 8.29 | 0.3s |
| shear | 255 | 65025 | S | 14 | 0.0113 | 5 | 154 | 771 | 6.71 | 0.6s |
| shear | 255 | 65025 | twin | 14 | 0.0111 | 5 | 67 | 337 | 6.71 | 0.3s |
| const | 511 | 261121 | S | 16 | 0.0146 | 5 | 195 | 976 | 8.47 | 2.6s |
| const | 511 | 261121 | twin | 16 | 0.0162 | 5 | 81 | 407 | 8.47 | 1.0s |
| shear | 511 | 261121 | S | 15 | 0.0173 | 5 | 160 | 799 | 6.87 | 2.3s |
| shear | 511 | 261121 | twin | 15 | 0.0222 | 5 | 70 | 350 | 6.87 | 1.0s |
| const | 1023 | 1046529 | S | 16 | 0.0362 | 6 | 198 | 1188 | 8.57 | 13.8s |
| const | 1023 | 1046529 | twin | 16 | 0.0488 | 6 | 83 | 495 | 8.57 | 5.3s |
| shear | 1023 | 1046529 | S | 16 | 0.0526 | 7 | 161 | 1126 | 6.92 | 11.8s |
| shear | 1023 | 1046529 | twin | 16 | 0.0747 | 7 | 70 | 492 | 6.92 | 5.2s |

Two-grid (m=31, both flows, omega/k = 0.9/2 and 0.7/4): rho(exact S) = rho(Alg 7.2 form) = rho(twin) = (1-omega)^k; ||E_twin - E_Q0|| ~ 1e-14.
