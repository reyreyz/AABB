# Recommended sparse twin rule: two-grid ρ at 2D m=64 and 3D m=16

  RS, RSd : v3 (k=2 from P_E, drop 0.02, row-sum)          AIR : v2 (k=1, drop 0.05, R = R_E)
  SA, UA, PW : v5 (k=4 from T, drop 0.05, multiplicative P Phi1 rescale)
vs E (as shipped) and E_best (min of E, E_ff, E_blk, E_blkfull), 2D m=64 and 3D m=16. Writes results_twogrid_sparse_rec.md

## 2D m=64: 174 pairs

| | better / tie / worse |
|---|---|
| sparse twin vs E | 138 / 35 / 1 |
| sparse twin vs E_best | 121 / 35 / 18 |

non-trivial wins (E_best ≥ 0.1 and ρ′ ≤ E_best/2): 73; median nnz/col 12.8; median ρ: E 0.335, E_best 0.142, sparse twin 0.042, exact twin 0.004

| family | problem | method | E | E_best | sparse E′ (nnz/col) | exact E′ |
|---|---|---|---|---|---|---|
| F2 jump | checker c1e+06 | AIR | 0.570 | 0.517 | 0.000 (5) | 0.000 |
| F4 transport | jump | UA | 0.217 | 0.217 | 0.000 (21) | 0.009 |
| F3 convdiff | recirc eps1e-04 | RS | 0.960 | 0.960 | 0.001 (3) | 0.000 |
| F3 convdiff | recirc eps1e-04 | RSd | 0.960 | 0.960 | 0.001 (3) | 0.000 |
| F2 jump | layers c1e+02 | AIR | 0.152 | 0.152 | 0.003 (5) | 0.000 |
| F2 jump | checker c1e+02 | AIR | 0.556 | 0.519 | 0.013 (5) | 0.000 |
| F1 aniso | eps1e-04 th0.79 | RS | 0.361 | 0.305 | 0.015 (12) | 0.000 |
| F1 aniso | eps1e-04 th0.39 | RSd | 0.972 | 0.926 | 0.049 (23) | 0.043 |
| F3 convdiff | recirc eps1e+00 | PW | 0.490 | 0.490 | 0.027 (16) | 0.007 |
| F3 convdiff | const eps1e+00 | PW | 0.483 | 0.483 | 0.027 (16) | 0.005 |
| F1 aniso | eps1e-04 th0.39 | RS | 0.904 | 0.840 | 0.048 (23) | 0.043 |
| F1 aniso | eps1e-04 th0.79 | RSd | 0.252 | 0.235 | 0.015 (12) | 0.000 |
| F3 convdiff | recirc eps1e-04 | PW | 0.405 | 0.405 | 0.027 (6) | 0.016 |
| F1 aniso | eps1e-02 th0.79 | RSd | 0.236 | 0.221 | 0.015 (12) | 0.000 |
| F1 aniso | eps1e+00 th0.00 | PW | 0.629 | 0.621 | 0.042 (16) | 0.008 |
| F1 aniso | eps1e-02 th0.00 | PW | 0.742 | 0.291 | 0.020 (7) | 0.004 |
| F1 aniso | eps1e-04 th0.39 | AIR | 0.569 | 0.553 | 0.040 (7) | 0.000 |
| F1 aniso | eps1e-02 th0.39 | AIR | 0.417 | 0.403 | 0.031 (7) | 0.000 |
| F5 heatflux | eps1e-03 | RSd | 0.864 | 0.791 | 0.068 (13) | 0.024 |
| F5 heatflux | eps1e-06 | RSd | 0.865 | 0.794 | 0.069 (13) | 0.025 |
| F3 convdiff | const eps1e+00 | UA | 0.673 | 0.669 | 0.087 (20) | 0.054 |
| F2 jump | lognormal c1e+02 | UA | 0.691 | 0.687 | 0.097 (20) | 0.014 |
| F2 jump | checker c1e+02 | UA | 0.951 | 0.946 | 0.137 (19) | 0.019 |
| F3 convdiff | recirc eps1e-02 | UA | 0.692 | 0.690 | 0.100 (21) | 0.077 |
| F3 convdiff | recirc eps1e+00 | UA | 0.681 | 0.679 | 0.101 (20) | 0.071 |
| F3 convdiff | recirc eps1e-04 | UA | 0.677 | 0.677 | 0.102 (19) | 0.132 |
| F2 jump | lognormal c1e+02 | PW | 0.654 | 0.645 | 0.104 (14) | 0.015 |
| F2 jump | layers c1e+06 | UA | 0.669 | 0.664 | 0.109 (20) | 0.024 |
| F2 jump | layers c1e+02 | UA | 0.677 | 0.672 | 0.111 (20) | 0.019 |
| F1 aniso | eps1e+00 th0.00 | UA | 0.637 | 0.636 | 0.108 (36) | 0.023 |
| F2 jump | lognormal c1e+06 | UA | 0.695 | 0.690 | 0.119 (21) | 0.011 |
| F1 aniso | eps1e-02 th0.39 | PW | 0.926 | 0.854 | 0.149 (15) | 0.020 |
| F7 graph | rgg | PW | 0.597 | 0.546 | 0.097 (14) | 0.002 |
| F3 convdiff | recirc eps1e-02 | PW | 0.539 | 0.535 | 0.095 (13) | 0.062 |
| F2 jump | checker c1e+02 | SA | 0.799 | 0.766 | 0.137 (19) | 0.019 |
| F5 heatflux | eps1e-03 | RS | 0.503 | 0.359 | 0.068 (13) | 0.024 |
| F5 heatflux | eps1e-06 | RS | 0.504 | 0.361 | 0.069 (13) | 0.025 |
| F1 aniso | eps1e-02 th0.39 | UA | 0.940 | 0.872 | 0.175 (30) | 0.079 |
| F2 jump | checker c1e+06 | UA | 1.000 | 1.000 | 0.204 (19) | 0.026 |
| F2 jump | checker c1e+06 | SA | 1.000 | 1.000 | 0.204 (19) | 0.026 |
| F1 aniso | eps1e-02 th0.39 | SA | 0.889 | 0.808 | 0.175 (30) | 0.079 |
| F7 graph | delaunay | RSd | 0.338 | 0.255 | 0.055 (21) | 0.013 |
| F7 graph | delaunay | RS | 0.335 | 0.252 | 0.056 (21) | 0.013 |
| F5 heatflux | eps1e-03 | PW | 0.872 | 0.779 | 0.188 (14) | 0.086 |
| F5 heatflux | eps1e-06 | PW | 0.874 | 0.781 | 0.189 (14) | 0.087 |
| F7 graph | rgg | RSd | 0.407 | 0.356 | 0.086 (24) | 0.024 |
| F1 aniso | eps1e-02 th0.39 | RSd | 0.950 | 0.892 | 0.226 (20) | 0.031 |
| F6 spacetime | diff cfl1 | UA | 0.375 | 0.310 | 0.082 (22) | 0.042 |
| F7 graph | delaunay | PW | 0.479 | 0.391 | 0.105 (14) | 0.003 |
| F3 convdiff | recirc eps1e-04 | SA | 0.365 | 0.365 | 0.102 (19) | 0.132 |
| F7 graph | rgg | RS | 0.339 | 0.288 | 0.080 (24) | 0.024 |
| F3 convdiff | const eps1e-02 | UA | 0.355 | 0.294 | 0.084 (22) | 0.060 |
| F1 aniso | eps1e-04 th0.39 | PW | 0.958 | 0.907 | 0.263 (16) | 0.025 |
| F1 aniso | eps1e-02 th0.79 | PW | 0.936 | 0.904 | 0.263 (14) | 0.011 |
| F1 aniso | eps1e+00 th0.00 | AIR | 0.723 | 0.723 | 0.213 (16) | 0.089 |
| F1 aniso | eps1e-02 th0.39 | RS | 0.821 | 0.732 | 0.226 (20) | 0.031 |
| F2 jump | lognormal c1e+06 | PW | 0.609 | 0.601 | 0.190 (13) | 0.019 |
| F1 aniso | eps1e-04 th0.39 | UA | 0.966 | 0.917 | 0.313 (30) | 0.102 |
| F5 heatflux | eps1e-03 | UA | 0.910 | 0.820 | 0.283 (37) | 0.233 |
| F5 heatflux | eps1e-06 | UA | 0.912 | 0.823 | 0.285 (37) | 0.235 |
| F1 aniso | eps1e-04 th0.39 | SA | 0.939 | 0.884 | 0.313 (30) | 0.102 |
| F1 aniso | eps1e-02 th0.79 | RS | 0.279 | 0.212 | 0.075 (10) | 0.000 |
| F1 aniso | eps1e-02 th0.00 | RSd | 0.982 | 0.395 | 0.149 (36) | 0.004 |
| F2 jump | layers c1e+06 | PW | 0.602 | 0.598 | 0.229 (13) | 0.011 |
| F2 jump | layers c1e+02 | PW | 0.595 | 0.590 | 0.232 (13) | 0.007 |
| F1 aniso | eps1e-04 th0.79 | PW | 0.962 | 0.939 | 0.378 (14) | 0.013 |
| F2 jump | checker c1e+06 | PW | 0.557 | 0.557 | 0.227 (13) | 0.007 |
| F5 heatflux | eps1e-03 | SA | 0.813 | 0.683 | 0.283 (37) | 0.233 |
| F5 heatflux | eps1e-06 | SA | 0.819 | 0.687 | 0.285 (37) | 0.235 |
| F2 jump | checker c1e+02 | PW | 0.553 | 0.552 | 0.230 (13) | 0.006 |
| F2 jump | layers c1e+06 | SA | 0.270 | 0.245 | 0.109 (20) | 0.024 |
| F1 aniso | eps1e-02 th0.00 | RS | 0.983 | 0.395 | 0.184 (36) | 0.004 |
| F2 jump | layers c1e+02 | SA | 0.254 | 0.227 | 0.111 (20) | 0.019 |

worse than E_best: F2 jump lognormal c1e+06 SA 0.119 vs 0.115; F7 graph delaunay AIR 0.077 vs 0.075; F7 graph delaunay SA 0.328 vs 0.277; F1 aniso eps1e+00 th0.00 SA 0.108 vs 0.073; F1 aniso eps1e-02 th0.00 SA 0.323 vs 0.119; F1 aniso eps1e-02 th0.00 UA 0.323 vs 0.150; F1 aniso eps1e-04 th0.00 RS 0.024 vs 0.004; F1 aniso eps1e-04 th0.00 RSd 0.023 vs 0.006; F1 aniso eps1e-04 th0.00 AIR 0.281 vs 0.085; F1 aniso eps1e-04 th0.00 SA 0.042 vs 0.004; F1 aniso eps1e-04 th0.00 UA 0.042 vs 0.004; F1 aniso eps1e-04 th0.00 PW 0.014 vs 0.004; F1 aniso eps1e-04 th0.79 AIR 0.151 vs 0.146; F3 convdiff const eps1e-02 SA 0.084 vs 0.045; F3 convdiff const eps1e-04 AIR 0.009 vs 0.000; F3 convdiff recirc eps1e-04 AIR 0.051 vs 0.022; F4 transport stagnation UA 0.004 vs 0.000; F6 spacetime diff cfl1 SA 0.082 vs 0.051

## 3D m=16: 66 pairs

| | better / tie / worse |
|---|---|
| sparse twin vs E | 64 / 2 / 0 |
| sparse twin vs E_best | 53 / 9 / 4 |

non-trivial wins (E_best ≥ 0.1 and ρ′ ≤ E_best/2): 31; median nnz/col 11.9; median ρ: E 0.433, E_best 0.192, sparse twin 0.043, exact twin 0.009

| family | problem | method | E | E_best | sparse E′ (nnz/col) | exact E′ |
|---|---|---|---|---|---|---|
| F8 3D | jump3d 1e4 | AIR | 0.156 | 0.156 | 0.000 (6) | 0.000 |
| F9 3D hard | convdiff3d recirc 1e-4 | RS | 0.588 | 0.588 | 0.002 (3) | 0.000 |
| F9 3D hard | convdiff3d recirc 1e-4 | RSd | 0.588 | 0.588 | 0.002 (3) | 0.000 |
| F9 3D hard | convdiff3d recirc 1e-4 | PW | 0.134 | 0.134 | 0.010 (6) | 0.013 |
| F8 3D | aniso3d z 1e-2 | PW | 0.432 | 0.430 | 0.046 (12) | 0.002 |
| F8 3D | aniso3d z 1e-4 | PW | 0.434 | 0.431 | 0.051 (12) | 0.002 |
| F9 3D hard | convdiff3d helical 1e-4 | UA | 0.107 | 0.107 | 0.014 (31) | 0.007 |
| F8 3D | helical3d 1e-6 | PW | 0.426 | 0.372 | 0.067 (12) | 0.001 |
| F9 3D hard | convdiff3d recirc 1e-4 | UA | 0.609 | 0.609 | 0.113 (25) | 0.152 |
| F8 3D | helical3d 1e-6 | UA | 0.678 | 0.530 | 0.104 (27) | 0.019 |
| F9 3D hard | convdiff3d recirc 1e-4 | SA | 0.556 | 0.556 | 0.113 (25) | 0.152 |
| F8 3D | jump3d 1e4 | UA | 0.999 | 0.999 | 0.236 (27) | 0.033 |
| F8 3D | jump3d 1e4 | SA | 0.996 | 0.996 | 0.236 (27) | 0.033 |
| F9 3D hard | aniso3d rot 1e-3 | RSd | 0.792 | 0.611 | 0.163 (31) | 0.047 |
| F8 3D | aniso3d z 1e-4 | UA | 0.854 | 0.850 | 0.231 (25) | 0.144 |
| F8 3D | aniso3d z 1e-2 | UA | 0.806 | 0.800 | 0.221 (24) | 0.138 |
| F9 3D hard | aniso3d rot 1e-5 | RSd | 0.797 | 0.617 | 0.170 (31) | 0.048 |
| F8 3D | aniso3d z 1e-4 | SA | 0.833 | 0.828 | 0.231 (25) | 0.144 |
| F8 3D | aniso3d z 1e-2 | SA | 0.762 | 0.755 | 0.221 (24) | 0.138 |
| F8 3D | poisson3d | PW | 0.332 | 0.323 | 0.101 (13) | 0.017 |
| F8 3D | poisson3d | UA | 0.440 | 0.420 | 0.132 (29) | 0.021 |
| F9 3D hard | aniso3d rot 1e-5 | AIR | 0.222 | 0.111 | 0.039 (8) | 0.011 |
| F9 3D hard | aniso3d rot 1e-3 | AIR | 0.221 | 0.107 | 0.039 (8) | 0.011 |
| F9 3D hard | aniso3d rot 1e-3 | PW | 0.726 | 0.536 | 0.205 (19) | 0.064 |
| F8 3D | jump3d 1e4 | PW | 0.595 | 0.594 | 0.246 (11) | 0.013 |
| F9 3D hard | aniso3d rot 1e-5 | PW | 0.728 | 0.539 | 0.226 (19) | 0.065 |
| F9 3D hard | aniso3d rot 1e-3 | RS | 0.579 | 0.407 | 0.174 (31) | 0.047 |
| F9 3D hard | aniso3d rot 1e-5 | RS | 0.589 | 0.418 | 0.182 (31) | 0.048 |
| F8 3D | helical3d 1e-6 | SA | 0.496 | 0.229 | 0.104 (27) | 0.019 |
| F9 3D hard | heatflux3d fe 1e-6 | RS | 0.860 | 0.820 | 0.378 (35) | 0.086 |
| F9 3D hard | heatflux3d fe 1e-6 | PW | 0.797 | 0.724 | 0.335 (18) | 0.034 |

worse than E_best: F9 3D hard convdiff3d helical 1e-4 AIR 0.012 vs 0.005; F9 3D hard convdiff3d recirc 1e-4 AIR 0.026 vs 0.009; F9 3D hard heatflux3d fe 1e-6 AIR 0.080 vs 0.069; F9 3D hard heatflux3d fe 1e-6 SA 0.785 vs 0.774
