# Hard pairs (rho_E >= 0.2), 2D m=64 / 3D m=16: 134 pairs

Hard-problem table at the largest sizes (2D m=64, 3D m=16): pairs with rho_E >= 0.2.
columns: rho_E | rho_E_best | rho_E' (exact limit transfers, final rules) | rho_E' sparse (k-step flow, drop .05) [nnz/col P' / E's P]
| family | problem | method | ρ_E | ρ_E_best | ρ_E′ exact | ρ_E′ sparse (nnz/col vs E) |
|---|---|---|---|---|---|---|
| F1 aniso | eps1e+00 th0.00 | AIR | 0.72 | 0.72 | **0.089** | 0.213 (16 vs 4) |
| F1 aniso | eps1e+00 th0.00 | UA | 0.64 | 0.64 | **0.023** | 0.103 (35 vs 8) |
| F1 aniso | eps1e+00 th0.00 | PW | 0.63 | 0.62 | **0.008** | 0.040 (16 vs 4) |
| F1 aniso | eps1e-02 th0.00 | RS | 0.98 | 0.40 | **0.004** | 0.414 (18 vs 9) |
| F1 aniso | eps1e-02 th0.00 | RSd | 0.98 | 0.40 | **0.004** | 0.142 (18 vs 9) |
| F1 aniso | eps1e-02 th0.00 | SA | 0.94 | 0.12 | **0.004** | 0.299 (31 vs 23) |
| F1 aniso | eps1e-02 th0.00 | UA | 0.94 | 0.15 | **0.004** | 0.299 (31 vs 8) |
| F1 aniso | eps1e-02 th0.00 | PW | 0.74 | 0.29 | **0.004** | 0.020 (7 vs 4) |
| F1 aniso | eps1e-02 th0.39 | RS | 0.82 | 0.73 | **0.031** | 0.217 (12 vs 7) |
| F1 aniso | eps1e-02 th0.39 | RSd | 0.95 | 0.89 | **0.031** | 0.226 (12 vs 7) |
| F1 aniso | eps1e-02 th0.39 | AIR | 0.42 | 0.40 | **0.000** | 0.031 (7 vs 2) |
| F1 aniso | eps1e-02 th0.39 | SA | 0.89 | 0.81 | **0.079** | 0.184 (30 vs 23) |
| F1 aniso | eps1e-02 th0.39 | UA | 0.94 | 0.87 | **0.079** | 0.184 (30 vs 8) |
| F1 aniso | eps1e-02 th0.39 | PW | 0.93 | 0.85 | **0.020** | 0.155 (15 vs 4) |
| F1 aniso | eps1e-02 th0.79 | RS | 0.28 | 0.21 | **0.000** | 0.084 (9 vs 7) |
| F1 aniso | eps1e-02 th0.79 | RSd | 0.24 | 0.22 | **0.000** | 0.081 (9 vs 7) |
| F1 aniso | eps1e-02 th0.79 | AIR | 0.45 | 0.14 | **0.014** | 0.101 (9 vs 3) |
| F1 aniso | eps1e-02 th0.79 | SA | 0.57 | 0.52 | **0.116** | 0.481 (31 vs 23) |
| F1 aniso | eps1e-02 th0.79 | UA | 0.96 | 0.93 | **0.116** | 0.481 (31 vs 8) |
| F1 aniso | eps1e-02 th0.79 | PW | 0.94 | 0.90 | **0.011** | 0.263 (14 vs 4) |
| F1 aniso | eps1e-04 th0.00 | RS | 0.99 | 0.00 | **0.004** | 0.047 (9 vs 9) |
| F1 aniso | eps1e-04 th0.00 | RSd | 0.99 | 0.01 | **0.004** | 0.023 (9 vs 9) |
| F1 aniso | eps1e-04 th0.00 | AIR | 0.52 | 0.09 | **0.026** | 0.281 (6 vs 2) |
| F1 aniso | eps1e-04 th0.00 | SA | 0.99 | 0.00 | **0.004** | 0.041 (16 vs 23) |
| F1 aniso | eps1e-04 th0.00 | UA | 0.99 | 0.00 | **0.004** | 0.041 (16 vs 8) |
| F1 aniso | eps1e-04 th0.00 | PW | 0.74 | 0.00 | **0.004** | 0.014 (7 vs 4) |
| F1 aniso | eps1e-04 th0.39 | RS | 0.90 | 0.84 | **0.043** | 0.392 (12 vs 7) |
| F1 aniso | eps1e-04 th0.39 | RSd | 0.97 | 0.93 | **0.043** | 0.404 (12 vs 7) |
| F1 aniso | eps1e-04 th0.39 | AIR | 0.57 | 0.55 | **0.000** | 0.040 (7 vs 2) |
| F1 aniso | eps1e-04 th0.39 | SA | 0.94 | 0.88 | **0.102** | 0.360 (30 vs 23) |
| F1 aniso | eps1e-04 th0.39 | UA | 0.97 | 0.92 | **0.102** | 0.360 (30 vs 8) |
| F1 aniso | eps1e-04 th0.39 | PW | 0.96 | 0.91 | **0.025** | 0.265 (16 vs 4) |
| F1 aniso | eps1e-04 th0.79 | RS | 0.36 | 0.31 | **0.000** | 0.156 (9 vs 7) |
| F1 aniso | eps1e-04 th0.79 | RSd | 0.25 | 0.24 | **0.000** | 0.151 (9 vs 7) |
| F1 aniso | eps1e-04 th0.79 | AIR | 0.46 | 0.15 | **0.015** | 0.151 (9 vs 3) |
| F1 aniso | eps1e-04 th0.79 | SA | 0.72 | 0.68 | **0.140** | 0.611 (31 vs 23) |
| F1 aniso | eps1e-04 th0.79 | UA | 0.97 | 0.95 | **0.140** | 0.611 (31 vs 8) |
| F1 aniso | eps1e-04 th0.79 | PW | 0.96 | 0.94 | **0.013** | 0.378 (14 vs 4) |
| F2 jump | checker c1e+02 | AIR | 0.56 | 0.52 | **0.000** | 0.013 (5 vs 2) |
| F2 jump | checker c1e+02 | SA | 0.80 | 0.77 | **0.019** | 0.175 (20 vs 14) |
| F2 jump | checker c1e+02 | UA | 0.95 | 0.95 | **0.019** | 0.175 (20 vs 6) |
| F2 jump | checker c1e+02 | PW | 0.55 | 0.55 | **0.006** | 0.233 (12 vs 4) |
| F2 jump | checker c1e+06 | AIR | 0.57 | 0.52 | **0.000** | 0.000 (5 vs 2) |
| F2 jump | checker c1e+06 | SA | 1.00 | 1.00 | **0.026** | 0.983 (20 vs 14) |
| F2 jump | checker c1e+06 | UA | 1.00 | 1.00 | **0.026** | 0.983 (20 vs 6) |
| F2 jump | checker c1e+06 | PW | 0.56 | 0.56 | **0.007** | 0.230 (12 vs 4) |
| F2 jump | layers c1e+02 | SA | 0.25 | 0.23 | **0.019** | 0.126 (20 vs 14) |
| F2 jump | layers c1e+02 | UA | 0.68 | 0.67 | **0.019** | 0.126 (20 vs 6) |
| F2 jump | layers c1e+02 | PW | 0.60 | 0.59 | **0.007** | 0.221 (13 vs 4) |
| F2 jump | layers c1e+06 | SA | 0.27 | 0.25 | **0.024** | 0.210 (20 vs 14) |
| F2 jump | layers c1e+06 | UA | 0.67 | 0.66 | **0.024** | 0.210 (20 vs 6) |
| F2 jump | layers c1e+06 | PW | 0.60 | 0.60 | **0.011** | 0.276 (13 vs 4) |
| F2 jump | lognormal c1e+02 | UA | 0.69 | 0.69 | **0.014** | 0.097 (20 vs 6) |
| F2 jump | lognormal c1e+02 | PW | 0.65 | 0.64 | **0.015** | 0.098 (14 vs 4) |
| F2 jump | lognormal c1e+06 | UA | 0.70 | 0.69 | **0.011** | 0.103 (21 vs 6) |
| F2 jump | lognormal c1e+06 | PW | 0.61 | 0.60 | **0.019** | 0.717 (14 vs 4) |
| F7 graph | rgg | RS | 0.34 | 0.29 | **0.024** | 0.056 (16 vs 9) |
| F7 graph | rgg | RSd | 0.41 | 0.36 | **0.024** | 0.060 (17 vs 9) |
| F7 graph | rgg | AIR | 0.33 | 0.25 | **0.163** | 0.153 (12 vs 4) |
| F7 graph | rgg | SA | 0.62 | 0.50 | **0.238** | 0.438 (30 vs 22) |
| F7 graph | rgg | UA | 0.72 | 0.64 | **0.238** | 0.438 (30 vs 11) |
| F7 graph | rgg | PW | 0.60 | 0.55 | **0.002** | 0.089 (14 vs 4) |
| F7 graph | delaunay | RS | 0.33 | 0.25 | **0.013** | 0.062 (15 vs 8) |
| F7 graph | delaunay | RSd | 0.34 | 0.26 | **0.013** | 0.063 (15 vs 8) |
| F7 graph | delaunay | AIR | 0.21 | 0.07 | **0.034** | 0.077 (9 vs 3) |
| F7 graph | delaunay | SA | 0.40 | 0.28 | **0.118** | 0.312 (38 vs 25) |
| F7 graph | delaunay | UA | 0.61 | 0.52 | **0.118** | 0.312 (38 vs 10) |
| F7 graph | delaunay | PW | 0.48 | 0.39 | **0.003** | 0.086 (14 vs 4) |
| F3 convdiff | const eps1e+00 | UA | 0.67 | 0.67 | **0.054** | 0.080 (19 vs 6) |
| F3 convdiff | const eps1e+00 | PW | 0.48 | 0.48 | **0.005** | 0.070 (16 vs 4) |
| F3 convdiff | const eps1e-02 | UA | 0.36 | 0.29 | **0.060** | 0.071 (21 vs 6) |
| F3 convdiff | const eps1e-02 | PW | 0.35 | 0.31 | **0.135** | 0.189 (13 vs 4) |
| F3 convdiff | recirc eps1e+00 | UA | 0.68 | 0.68 | **0.071** | 0.101 (20 vs 6) |
| F3 convdiff | recirc eps1e+00 | PW | 0.49 | 0.49 | **0.007** | 0.026 (16 vs 4) |
| F3 convdiff | recirc eps1e-02 | UA | 0.69 | 0.69 | **0.077** | 0.095 (21 vs 6) |
| F3 convdiff | recirc eps1e-02 | PW | 0.54 | 0.54 | **0.062** | 0.088 (13 vs 4) |
| F3 convdiff | recirc eps1e-04 | RS | 0.96 | 0.96 | **0.000** | 0.002 (3 vs 3) |
| F3 convdiff | recirc eps1e-04 | RSd | 0.96 | 0.96 | **0.000** | 0.002 (3 vs 3) |
| F3 convdiff | recirc eps1e-04 | SA | 0.37 | 0.37 | **0.132** | 0.112 (17 vs 14) |
| F3 convdiff | recirc eps1e-04 | UA | 0.68 | 0.68 | **0.132** | 0.112 (17 vs 6) |
| F3 convdiff | recirc eps1e-04 | PW | 0.41 | 0.41 | **0.016** | 0.027 (6 vs 3) |
| F4 transport | jump | UA | 0.22 | 0.22 | **0.009** | 0.000 (17 vs 6) |
| F5 heatflux | eps1e-03 | RS | 0.50 | 0.36 | **0.024** | 0.079 (8 vs 5) |
| F5 heatflux | eps1e-03 | RSd | 0.86 | 0.79 | **0.024** | 0.071 (8 vs 5) |
| F5 heatflux | eps1e-03 | AIR | 0.72 | 0.18 | **0.029** | 0.108 (5 vs 2) |
| F5 heatflux | eps1e-03 | SA | 0.81 | 0.68 | **0.233** | 0.266 (37 vs 23) |
| F5 heatflux | eps1e-03 | UA | 0.91 | 0.82 | **0.233** | 0.266 (37 vs 8) |
| F5 heatflux | eps1e-03 | PW | 0.87 | 0.78 | **0.086** | 0.217 (14 vs 4) |
| F5 heatflux | eps1e-06 | RS | 0.50 | 0.36 | **0.025** | 0.080 (8 vs 5) |
| F5 heatflux | eps1e-06 | RSd | 0.87 | 0.79 | **0.025** | 0.072 (8 vs 5) |
| F5 heatflux | eps1e-06 | AIR | 0.72 | 0.17 | **0.028** | 0.109 (5 vs 2) |
| F5 heatflux | eps1e-06 | SA | 0.82 | 0.69 | **0.235** | 0.267 (37 vs 23) |
| F5 heatflux | eps1e-06 | UA | 0.91 | 0.82 | **0.235** | 0.267 (37 vs 8) |
| F5 heatflux | eps1e-06 | PW | 0.87 | 0.78 | **0.087** | 0.218 (14 vs 4) |
| F6 spacetime | diff cfl1 | UA | 0.37 | 0.31 | **0.042** | 0.062 (21 vs 6) |
| F8 3D | aniso3d z 1e-2 | SA | 0.76 | 0.75 | **0.138** | 0.416 (25 vs 27) |
| F8 3D | aniso3d z 1e-2 | UA | 0.81 | 0.80 | **0.138** | 0.416 (25 vs 8) |
| F8 3D | aniso3d z 1e-2 | PW | 0.43 | 0.43 | **0.002** | 0.046 (12 vs 4) |
| F8 3D | aniso3d z 1e-4 | SA | 0.83 | 0.83 | **0.144** | 0.494 (25 vs 27) |
| F8 3D | aniso3d z 1e-4 | UA | 0.85 | 0.85 | **0.144** | 0.494 (25 vs 8) |
| F8 3D | aniso3d z 1e-4 | PW | 0.43 | 0.43 | **0.002** | 0.047 (12 vs 4) |
| F8 3D | aniso3d yz 1e-3 | SA | 0.85 | 0.00 | **0.000** | 0.000 (9 vs 27) |
| F8 3D | aniso3d yz 1e-3 | UA | 0.85 | 0.00 | **0.000** | 0.000 (9 vs 8) |
| F8 3D | aniso3d yz 1e-3 | PW | 0.65 | 0.00 | **0.000** | 0.000 (6 vs 4) |
| F8 3D | jump3d 1e4 | SA | 1.00 | 1.00 | **0.033** | 0.862 (28 vs 27) |
| F8 3D | jump3d 1e4 | UA | 1.00 | 1.00 | **0.033** | 0.862 (28 vs 8) |
| F8 3D | jump3d 1e4 | PW | 0.60 | 0.59 | **0.013** | 0.316 (13 vs 4) |
| F8 3D | helical3d 1e-6 | SA | 0.50 | 0.23 | **0.019** | 0.115 (29 vs 27) |
| F8 3D | helical3d 1e-6 | UA | 0.68 | 0.53 | **0.019** | 0.115 (29 vs 8) |
| F8 3D | helical3d 1e-6 | PW | 0.43 | 0.37 | **0.001** | 0.067 (12 vs 4) |
| F8 3D | poisson3d | UA | 0.44 | 0.42 | **0.021** | 0.126 (30 vs 8) |
| F8 3D | poisson3d | PW | 0.33 | 0.32 | **0.017** | 0.116 (12 vs 4) |
| F9 3D hard | aniso3d rot 1e-3 | RS | 0.58 | 0.41 | **0.047** | 0.241 (14 vs 12) |
| F9 3D hard | aniso3d rot 1e-3 | RSd | 0.79 | 0.61 | **0.047** | 0.410 (14 vs 12) |
| F9 3D hard | aniso3d rot 1e-3 | AIR | 0.22 | 0.11 | **0.011** | 0.039 (8 vs 2) |
| F9 3D hard | aniso3d rot 1e-3 | SA | 0.73 | 0.54 | **0.284** | 0.464 (59 vs 81) |
| F9 3D hard | aniso3d rot 1e-3 | UA | 0.76 | 0.57 | **0.284** | 0.464 (59 vs 19) |
| F9 3D hard | aniso3d rot 1e-3 | PW | 0.73 | 0.54 | **0.064** | 0.198 (19 vs 4) |
| F9 3D hard | aniso3d rot 1e-5 | RS | 0.59 | 0.42 | **0.048** | 0.249 (14 vs 12) |
| F9 3D hard | aniso3d rot 1e-5 | RSd | 0.80 | 0.62 | **0.048** | 0.419 (14 vs 12) |
| F9 3D hard | aniso3d rot 1e-5 | AIR | 0.22 | 0.11 | **0.011** | 0.039 (8 vs 2) |
| F9 3D hard | aniso3d rot 1e-5 | SA | 0.73 | 0.55 | **0.290** | 0.473 (59 vs 81) |
| F9 3D hard | aniso3d rot 1e-5 | UA | 0.77 | 0.58 | **0.290** | 0.473 (59 vs 19) |
| F9 3D hard | aniso3d rot 1e-5 | PW | 0.73 | 0.54 | **0.065** | 0.218 (19 vs 4) |
| F9 3D hard | convdiff3d recirc 1e-4 | RS | 0.59 | 0.59 | **0.000** | 0.002 (3 vs 3) |
| F9 3D hard | convdiff3d recirc 1e-4 | RSd | 0.59 | 0.59 | **0.000** | 0.002 (3 vs 3) |
| F9 3D hard | convdiff3d recirc 1e-4 | SA | 0.56 | 0.56 | **0.152** | 0.129 (24 vs 27) |
| F9 3D hard | convdiff3d recirc 1e-4 | UA | 0.61 | 0.61 | **0.152** | 0.129 (24 vs 8) |
| F9 3D hard | heatflux3d fe 1e-6 | RS | 0.86 | 0.82 | **0.086** | 0.577 (19 vs 13) |
| F9 3D hard | heatflux3d fe 1e-6 | RSd | 0.88 | 0.84 | **0.086** | 0.638 (19 vs 13) |
| F9 3D hard | heatflux3d fe 1e-6 | AIR | 0.35 | 0.07 | **0.038** | 0.080 (7 vs 2) |
| F9 3D hard | heatflux3d fe 1e-6 | SA | 0.87 | 0.77 | **0.584** | 0.788 (76 vs 81) |
| F9 3D hard | heatflux3d fe 1e-6 | UA | 0.89 | 0.81 | **0.584** | 0.788 (76 vs 19) |
| F9 3D hard | heatflux3d fe 1e-6 | PW | 0.80 | 0.72 | **0.034** | 0.344 (19 vs 4) |
