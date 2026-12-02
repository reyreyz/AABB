| case | bilinear | ideal | optimal k=1 | ours sparse (best) | ours dense k=12 | ours dense k=12 (from bilinear) | ρ opt | ρ dense | ‖E‖₂ dense |
|---|---|---|---|---|---|---|---|---|---|
| dirichlet ε=1 | 0.265 | 0.265 | 0.160 | 0.075 | 0.019 | 0.040 | 0.146 | 0.016 | 0.66 |
| dirichlet ε=0.1 | 0.846 | 0.846 | 0.454 | 0.375 | 0.068 | 0.188 | 0.432 | 0.060 | 2.57 |
| dirichlet ε=0.01 | 1.000 | 1.002 | 0.522 | 0.689 | 0.091 | 0.156 | 0.499 | 0.081 | 3.37 |
| dirichlet ε=0.001 | 1.018 | 1.018 | 0.523 | 0.976 | 0.095 | 0.159 | 0.500 | 0.084 | 3.57 |
| periodic ε=1 | 0.267 | 0.267 | 0.145 | 0.089 | 0.015 | 0.032 | 0.133 | 0.011 | 0.61 |
| periodic ε=0.1 | 0.854 | 0.854 | 0.435 | 0.355 | 0.059 | 0.696 | 0.413 | 0.051 | 2.54 |
| periodic ε=0.01 | 1.019 | 1.019 | 0.513 | 0.941 | 0.092 | 0.301 | 0.490 | 0.068 | 3.39 |
| periodic ε=0.001 | 1.053 | 1.055 | 0.522 | 1.020 | 0.089 | 1.024 | 0.499 | 0.066 | 3.58 |

best sparse variant: {'dirichlet ε=1': 'ours P,R,M', 'dirichlet ε=0.1': 'ours P,R,M', 'dirichlet ε=0.01': 'ours P,R,M', 'dirichlet ε=0.001': 'ours R=P^T,M', 'periodic ε=1': 'ours R=P^T,M', 'periodic ε=0.1': 'ours R=P^T,M', 'periodic ε=0.01': 'ours R=P^T,M', 'periodic ε=0.001': 'ours R=P^T,M'}

ratio c12(opt k=1)/c12(dense): {'dirichlet ε=1': 8.46, 'dirichlet ε=0.1': 6.7, 'dirichlet ε=0.01': 5.76, 'dirichlet ε=0.001': 5.51, 'periodic ε=1': 9.56, 'periodic ε=0.1': 7.42, 'periodic ε=0.01': 5.58, 'periodic ε=0.001': 5.84}
spectra bilinear: rho=0.9709  ||E||=1.433  ||E^12||=9.994e-01
spectra opt: rho=0.4990  ||E||=0.865  ||E^12||=4.129e-04
spectra dense: rho=0.0810  ||E||=3.369  ||E^12||=3.128e-13
