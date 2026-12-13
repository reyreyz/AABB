# V-cycle, n = 256^2: strict theory cycle vs method as used vs pyamg (W/digit, rho in brackets)

| problem | method | as used | strict (T + pointwise Q) | pyamg | pyamg + line blocks | pyamg / used | pyamg / strict |
|---|---|---|---|---|---|---|---|
| aniso eps1e+00 th0.00 | RS | 9.8 (0.064) | 13.6 (0.066) | 8.0 (0.120) | 7.4 (0.104) | 0.8 | 0.6 |
| aniso eps1e-04 th0.39 | RS | 272.0 (0.871) | 385.0 (0.873) | 821.9 (0.967) | 660.4 (0.959) | 3.0 | 2.1 |
| aniso eps1e-02 th0.39 | SA | 22.3 (0.474) | 33.5 (0.512) | 261.4 (0.946) | 219.0 (0.936) | 11.7 | 7.8 |
| jump lognormal c1e+02 | UA | 20.1 (0.320) | 24.4 (0.287) | 943.8 (0.984) | 665.3 (0.977) | 47.0 | 38.6 |
| jump checker c1e+02 | AIR | 14.4 (0.123) | 19.5 (0.122) | div (1.11) | div (1.50) | inf | inf |
| aniso eps1e-04 th0.39 | AIR | 28.2 (0.248) | 40.3 (0.257) | 1221.5 (0.977) | 861.9 (0.972) | 43.3 | 30.3 |
| convdiff recirc eps1e-04 | RS | 17.7 (0.055) | 26.7 (0.064) | 2367.7 (0.989) | 2256.3 (0.988) | 133.4 | 88.6 |
| convdiff recirc eps1e+00 | PW | 21.6 (0.107) | 31.3 (0.120) | 418.7 (0.961) | 361.3 (0.955) | 19.4 | 13.4 |
| heatflux eps1e-03 | RSd | 20.7 (0.094) | 40.2 (0.179) | 1010.0 (0.979) | 857.1 (0.976) | 48.8 | 25.1 |
| transport curved | AIR | 3.8 (0.000) | 4.8 (0.000) | 5.9 (0.005) | 5.2 (0.008) | 1.5 | 1.2 |
| transport stagnation | AIR | 5.7 (0.003) | 7.2 (0.003) | 5.3 (0.005) | 3.4 (0.001) | 0.9 | 0.7 |
| transport jump | AIR | 3.2 (0.000) | 4.1 (0.000) | 3.7 (0.002) | 3.3 (0.004) | 1.1 | 0.9 |

median margin pyamg/used 11.7, pyamg/strict 7.8 (finite pairs 11; inf = pyamg diverges)
