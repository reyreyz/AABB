# V-cycle, n = 128^2: strict theory cycle vs method as used vs pyamg (W/digit, rho in brackets)

| problem | method | as used | strict (T + pointwise Q) | pyamg | pyamg + line blocks | pyamg / used | pyamg / strict |
|---|---|---|---|---|---|---|---|
| aniso eps1e+00 th0.00 | RS | 9.2 (0.057) | 12.8 (0.058) | 7.4 (0.104) | - | 0.8 | 0.6 |
| jump checker c1e+02 | AIR | 10.8 (0.063) | 14.6 (0.062) | 327.9 (0.944) | - | 30.5 | 22.5 |
| heatflux eps1e-03 | RSd | 19.1 (0.083) | 34.6 (0.145) | 424.2 (0.952) | - | 22.2 | 12.3 |
| aniso eps1e-04 th0.39 | RS | 133.2 (0.761) | 192.2 (0.767) | 487.6 (0.945) | - | 3.7 | 2.5 |
| aniso eps1e-04 th0.39 | AIR | 18.4 (0.132) | 26.1 (0.138) | 232.3 (0.890) | - | 12.6 | 8.9 |
| transport curved | AIR | 1.3 (0.000) | 1.6 (0.000) | 4.0 (0.001) | - | 3.1 | 2.4 |
| aniso eps1e-02 th0.39 | SA | 20.4 (0.446) | 30.3 (0.479) | 208.5 (0.933) | - | 10.2 | 6.9 |
| convdiff recirc eps1e-04 | RS | 12.4 (0.031) | 18.5 (0.036) | 973.7 (0.973) | - | 78.5 | 52.8 |
| transport stagnation | AIR | 3.2 (0.000) | 4.1 (0.000) | 5.0 (0.006) | - | 1.6 | 1.2 |
| jump lognormal c1e+02 | UA | 18.5 (0.291) | 22.9 (0.266) | 323.1 (0.953) | - | 17.5 | 14.1 |
| convdiff recirc eps1e+00 | PW | 19.1 (0.089) | 26.8 (0.094) | 191.7 (0.917) | - | 10.0 | 7.1 |
| transport jump | AIR | 2.9 (0.000) | 3.7 (0.000) | 3.3 (0.001) | - | 1.1 | 0.9 |

median margin pyamg/used 10.1, pyamg/strict 7.0 (finite pairs 12; inf = pyamg diverges)
