# Mesh scaling: ours (relaxation-built AMG, tutorial code) vs AIR, n = 8,100 ... 8,294,400

Each method keeps its best configuration at m = 180 (results_pyamg_families.md) unchanged at every size.
Same protocol: b = A x_rand (seed 1), x0 = 0, V-cycles to ||r||/||b|| < 1e-10, at most 300 cycles. WU = products with A.
Matrices built with a vectorised copy of the tutorial's upwind_2d (identical entries, checked at m = 60).
rho = (final residual)^(1/cycles). p = least-squares slope of log(WU * nnz(A)) vs log n (total work ~ n^p).
m = 2880 was run for the four transport problems only.

```
== Stagnation
  Ours n=    8100    18.4 WU    4 cyc  4.60 WU/cyc  oc 3.48  rho 0.001  setup   0.0s  solve   0.0s
  Ours n=   32400    19.3 WU    4 cyc  4.82 WU/cyc  oc 3.72  rho 0.002  setup   0.1s  solve   0.0s
  Ours n=  129600    27.0 WU    5 cyc  5.39 WU/cyc  oc 4.07  rho 0.005  setup   0.3s  solve   0.0s
  Ours n=  518400    28.0 WU    5 cyc  5.59 WU/cyc  oc 4.22  rho 0.007  setup   1.2s  solve   0.2s
  Ours n= 2073600    41.6 WU    7 cyc  5.94 WU/cyc  oc 4.38  rho 0.031  setup   5.7s  solve   1.1s
  Ours n= 8294400    61.7 WU   10 cyc  6.17 WU/cyc  oc 4.48  rho 0.098  setup  28.2s  solve   8.5s
  Ours fitted exponent p (total work ~ n^p) = 1.174
  AIR  n=    8100   125.8 WU   11 cyc  11.43 WU/cyc  oc 3.17  rho 0.111  setup   0.0s  solve   0.0s
  AIR  n=   32400   149.6 WU   12 cyc  12.47 WU/cyc  oc 3.49  rho 0.144  setup   0.0s  solve   0.0s
  AIR  n=  129600   185.2 WU   14 cyc  13.23 WU/cyc  oc 3.72  rho 0.172  setup   0.2s  solve   0.2s
  AIR  n=  518400   207.5 WU   15 cyc  13.83 WU/cyc  oc 3.90  rho 0.215  setup   0.9s  solve   1.1s
  AIR  n= 2073600   256.2 WU   18 cyc  14.23 WU/cyc  oc 4.02  rho 0.264  setup   4.3s  solve   5.6s
  AIR  n= 8294400   319.5 WU   22 cyc  14.52 WU/cyc  oc 4.12  rho 0.337  setup  21.8s  solve  34.6s
  AIR  fitted exponent p (total work ~ n^p) = 1.133
== Curved
  Ours n=    8100    19.9 WU    4 cyc  4.97 WU/cyc  oc 3.75  rho 0.002  setup   0.0s  solve   0.0s
  Ours n=   32400    21.1 WU    4 cyc  5.28 WU/cyc  oc 4.09  rho 0.003  setup   0.1s  solve   0.0s
  Ours n=  129600    28.2 WU    5 cyc  5.63 WU/cyc  oc 4.22  rho 0.004  setup   0.4s  solve   0.0s
  Ours n=  518400    29.7 WU    5 cyc  5.93 WU/cyc  oc 4.42  rho 0.006  setup   1.3s  solve   0.2s
  Ours n= 2073600    37.2 WU    6 cyc  6.20 WU/cyc  oc 4.53  rho 0.011  setup   5.9s  solve   1.0s
  Ours n= 8294400    45.2 WU    7 cyc  6.46 WU/cyc  oc 4.62  rho 0.026  setup  28.5s  solve   5.3s
  Ours fitted exponent p (total work ~ n^p) = 1.122
  AIR  n=    8100   148.9 WU   12 cyc  12.41 WU/cyc  oc 3.48  rho 0.126  setup   0.0s  solve   0.0s
  AIR  n=   32400   170.9 WU   13 cyc  13.15 WU/cyc  oc 3.71  rho 0.152  setup   0.1s  solve   0.0s
  AIR  n=  129600   190.4 WU   14 cyc  13.60 WU/cyc  oc 3.84  rho 0.173  setup   0.2s  solve   0.2s
  AIR  n=  518400   208.7 WU   15 cyc  13.92 WU/cyc  oc 3.94  rho 0.215  setup   0.9s  solve   1.2s
  AIR  n= 2073600   241.7 WU   17 cyc  14.21 WU/cyc  oc 4.04  rho 0.256  setup   3.9s  solve   5.2s
  AIR  n= 8294400   286.2 WU   20 cyc  14.31 WU/cyc  oc 4.06  rho 0.303  setup  18.0s  solve  32.1s
  AIR  fitted exponent p (total work ~ n^p) = 1.092
== Jump
  Ours n=    8100    12.8 WU    4 cyc  3.20 WU/cyc  oc 2.44  rho 0.002  setup   0.0s  solve   0.0s
  Ours n=   32400    12.9 WU    4 cyc  3.24 WU/cyc  oc 2.61  rho 0.002  setup   0.1s  solve   0.0s
  Ours n=  129600    15.7 WU    4 cyc  3.91 WU/cyc  oc 2.98  rho 0.002  setup   0.3s  solve   0.0s
  Ours n=  518400    21.0 WU    5 cyc  4.20 WU/cyc  oc 3.25  rho 0.004  setup   1.1s  solve   0.2s
  Ours n= 2073600    22.0 WU    5 cyc  4.40 WU/cyc  oc 3.42  rho 0.004  setup   4.7s  solve   0.9s
  Ours n= 8294400    17.3 WU    4 cyc  4.33 WU/cyc  oc 3.43  rho 0.003  setup  22.7s  solve   3.6s
  Ours fitted exponent p (total work ~ n^p) = 1.071
  AIR  n=    8100    85.5 WU    8 cyc  10.68 WU/cyc  oc 3.14  rho 0.039  setup   0.0s  solve   0.0s
  AIR  n=   32400    90.3 WU    8 cyc  11.28 WU/cyc  oc 3.33  rho 0.049  setup   0.1s  solve   0.0s
  AIR  n=  129600   105.5 WU    9 cyc  11.72 WU/cyc  oc 3.46  rho 0.066  setup   0.2s  solve   0.1s
  AIR  n=  518400   105.9 WU    9 cyc  11.77 WU/cyc  oc 3.47  rho 0.054  setup   1.3s  solve   0.8s
  AIR  n= 2073600   119.3 WU   10 cyc  11.93 WU/cyc  oc 3.52  rho 0.092  setup   5.6s  solve   3.9s
  AIR  n= 8294400   120.4 WU   10 cyc  12.04 WU/cyc  oc 3.56  rho 0.089  setup  27.8s  solve  17.3s
  AIR  fitted exponent p (total work ~ n^p) = 1.054
== Wind_neg e6
  Ours n=    8100    18.8 WU    5 cyc  3.76 WU/cyc  oc 2.81  rho 0.006  setup   0.0s  solve   0.0s
  Ours n=   32400    20.7 WU    5 cyc  4.14 WU/cyc  oc 3.08  rho 0.008  setup   0.1s  solve   0.0s
  Ours n=  129600    28.1 WU    6 cyc  4.68 WU/cyc  oc 3.37  rho 0.018  setup   0.4s  solve   0.1s
  Ours n=  518400    30.0 WU    6 cyc  5.00 WU/cyc  oc 3.64  rho 0.020  setup   1.5s  solve   0.3s
  Ours n= 2073600    35.8 WU    7 cyc  5.12 WU/cyc  oc 3.70  rho 0.029  setup   6.0s  solve   1.4s
  Ours n= 8294400    41.8 WU    8 cyc  5.22 WU/cyc  oc 3.78  rho 0.044  setup  30.5s  solve   7.9s
  Ours fitted exponent p (total work ~ n^p) = 1.119
  AIR  n=    8100   123.6 WU   12 cyc  10.30 WU/cyc  oc 3.03  rho 0.131  setup   0.0s  solve   0.0s
  AIR  n=   32400   131.8 WU   12 cyc  10.99 WU/cyc  oc 3.25  rho 0.130  setup   0.1s  solve   0.1s
  AIR  n=  129600   148.4 WU   13 cyc  11.42 WU/cyc  oc 3.38  rho 0.166  setup   0.3s  solve   0.2s
  AIR  n=  518400   174.8 WU   15 cyc  11.65 WU/cyc  oc 3.45  rho 0.193  setup   1.1s  solve   1.4s
  AIR  n= 2073600   200.6 WU   17 cyc  11.80 WU/cyc  oc 3.50  rho 0.243  setup   4.4s  solve   6.7s
  AIR  n= 8294400   225.9 WU   19 cyc  11.89 WU/cyc  oc 3.53  rho 0.290  setup  21.3s  solve  33.0s
  AIR  fitted exponent p (total work ~ n^p) = 1.093
== Oscillating e6
  Ours n=    8100    35.3 WU   11 cyc  3.21 WU/cyc  oc 2.48  rho 0.105  setup   0.0s  solve   0.0s
  Ours n=   32400    29.8 WU    9 cyc  3.31 WU/cyc  oc 2.63  rho 0.077  setup   0.1s  solve   0.0s
  Ours n=  129600    49.6 WU   14 cyc  3.55 WU/cyc  oc 2.83  rho 0.181  setup   0.3s  solve   0.1s
  Ours n=  518400    82.2 WU   22 cyc  3.74 WU/cyc  oc 2.94  rho 0.336  setup   1.1s  solve   0.8s
  Ours n= 2073600   125.5 WU   32 cyc  3.92 WU/cyc  oc 3.01  rho 0.481  setup   5.1s  solve   5.4s
  Ours fitted exponent p (total work ~ n^p) = 1.258
  AIR  n=    8100   161.2 WU   17 cyc  9.48 WU/cyc  oc 2.82  rho 0.244  setup   0.0s  solve   0.0s
  AIR  n=   32400   154.4 WU   15 cyc  10.30 WU/cyc  oc 3.07  rho 0.194  setup   0.0s  solve   0.1s
  AIR  n=  129600   180.5 WU   17 cyc  10.61 WU/cyc  oc 3.17  rho 0.258  setup   0.2s  solve   0.2s
  AIR  n=  518400   231.3 WU   21 cyc  11.01 WU/cyc  oc 3.30  rho 0.326  setup   0.8s  solve   1.7s
  AIR  n= 2073600   300.2 WU   27 cyc  11.12 WU/cyc  oc 3.33  rho 0.417  setup   2.9s  solve  10.4s
  AIR  fitted exponent p (total work ~ n^p) = 1.120
== Rotated diffusion
  Ours n=    8100    76.0 WU   11 cyc  6.91 WU/cyc  oc 3.57  rho 0.120  setup   0.1s  solve   0.0s
  Ours n=   32400   109.5 WU   15 cyc  7.30 WU/cyc  oc 3.70  rho 0.201  setup   0.2s  solve   0.0s
  Ours n=  129600   209.9 WU   28 cyc  7.50 WU/cyc  oc 3.77  rho 0.433  setup   0.9s  solve   0.4s
  Ours n=  518400   533.6 WU   70 cyc  7.62 WU/cyc  oc 3.80  rho 0.718  setup   4.4s  solve   5.2s
  Ours n= 2073600  FAIL (41 cycles, no convergence to 1e-10)
  Ours fitted exponent p (total work ~ n^p) = 1.472
  AIR  n=    8100   279.5 WU   15 cyc  18.63 WU/cyc  oc 5.61  rho 0.198  setup   0.2s  solve   0.0s
  AIR  n=   32400   429.6 WU   21 cyc  20.46 WU/cyc  oc 6.20  rho 0.324  setup   0.7s  solve   0.2s
  AIR  n=  129600   517.5 WU   24 cyc  21.56 WU/cyc  oc 6.57  rho 0.376  setup   3.0s  solve   1.0s
  AIR  n=  518400  FAIL (300 cycles, no convergence to 1e-10)
  AIR  n= 2073600  FAIL (67 cycles, no convergence to 1e-10)
  AIR  fitted exponent p (total work ~ n^p) = 1.226
```

Reading:
- Work per V-cycle is bounded (ours 3.2-6.5 WU, AIR 10.3-14.5 WU): each cycle is O(n).
- Cycle counts grow slowly for both methods (ours 4-10, AIR 8-22 on the transport problems), so total work is
  near-linear: p = 1.07-1.17 (ours) vs 1.05-1.13 (AIR). Ours stays 5.2-7.0x cheaper than AIR at 8.3M unknowns.
- Oscillating: both degrade (ours 9 -> 32 cycles, AIR 15 -> 27); ours is still 2.4x cheaper at 2.07M.
- Rotated diffusion: both fail to scale; ours needs 70 cycles at m = 720 and does not converge at m = 1440, AIR fails
  from m = 720 on.
- Within the 324-configuration grid, the frozen m = 180 optimum is still the cheapest on stagnation at m = 720; the
  only configurations with flat cycle counts from m = 180 to 720 cost about twice as much (theta = 0.5, 36-45 WU).

## PyAMG default AIR (exact work count) at the same sizes — the best PyAMG solver on these four problems

```
Stagnation   n=    8100    72.6 WU  7 cyc  oc 3.37
Stagnation   n=   32400    79.4 WU  7 cyc  oc 3.73
Stagnation   n=  129600    89.8 WU  7 cyc  oc 4.31
Stagnation   n=  518400    94.8 WU  7 cyc  oc 4.59
Stagnation   n= 2073600   116.0 WU  8 cyc  oc 4.97
Stagnation   n= 8294400   136.5 WU  9 cyc  oc 5.25
Stagnation   p(AIR) = 1.091   p(ours) = 1.174   gain at 8.3M = 2.21
Curved       n=    8100    84.0 WU  7 cyc  oc 4.01
Curved       n=   32400    90.7 WU  7 cyc  oc 4.38
Curved       n=  129600    97.7 WU  7 cyc  oc 4.78
Curved       n=  518400   115.5 WU  8 cyc  oc 4.97
Curved       n= 2073600   119.5 WU  8 cyc  oc 5.17
Curved       n= 8294400   142.8 WU  9 cyc  oc 5.54
Curved       p(AIR) = 1.076   p(ours) = 1.122   gain at 8.3M = 3.16
Jump         n=    8100    44.8 WU  5 cyc  oc 3.14
Jump         n=   32400    47.3 WU  5 cyc  oc 3.33
Jump         n=  129600    58.7 WU  6 cyc  oc 3.46
Jump         n=  518400    59.0 WU  6 cyc  oc 3.47
Jump         n= 2073600    59.8 WU  6 cyc  oc 3.52
Jump         n= 8294400    70.4 WU  7 cyc  oc 3.56
Jump         p(AIR) = 1.062   p(ours) = 1.071   gain at 8.3M = 4.06
Wind_neg e6  n=    8100    61.0 WU  6 cyc  oc 3.60
Wind_neg e6  n=   32400    73.3 WU  7 cyc  oc 3.71
Wind_neg e6  n=  129600    77.7 WU  7 cyc  oc 3.96
Wind_neg e6  n=  518400    82.3 WU  7 cyc  oc 4.22
Wind_neg e6  n= 2073600    95.7 WU  8 cyc  oc 4.31
Wind_neg e6  n= 8294400   110.8 WU  9 cyc  oc 4.45
Wind_neg e6  p(AIR) = 1.080   p(ours) = 1.119   gain at 8.3M = 2.65
```

Against default AIR the gain at 8.3M unknowns is 2.2-4.1x (stagnation 2.2, curved 3.2, jump 4.1, wind_neg 2.7);
AIR's total work grows slightly more slowly (p = 1.06-1.09 vs ours 1.07-1.17). The earlier 5-7x was against the
41-configuration grid's AIR only.
