# All PyAMG solvers vs our methods: work and error histories (numbers section, new subsection)

Protocol: each example's right-hand side, x0 = 0 and residual tolerance (Ex. 1: m = 180, b = A x_rand, 1e-10, <= 300
cycles; Ex. 2-3: m = 255, random b, x* by sparse LU, 1e-8, PyAMG <= 100 cycles). Error = ||x* - x_k||_2/||x*||_2.
PyAMG: per family the default solver (PyAMG's own V-cycle, re-implemented with identical iterates and exact work
counting) plus the tutorial's 41 configurations (tutorial work-counting cycle). Best = least work to tolerance.
Figures: latex/figures/err_work_ex1.pdf, err_work_ex23.pdf (PNG copies in figures/).

## Best run per family
```
== ex1-stagnation
  ours twin      19.3 / 4               final error 1.2e-10
  ours M         91.0 / 40              final error 1.5e-10
  RS        178.2 / 16             final error 1.7e-10   converging 5/5   (default)
  SA        diverges               final error 2.4e+09   converging 0/7   (grid #14)
  rootnode  169.9 / 16             final error 2.1e-10   converging 2/7   (default)
  pairwise  100.7 / 13             final error 1.5e-10   converging 1/2   (default)
  AIR       79.4 / 7               final error 7.2e-11   converging 25/25   (default)
== ex1-curved
  ours twin      21.1 / 4               final error 3.0e-10
  ours M         89.9 / 41              final error 2.7e-10
  RS        159.1 / 14             final error 9.2e-10   converging 5/5   (grid #3)
  SA        diverges               final error 8.3e+08   converging 0/7   (grid #14)
  rootnode  189.9 / 18             final error 5.1e-10   converging 7/7   (default)
  pairwise  116.1 / 15             final error 9.4e-10   converging 2/2   (default)
  AIR       90.7 / 7               final error 1.2e-10   converging 25/25   (default)
== ex1-jump
  ours twin      13.0 / 4               final error 2.1e-10
  ours M         55.7 / 30              final error 2.0e-10
  RS        252.9 / 23             final error 1.5e-10   converging 5/5   (default)
  SA        diverges (251)         final error 2.1e+09   converging 0/7   (grid #8)
  rootnode  205.5 / 26             final error 2.3e-10   converging 4/7   (default)
  pairwise  100.7 / 14             final error 7.3e-10   converging 1/2   (default)
  AIR       47.3 / 5               final error 8.1e-10   converging 25/25   (default)
== ex2-const
  ours S         949.4 / 5              final error 9.5e-11
  RS        diverges               final error nan   converging 0/5   (grid #1)
  SA        all configurations raised errors (7)
  rootnode  all configurations raised errors (7)
  pairwise  diverges               final error nan   converging 0/2   (grid #40)
  AIR       diverges (9.36)        final error 2.5e+07   converging 0/25   (default)
== ex2-shear
  ours S         771.3 / 5              final error 1.2e-10
  RS        diverges               final error inf   converging 0/5   (grid #0)
  SA        all configurations raised errors (7)
  rootnode  all configurations raised errors (7)
  pairwise  diverges               final error nan   converging 0/2   (grid #40)
  AIR       diverges (9.99)        final error 1.5e+07   converging 0/25   (grid #16)
== ex3a
  ours N         924.6 / 19             final error 1.0e-09
  ours markovJF  617.3 / 19             final error 1.1e-09
  RS        diverges               final error 2.3e+76   converging 0/5   (grid #0)
  SA        diverges               final error 6.6e+117   converging 0/7   (default)
  rootnode  diverges               final error 1.3e+78   converging 0/7   (grid #13)
  pairwise  diverges               final error 2.8e+138   converging 0/2   (grid #40)
  AIR       187.3 / 14             final error 1.9e-09   converging 25/25   (default)
== ex3b
  ours N         1687.6 / 3             final error 3.3e-10
  ours twin      338.1 / 3              final error 3.3e-10
  RS        diverges               final error inf   converging 0/5   (grid #0)
  SA        all configurations raised errors (7)
  rootnode  all configurations raised errors (7)
  pairwise  diverges               final error nan   converging 0/2   (grid #40)
  AIR       diverges (6.66)        final error 7.7e+06   converging 0/25   (grid #26)
figures ok
```

## PyAMG defaults with exact work counting at every size of Table 1, and on the slide problems (m = 180)
```
Curved             m=  90 AIR         84.0 WU   7 cyc oc 4.01
Curved             m=  90 RS         122.3 WU  11 cyc oc 1.96
Curved             m=  90 SA        FAIL 11 cyc
Curved             m=  90 pairwise    93.3 WU  12 cyc oc 1.38
Curved             m=  90 rootnode   125.4 WU  12 cyc oc 1.74
Curved             m= 360 AIR         97.7 WU   7 cyc oc 4.78
Curved             m= 360 RS         268.9 WU  24 cyc oc 1.97
Curved             m= 360 SA        FAIL 1 cyc
Curved             m= 360 pairwise   131.0 WU  17 cyc oc 1.36
Curved             m= 360 rootnode   243.8 WU  23 cyc oc 1.76
Curved             m= 720 AIR        115.5 WU   8 cyc oc 4.97
Curved             m= 720 RS         471.7 WU  41 cyc oc 2.03
Curved             m= 720 SA        FAIL 1 cyc
Curved             m= 720 pairwise   146.0 WU  19 cyc oc 1.36
Curved             m= 720 rootnode   329.2 WU  31 cyc oc 1.76
Jump               m=  90 AIR         44.8 WU   5 cyc oc 3.14
Jump               m=  90 RS         164.9 WU  14 cyc oc 2.16
Jump               m=  90 SA         142.2 WU  18 cyc oc 1.34
Jump               m=  90 pairwise    93.8 WU  13 cyc oc 1.34
Jump               m=  90 rootnode   189.7 WU  24 cyc oc 1.34
Jump               m= 360 AIR         58.7 WU   6 cyc oc 3.46
Jump               m= 360 RS         410.6 WU  39 cyc oc 1.93
Jump               m= 360 SA        FAIL 2 cyc
Jump               m= 360 pairwise   115.1 WU  16 cyc oc 1.33
Jump               m= 360 rootnode   308.1 WU  39 cyc oc 1.34
Jump               m= 720 AIR         59.0 WU   6 cyc oc 3.47
Jump               m= 720 RS         739.7 WU  69 cyc oc 1.97
Jump               m= 720 SA        FAIL 1 cyc
Jump               m= 720 pairwise   115.1 WU  16 cyc oc 1.33
Jump               m= 720 rootnode  FAIL 300 cyc
Oscillating e6     m= 180 AIR         83.1 WU   7 cyc oc 4.31
Oscillating e6     m= 180 RS         185.1 WU  15 cyc oc 2.29
Oscillating e6     m= 180 SA        FAIL 300 cyc
Oscillating e6     m= 180 pairwise   112.7 WU  15 cyc oc 1.39
Oscillating e6     m= 180 rootnode   308.2 WU  39 cyc oc 1.34
Rotated diffusion  m= 180 AIR       FAIL 300 cyc
Rotated diffusion  m= 180 RS         391.0 WU  32 cyc oc 2.26
Rotated diffusion  m= 180 SA        FAIL 300 cyc
Rotated diffusion  m= 180 pairwise  FAIL 300 cyc
Rotated diffusion  m= 180 rootnode  1167.0 WU 185 cyc oc 1.12
Stagnation         m=  90 AIR         72.6 WU   7 cyc oc 3.37
Stagnation         m=  90 RS         112.1 WU  10 cyc oc 1.96
Stagnation         m=  90 SA         297.7 WU  28 cyc oc 1.76
Stagnation         m=  90 pairwise    86.4 WU  11 cyc oc 1.39
Stagnation         m=  90 rootnode   127.6 WU  12 cyc oc 1.76
Stagnation         m= 360 AIR         89.8 WU   7 cyc oc 4.31
Stagnation         m= 360 RS         277.7 WU  24 cyc oc 2.03
Stagnation         m= 360 SA        FAIL 1 cyc
Stagnation         m= 360 pairwise   123.7 WU  16 cyc oc 1.37
Stagnation         m= 360 rootnode   234.4 WU  22 cyc oc 1.76
Stagnation         m= 720 AIR         94.8 WU   7 cyc oc 4.59
Stagnation         m= 720 RS         534.4 WU  48 cyc oc 1.95
Stagnation         m= 720 SA        FAIL 1 cyc
Stagnation         m= 720 pairwise   145.1 WU  19 cyc oc 1.35
Stagnation         m= 720 rootnode  FAIL ValueError('array must not contain infs or NaNs')
Wind_neg e6        m= 180 AIR         73.3 WU   7 cyc oc 3.71
Wind_neg e6        m= 180 RS         221.5 WU  20 cyc oc 2.03
Wind_neg e6        m= 180 SA         166.0 WU  21 cyc oc 1.34
Wind_neg e6        m= 180 pairwise   117.5 WU  15 cyc oc 1.46
Wind_neg e6        m= 180 rootnode   173.9 WU  22 cyc oc 1.34
```

## Exact work vs PyAMG's cycle_complexity (stagnation, m = 90, per cycle)
```
RS        ||x_exact - x_pyamg|| / ||x|| = 0.0e+00   exact WU/cycle 11.21   pyamg cycle_complexity 3.93
SA        ||x_exact - x_pyamg|| / ||x|| = 0.0e+00   exact WU/cycle 10.63   pyamg cycle_complexity 3.52
rootnode  ||x_exact - x_pyamg|| / ||x|| = 0.0e+00   exact WU/cycle 10.64   pyamg cycle_complexity 3.52
pairwise  ||x_exact - x_pyamg|| / ||x|| = 0.0e+00   exact WU/cycle 7.86   pyamg cycle_complexity 2.78
AIR       ||x_exact - x_pyamg|| / ||x|| = 0.0e+00   exact WU/cycle 10.37   pyamg cycle_complexity 6.75
```

Reading:
- PyAMG's default AIR is the best PyAMG solver on Example 1 at every size; the twin is 3.3-4.3x cheaper
  (previously reported 5.6-13.7x against the best of the 41 tutorial configurations only, which run PyAMG
  hierarchies with forward Gauss-Seidel / one F- and one C-sweep in the tutorial's cycle).
- Example 3a: default AIR 187.3 WU / 14 cycles (exact count; PyAMG's own estimate 133); N 925, MJF 617.
- Examples 2 and 3b: every PyAMG run fails (RS, pairwise, AIR diverge; SA, root-node break down in setup).
- Slide problems at m = 180, best PyAMG incl. defaults: Wind_neg 73.3 (default AIR; ours 20.7 -> 3.5x),
  Oscillating 83.1 (default AIR; ours 29.8 -> 2.8x), Rotated diffusion 354.5 (grid RS; ours 109.5 -> 3.2x).

## Additions from the presentation (Example 1)

Further problems at m = 180 (b = A x_rand, residual 1e-10, <= 300 cycles; ours = best of 324 at m = 180):
```
== ex1-windneg ours 20.7 / 5  err 4.6e-11
  RS        221.5 / 20 (d)         converging 5/5
  SA        166.0 / 21 (d)         converging 1/7
  rootnode  173.9 / 22 (d)         converging 2/7
  pairwise  117.5 / 15 (d)         converging 1/2
  AIR       73.3 / 7 (d)           converging 25/25
== ex1-osc ours 29.8 / 9  err 2.0e-09
  RS        185.1 / 15 (d)         converging 5/5
  SA        diverges               converging 0/7
  rootnode  308.2 / 39 (d)         converging 5/7
  pairwise  112.7 / 15 (d)         converging 1/2
  AIR       83.1 / 7 (d)           converging 25/25
== ex1-rot ours 109.5 / 15  err 6.2e-09
  RS        354.5 / 46             converging 5/5
  SA        1044.3 / 202           converging 2/5
  rootnode  485.9 / 102            converging 6/7
  pairwise  no conv. (300)         converging 0/2
  AIR       429.6 / 21             converging 4/25
```

Table 1 extension (fixed twin config theta=0.25, one-point, dP=nu=3, tau=1e-4; M = best dP=0):
```
Jump        twin m=2880 ok     18.3 WU   4 cyc oc 3.42 final 3.2e-11
Jump        M    m=2880 FAIL   41.6 WU  21 cyc oc 2.94 final 1.3e+08
Curved      M    m=2880 FAIL   20.4 WU   9 cyc oc 2.99 final 8.6e+08
Stagnation  M    m=2880 FAIL   19.1 WU   8 cyc oc 3.11 final 1.6e+09
Jump        twin m=1440 ok     18.4 WU   4 cyc oc 3.43 final 3.2e-11
Stagnation  M    m=1440 FAIL   21.3 WU   9 cyc oc 3.09 final 1.2e+08
Curved      M    m=1440 FAIL   27.2 WU  12 cyc oc 2.97 final 4.4e+08
Jump        M    m=1440 FAIL  594.3 WU 300 cyc oc 2.92 final 1.4e-07
(stagnation/curved twin at m=1440, 2880 = results_scaling_vs_air.md runs, same configuration)
```

Exponents (fixed twin vs default AIR, m = 90..2880):
```
Stagnation  ours p 1.174  WU/cyc 4.60-6.17  cyc 4-10 | AIR p 1.091 WU/cyc 10.37-15.17 cyc 7-9 | gains 3.94 4.11 3.33 3.39 2.79 2.21
Curved      ours p 1.122  WU/cyc 4.97-6.46  cyc 4-7 | AIR p 1.076 WU/cyc 11.99-15.87 cyc 7-9 | gains 4.22 4.29 3.47 3.89 3.22 3.16
Jump        ours p 1.059  WU/cyc 3.25-4.59  cyc 4-4 | AIR p 1.062 WU/cyc 8.96-10.05 cyc 5-7 | gains 3.44 3.62 3.63 3.42 3.26 3.85
```

## Does S reduce like N under injections + F-relaxation? (two-grid, stagnation m=20, k=3, one-point W0)
```
||E_N - E_M'||          = 2.4e-15
||E_S(alg) - E_S(closed)|| = 3.6e-15
||E_S - E_N||            = 2.29e+00   (||E_N|| = 7.63e-03, ||E_S|| = 2.29e+00)
||E_M - E_N||            = 3.68e+00
rho(N           ) = 3.644e-04
rho(M'          ) = 3.644e-04
rho(S           ) = 1.250e-01
rho(M (W0 only) ) = 5.000e-01
canonical P# shift  ||P#_can (x^k - x^0)|| = 2.32e+01   vs  injection ||P0# (x^k - x^0)|| = 0.0e+00
```
N = M' exactly; S keeps memory (its canonical P# shift is non-zero under F-relaxation) and M (W0 only) is a different cycle.
