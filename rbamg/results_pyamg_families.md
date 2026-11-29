# Every pyAMG family vs our relaxation-built AMG (tutorial code), and the N -> M reduction check

Protocol (same as the tutorial's search.py): m = 180 (n = 32,400), b = A x_rand (seed 1), x0 = 0, V-cycles to
||r||/||b|| < 1e-10, at most 300 cycles; WU = total work / nnz(A). Best of 41 pyAMG configurations (RS 4, SA 6,
root-node 6, pairwise 1, AIR 24) and best of our 324. 'Ours-N fixed' is theta=0.25, one-point W0, dP = nu = 3,
tau = 1e-4 for every problem (exactly N, see below). Wind_neg and Oscillating use eps = 1e-6 (e6): these reproduce the
Performance Analysis slide exactly (131.8/20.7 and 154.4/29.8); the eps = 0 variants (e0) are listed for completeness.
Curved: 159.1 WU here vs 159.7 on the existing slide.

```
== Stagnation
  RS        best  566.4 WU  51 cyc oc 1.97  (4/4 converge)  {'strength': ('classical', {'theta': 0.5, 'norm': 'min'}), 'smoother': ('gauss_seidel', 2)}
  SA        no configuration converges (0/6)
  rootnode  best  772.1 WU  58 cyc oc 2.31  (1/6 converge)  {'strength': ('symmetric', {'theta': 0.25}), 'smoother': ('gauss_seidel', 2)}
  pairwise  no configuration converges (0/1)
  AIR       best  149.6 WU  12 cyc oc 3.49  (24/24 converge)  {'strength': ('classical', {'theta': 0.25, 'norm': 'min'}), 'restrict': ('air', {'theta': 0.05, 'degree': 1}), 'postsmoother': ('fc_jacobi', {'omega': 1.0, 'iterations': 1, 'withrho': False, 'f_iterations': 2, 'c_iterations': 1}), 'smoother': ('fc_jacobi', 1)}
  Ours      best   19.3 WU   4 cyc oc 3.72  (324/324 converge)  {'theta': 0.25, 'W0': 'onepoint', 'dP': 3, 'pre': 'FFF', 'post': '', 'filt': 0.0001}
  Ours-N fixed: 19.3 WU 4 cyc oc 3.72
== Curved
  RS        best  159.1 WU  14 cyc oc 2.01  (4/4 converge)  {'strength': ('classical', {'theta': 0.5, 'norm': 'min'}), 'smoother': ('gauss_seidel', 2)}
  SA        no configuration converges (0/6)
  rootnode  best  232.1 WU  22 cyc oc 1.75  (6/6 converge)  {'strength': ('symmetric', {'theta': 0.0}), 'smoother': ('gauss_seidel', 2)}
  pairwise  best  275.0 WU  55 cyc oc 1.37  (1/1 converge)  {}
  AIR       best  170.9 WU  13 cyc oc 3.71  (24/24 converge)  {'strength': ('classical', {'theta': 0.25, 'norm': 'min'}), 'restrict': ('air', {'theta': 0.05, 'degree': 1}), 'postsmoother': ('fc_jacobi', {'omega': 1.0, 'iterations': 1, 'withrho': False, 'f_iterations': 2, 'c_iterations': 1}), 'smoother': ('fc_jacobi', 1)}
  Ours      best   21.1 WU   4 cyc oc 4.09  (252/324 converge)  {'theta': 0.25, 'W0': 'onepoint', 'dP': 3, 'pre': 'FFF', 'post': '', 'filt': 0.0001}
  Ours-N fixed: 21.1 WU 4 cyc oc 4.09
== Jump
  RS        best  512.2 WU  47 cyc oc 2.01  (4/4 converge)  {'strength': ('classical', {'theta': 0.5, 'norm': 'min'}), 'smoother': ('gauss_seidel', 2)}
  SA        no configuration converges (0/6)
  rootnode  best  591.9 WU  65 cyc oc 1.60  (3/6 converge)  {'strength': ('symmetric', {'theta': 0.08}), 'smoother': ('gauss_seidel', 2)}
  pairwise  no configuration converges (0/1)
  AIR       best   90.3 WU   8 cyc oc 3.33  (24/24 converge)  {'strength': ('classical', {'theta': 0.3, 'norm': 'min'}), 'restrict': ('air', {'theta': 0.05, 'degree': 2}), 'postsmoother': ('fc_jacobi', {'omega': 1.0, 'iterations': 1, 'withrho': False, 'f_iterations': 2, 'c_iterations': 1}), 'smoother': ('fc_jacobi', 1)}
  Ours      best   12.9 WU   4 cyc oc 2.61  (234/324 converge)  {'theta': 0.25, 'W0': 'direct', 'dP': 2, 'pre': 'FFF', 'post': '', 'filt': 0.0001}
  Ours-N fixed: 13.0 WU 4 cyc oc 2.60
== Wind_neg e0
  RS        best  769.4 WU  67 cyc oc 2.02  (4/4 converge)  {'strength': ('classical', {'theta': 0.25, 'norm': 'min'}), 'smoother': ('gauss_seidel', 2)}
  SA        no configuration converges (0/6)
  rootnode  best  683.3 WU  69 cyc oc 1.75  (2/6 converge)  {'strength': ('symmetric', {'theta': 0.25}), 'smoother': ('gauss_seidel', 2)}
  pairwise  no configuration converges (0/1)
  AIR       best  175.5 WU  12 cyc oc 4.16  (24/24 converge)  {'strength': ('classical', {'theta': 0.25, 'norm': 'min'}), 'restrict': ('air', {'theta': 0.01, 'degree': 1}), 'postsmoother': ('fc_jacobi', {'omega': 1.0, 'iterations': 1, 'withrho': False, 'f_iterations': 2, 'c_iterations': 1}), 'smoother': ('fc_jacobi', 1)}
  Ours      best   25.1 WU   4 cyc oc 4.54  (252/324 converge)  {'theta': 0.25, 'W0': 'direct', 'dP': 3, 'pre': 'FFF', 'post': '', 'filt': 0.0001}
  Ours-N fixed: 31.2 WU 5 cyc oc 4.53
== Wind_neg e6
  RS        best  722.2 WU  65 cyc oc 2.06  (4/4 converge)  {'strength': ('classical', {'theta': 0.5, 'norm': 'min'}), 'smoother': ('gauss_seidel', 2)}
  SA        no configuration converges (0/6)
  rootnode  best  663.8 WU  84 cyc oc 1.34  (1/6 converge)  {'strength': ('symmetric', {'theta': 0.0}), 'smoother': ('gauss_seidel', 2)}
  pairwise  no configuration converges (0/1)
  AIR       best  131.8 WU  12 cyc oc 3.25  (24/24 converge)  {'strength': ('classical', {'theta': 0.25, 'norm': 'min'}), 'restrict': ('air', {'theta': 0.05, 'degree': 1}), 'postsmoother': ('fc_jacobi', {'omega': 1.0, 'iterations': 1, 'withrho': False, 'f_iterations': 2, 'c_iterations': 1}), 'smoother': ('fc_jacobi', 1)}
  Ours      best   20.7 WU   5 cyc oc 3.08  (216/324 converge)  {'theta': 0.25, 'W0': 'onepoint', 'dP': 2, 'pre': 'FFF', 'post': '', 'filt': 0.0001}
  Ours-N fixed: 22.9 WU 5 cyc oc 3.16
== Oscillating e0
  RS        best 1012.2 WU  84 cyc oc 2.15  (4/4 converge)  {'strength': ('classical', {'theta': 0.5, 'norm': 'min'}), 'smoother': ('gauss_seidel', 2)}
  SA        no configuration converges (0/6)
  rootnode  best 1421.2 WU 129 cyc oc 1.86  (4/6 converge)  {'strength': ('symmetric', {'theta': 0.08}), 'smoother': ('gauss_seidel', 2)}
  pairwise  no configuration converges (0/1)
  AIR       best  188.9 WU  15 cyc oc 3.59  (24/24 converge)  {'strength': ('classical', {'theta': 0.3, 'norm': 'min'}), 'restrict': ('air', {'theta': 0.05, 'degree': 1}), 'postsmoother': ('fc_jacobi', {'omega': 1.0, 'iterations': 1, 'withrho': False, 'f_iterations': 2, 'c_iterations': 1}), 'smoother': ('fc_jacobi', 1)}
  Ours      best   42.4 WU   9 cyc oc 3.73  (246/324 converge)  {'theta': 0.5, 'W0': 'direct', 'dP': 2, 'pre': 'FF', 'post': '', 'filt': 0.001}
  Ours-N fixed: 92.1 WU 11 cyc oc 4.84
== Oscillating e6
  RS        best  964.8 WU  84 cyc oc 2.14  (4/4 converge)  {'strength': ('classical', {'theta': 0.5, 'norm': 'min'}), 'smoother': ('gauss_seidel', 2)}
  SA        no configuration converges (0/6)
  rootnode  best  719.1 WU  91 cyc oc 1.34  (4/6 converge)  {'strength': ('symmetric', {'theta': 0.0}), 'smoother': ('gauss_seidel', 2)}
  pairwise  no configuration converges (0/1)
  AIR       best  154.4 WU  15 cyc oc 3.07  (24/24 converge)  {'strength': ('classical', {'theta': 0.3, 'norm': 'min'}), 'restrict': ('air', {'theta': 0.05, 'degree': 1}), 'postsmoother': ('fc_jacobi', {'omega': 1.0, 'iterations': 1, 'withrho': False, 'f_iterations': 2, 'c_iterations': 1}), 'smoother': ('fc_jacobi', 1)}
  Ours      best   29.8 WU   9 cyc oc 2.63  (228/324 converge)  {'theta': 0.5, 'W0': 'onepoint', 'dP': 2, 'pre': 'FF', 'post': '', 'filt': 0.001}
  Ours-N fixed: 43.8 WU 7 cyc oc 3.52
== Rotated diffusion
  RS        best  354.5 WU  46 cyc oc 2.26  (4/4 converge)  {'strength': ('classical', {'theta': 0.25, 'norm': 'min'}), 'smoother': ('gauss_seidel', 1)}
  SA        best 1044.3 WU 202 cyc oc 1.37  (2/6 converge)  {'strength': ('symmetric', {'theta': 0.08}), 'smoother': ('gauss_seidel', 1)}
  rootnode  best  485.9 WU 102 cyc oc 1.37  (5/6 converge)  {'strength': ('symmetric', {'theta': 0.25}), 'smoother': ('gauss_seidel', 1)}
  pairwise  no configuration converges (0/1)
  AIR       best  429.6 WU  21 cyc oc 6.20  (4/24 converge)  {'strength': ('classical', {'theta': 0.5, 'norm': 'min'}), 'restrict': ('air', {'theta': 0.05, 'degree': 2}), 'postsmoother': ('fc_jacobi', {'omega': 1.0, 'iterations': 1, 'withrho': False, 'f_iterations': 2, 'c_iterations': 1}), 'smoother': ('fc_jacobi', 1)}
  Ours      best  109.5 WU  15 cyc oc 3.70  (87/324 converge)  {'theta': 0.5, 'W0': 'direct', 'dP': 2, 'pre': 'FFF', 'post': '', 'filt': 0.001}
  Ours-N fixed: fails 
time 1152 s
```

## Two-grid check: Algorithm 4.2 run literally (rbamg.alg_nonmarkov) vs the tutorial cycle

Stagnation, m = 20, RS splitting theta = 0.25, one-point W0, F-Jacobi relaxation, injection P^sharp = R = [I 0] (C first).

```
n = 400, nc = 214, k = nu = 3
||P^sharp T_F - P^sharp||            = 0.0e+00
history y = 0 :  ||Psh (x^k - x^l)|| = 0.0e+00
||E_N(alg 4.2) - E_N(closed form)||  = 2.9e-15
||E_N - E_ours(dP=nu=3)||            = 2.0e-15
||E_N - E_ours(dP=2, nu=3)||         = 3.5e-02
rho(N (Alg 4.2)       ) = 0.0004
rho(ours dP=nu=3      ) = 0.0004
rho(ours dP=2         ) = 0.0004
rho(M: W0 only (dP=0) ) = 0.5000
||N(k=2) T_F - E_ours(dP=2, nu=3)||  = 2.0e-15
history with a perturbed W0: max ||d^(l)|| = 0.0e+00
```

Reading: F-relaxation leaves the C-values unchanged (P^sharp T_F = P^sharp), so every history term d^(l) is zero and N
is the Markovian cycle x <- x^(k) + P'(A_CC + A_CF W_k)^{-1} r_C^(k) with W_k = k Jacobi sweeps on W. dP = nu gives N
exactly; dP < nu gives N with k = dP after nu - dP plain F-sweeps (also exact). All six best configurations have
dP <= nu and no post-smoothing, so every 'Ours' entry above is an N-cycle in this reduced form.
