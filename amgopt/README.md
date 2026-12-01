# amgopt — cheap optimisation of ||E^k|| for multilevel AMG

Matrix-free, adjoint-based. Per step cost O(r k nnz), independent of #parameters
(dense: O(k n^3) time, O(k n^2) memory).

    min_theta max_{V^T V = I_r}  log || E(theta)^k V ||_{S_p}

* ascent in V: one Rayleigh–Ritz step on span[V, X^T X V] (warm-started)
* descent in theta: Danskin gradient (V frozen), reverse mode through k cycles, Adam
* 2-norm: p large (smooth max over the tracked block); Frobenius / even Schatten-p:
  unbiased deflated Hutchinson (`--norm fro`, `--norm s4`)
* theta = nonzeros of P_l, R_l, M_l^pre, M_l^post on all levels, jointly; V / W / F cycles

Derivation: `tex/method.tex` (compiled: `tex/method.pdf`).

Files: `core.py` (hierarchy, Galerkin, cycle, E, E^T), `objective.py` (objective, RR,
optimiser), `checks.py` (AD = analytic adjoint, FD, dense SVD), `bench.py` (cost),
`run_opt.py` (CLI).

    pip install jax scipy
    python checks.py
    python run_opt.py --N 63 --L 5 --cycle V --k 12 --norm 2 --iters 600 --dense_check
