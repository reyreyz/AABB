# E -> E' for non-CF (aggregation) literature methods

Scripts: `agg_diag.py` .. `agg_diag5.py` (dense two-grid, n = 576), `emap.py` (multilevel; methods `SA`, `UA`, `PW`, `RN`).
All multilevel runs: relative residual 1e-8, maxit 150, strict WU.  NOTE: early scans of this session printed
cycle counts without the convergence flag; divergent runs (stopped at residual > 1e6) looked "fast".  All numbers
below are from reruns that check the final residual.

## 1. Why the old SA/RN twins failed (diagnosis, dense two-grid)

Twin: dual P0^dag = T^T (tentative basis, T^T T = I), flow (4.5) from T, M' = (I - P' T^T) M.
The twin's limiting rate is the CR rate of the complement ker(T^T) under M; the flow on P cannot change it.

| problem | SA(sGS) | CR, Jacobi M | CR, GS M | twin, Jacobi M | twin, GS M |
|---|---|---|---|---|---|
| Poisson | 0.143 | 0.73 | 0.36 | 0.53 | 0.13-0.17 |
| aniso 1e-2 pi/8 | 0.771 | 0.94 | 0.80 | 0.91 | 0.56-0.68 |
| lognormal | 0.220 | 0.71 | 0.35 | 0.51 | 0.17-0.26 |

-> the old failure was the Jacobi M, not aggregation per se.  The choice of dual (T^T, smoothed T^T, LS dual of
SA's P) changes little.  Complement-block relaxation (exact solves on span(T_a)^perp per aggregate) is between.

## 2. The obstruction: P0^dag P' = I with an aggregate dual forces non-local P'

T^T P' = I means every column of P' has zero T-weighted mean on every neighbouring aggregate it touches.
- On SA's compact pattern this forces oscillating columns: pattern-constrained flow gives two-grid 0.86 (Poisson).
- Exactly satisfied, columns cover whole neighbouring aggregates -> coarse operators with 33-70 nnz/row (SA: 9),
  and standard aggregation on that coarse graph collapses (704 -> 10-20 unknowns): multilevel 90-150 cycles.
- A pointwise (injection) dual has no such conflict: columns only vanish at other C-points.  This is the
  algebraic content of footnote 12.

## 3. Root-node AMG (pointwise dual at root nodes)
Dual = injection at roots, so P' stays local; but roots are ~1 per 9 points, F-relaxation (Jacobi or F-GS) on
8/9 of the unknowns is slow (CR near 1): every RN twin variant fails or is slower than RN (`fgs_rn.log`).

## 4. Pairwise aggregation (Notay, aggregates <= 4): small aggregates keep "whole neighbouring aggregates" compact

Dense two-grid, n = 576, twin with exact GS M, one flow step, R = P'^T, 1 GS pre + 1 GS post
(PW and SA use symmetric GS pre and post, i.e. twice the sweeps):

| problem | PW | SA | PW twin k1 | PW twin k2 |
|---|---|---|---|---|
| Poisson | 0.447 | 0.143 | 0.163 | 0.143 |
| aniso 1e-2 pi/8 | 0.805 | 0.771 | 0.733 | 0.519 |
| aniso 1e-4 0 | 0.685 | 0.965 | 0.580 | 0.572 |
| lognormal | 0.591 | 0.220 | 0.388 | 0.336 |
| heat flux 1e-6 | 0.632 | 0.663 | 0.485 | 0.464 |

The sparse two-grid (truncated-Neumann GS in the flow, gs4, drop 0.05) reproduces these rates.

Multilevel V-cycle (m = 64): the gain largely disappears: Poisson PW 40 cyc / 348 WU -> twin 18-27 cyc but
oc 3.5-5 -> 540-690 WU; aniso 1e-2 PW fails -> twin 49 cyc / 1039 WU (SA 592); heat flux PW 727 -> twin 913-959
(SA 494); aniso 1e-4 and lognormal: several twin variants diverge.  Causes: wide P' (operator complexity) and
V-cycle degradation of unsmoothed-type aggregation over levels (the reason AGMG uses a K-cycle).
