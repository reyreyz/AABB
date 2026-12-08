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


## 5. Pointwise dual on an aggregation P: one root per pair-aggregate (`PWr`) -> positive result

PW's piecewise-constant P has unit rows at every aggregate member; choosing one root per aggregate (largest
diagonal) gives the injection dual P0^dag = S_C^T with P0^dag P = I exactly and local P'.  Roots are 1 in ~4 points
(pair aggregates), so F-relaxation is effective -- unlike root-node AMG (1 in ~9) or standard aggregates (`SAr`,
no gain).  Twin = flow (4.5) from PW's P with M = F-point GS (truncated Neumann (D_ff+L_ff)^-1, 3 terms), R one
step towards (3.4), twin smoother F-GS forward pre / backward post (`emap_pwr_scaling.py` -> `results_emap_pwr.jsonl`).
Cycles/WU, maxit 200 ("cap" = not converged in 200, "div" = diverged):

| prob | variant | m=32 | m=64 | m=128 | m=256 |
|---|---|---|---|---|---|
| poisson | PW | 22/186 | 40/348 | 56/491 | 82/721 |
| poisson | SA | 8/73 | 9/83 | 9/84 | 9/84 |
| poisson | PW twin | 17/149 | 19/185 | 27/276 | 45/471 |
| poisson | PW twin k1 | 24/185 | 28/238 | 44/389 | 85/765 |
| aniso2 | PW | 81/600 | 150/1156 | cap | cap |
| aniso2 | SA | 58/407 | 84/592 | 121/855 | 166/1174 |
| aniso2 | PW twin | 41/253 | 99/677 | cap | cap |
| aniso2 | PW twin k1 | 81/469 | 101/638 | 130/850 | cap |
| aniso4 | PW | 61/450 | 95/729 | 153/1188 | cap |
| aniso4 | SA | cap | cap | cap | cap |
| aniso4 | PW twin | 87/467 | 91/518 | 87/505 | 88/514 |
| aniso4 | PW twin k1 | 112/583 | 130/720 | 126/718 | 131/752 |
| lognormal | PW | 43/380 | 75/691 | 78/723 | 74/684 |
| lognormal | SA | 10/91 | 9/83 | 9/84 | 9/84 |
| lognormal | PW twin | 18/163 | 20/202 | 29/307 | div |
| lognormal | PW twin k1 | 23/187 | 25/224 | 31/288 | 49/461 |
| heatflux | PW | 46/336 | 97/727 | cap | cap |
| heatflux | SA | 36/253 | 70/494 | 139/983 | cap |
| heatflux | PW twin | 34/225 | 43/309 | 49/361 | 79/588 |
| heatflux | PW twin k1 | 47/288 | 65/423 | 92/614 | 158/1061 |


- aligned anisotropy eps=1e-4: twin cycles flat in m (87-91), PW and SA fail at m=256: robust rescue.
- heat flux eps=1e-6: twin converges at m=256 (588 WU) where PW and SA fail; 2.7x below SA at m=128.
- Poisson/lognormal: 1.5-3.4x below PW, but SA (9 cycles) remains far better; lognormal k=2 diverges at m=256.
- aniso 1e-2 pi/8: no robust gain (only SA converges at m=256).
- The Jacobi-F-relaxation rungs fail on PWr: the GS M is decisive (CR on 3/4 of the points).

## 6. F-point GS also strengthens the C/F twins (`emap_cases_fgs.py` -> `results_emap_cases_fgs.jsonl`)


| case | variant | m=32 | m=64 | m=128 | m=256 |
|---|---|---|---|---|---|
| heatflux_air | E | 36/466 | 49/756 | 52/863 | 175/3016 |
| heatflux_air | twin J | 13/167 | 13/189 | 14/214 | 15/234 |
| heatflux_air | twin FGS | 11/118 | 11/133 | 12/154 | 56/730 |
| heatflux_air | twin FGS k1 | 11/111 | 13/145 | 16/188 | 55/658 |
| aniso_air | E | 14/192 | 22/361 | 85/1562 | div |
| aniso_air | twin J | 9/115 | 10/149 | 19/292 | div |
| aniso_air | twin FGS | 20/212 | div | div | div |
| aniso_air | twin FGS k1 | 10/98 | 45/517 | div | div |
| aniso_rs | E | 40/464 | 53/662 | 62/802 | 66/867 |
| aniso_rs | twin J | 27/281 | 27/315 | 27/331 | 27/341 |
| aniso_rs | twin FGS | 19/162 | 19/183 | 19/193 | 19/200 |
| aniso_rs | twin FGS k1 | 20/165 | 22/200 | 25/240 | 47/463 |
| stag_rs | E | 6/86 | 8/122 | 11/162 | 20/291 |
| stag_rs | twin J | 4/46 | 4/52 | 5/69 | 5/72 |
| stag_rs | twin FGS | 5/44 | 5/50 | 5/53 | 6/67 |
| stag_rs | twin FGS k1 | 6/52 | 6/60 | 7/74 | 7/78 |
| lognormal_rs | E | 10/139 | 28/408 | 15/219 | 6/88 |
| lognormal_rs | twin J | 15/172 | 14/177 | 12/160 | 12/170 |
| lognormal_rs | twin FGS | 14/127 | 13/130 | 12/127 | 13/146 |
| lognormal_rs | twin FGS k1 | 13/115 | 13/126 | 11/111 | 11/116 |
| heatflux_rs | E | 14/137 | 22/223 | 42/431 | 86/893 |
| heatflux_rs | twin J | 21/202 | 26/272 | 32/343 | 45/488 |
| heatflux_rs | twin FGS | 15/120 | 18/157 | 20/181 | 22/204 |
| heatflux_rs | twin FGS k1 | 16/121 | 18/150 | 22/189 | cap |


- RS: F-GS twin is flat in m on rotated anisotropy (19 cycles, 4.3x at m=256), heat flux (22 cycles, 4.4x),
  stagnation transport (4.3x); better than the Jacobi twin everywhere for RS.
- AIR: F-GS is not robust (heat flux degrades at m=256; aligned anisotropy diverges); the Jacobi twin stays best.
- The k=1 F-GS variant is less robust than k=2 at m=256.
