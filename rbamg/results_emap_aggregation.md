# E -> E' for non-CF (aggregation) and other literature methods

## Executive summary (latest)

1. **Aggregation dual (T^T) twins do not pay** (SA, UA, PW): the twin's limit is the CR rate of ker(T^T); T^T P' = I
   forces P' onto whole neighbouring aggregates -> operator complexity 3-5 and coarse-graph collapse; Krylov or
   non-Galerkin sparsification do not rescue it (sections 1-4).  The earlier SA twin failure was the Jacobi M.
2. **Pointwise (root) dual on pairwise aggregation (PWr) works**: PW's P has unit rows at all members, one root per
   pair-aggregate gives an exact injection dual with local P'.  With F-point GS (flow and smoother) the twin is
   flat on aligned anisotropy eps=1e-4 (87, 91, 87, 88, 84 cycles, m=32..512) where PW and SA fail; 1.5-3.4x below PW
   elsewhere; heat flux rescued up to m=256 (fails at 512) (sections 5, 11).
3. **F-point GS smoother lifts the C/F twins** (CR rate roughly halved).  Best and most robust: Jacobi flow (fixed
   points are M-independent) + F-GS smoother, `tw JG` (section 7):
   heat flux AIR 11-15 cycles m=32..512 (E diverges at 512; 20x at 256), rotated aniso RS 19 cycles flat m=32..512
   (4.7x at 512), stagnation 5.3x at 512, heat flux RS rescue at 512.
4. **Robustness sweep over all families** (section 8): the fixed twin never fails where E converges (0/116 pairs at
   m=32 and 64); payoff predicted by E's difficulty: E >= 50 cycles -> 13 rescues + median 2.8x; E < 10 -> no gain.
5. **Krylov (GMRES) acceleration**: gains persist where E struggles (heat flux AIR 8.5x, stagnation 5.1x, heat flux
   RS 3.3x at m=256) (section 9).
6. **Geometric MG** (section 10): rescues non-symmetric problems where Galerkin GMG diverges; loses on elliptic ones.
7. **3D** (section 12): 7-point aniso/jump/helical: gains only on double anisotropy (RS 4.3x); E needs <= 10 cycles
   elsewhere, so by the payoff rule no gain is expected and none is seen.

8. **PW twin fixed at large m** (sections 14, 16): the m=512 heat-flux failure was flow truncation (limit rate flat at
   0.63); k=4 with Galerkin R = P'^T converges on all 2D test problems to m=512 (aligned aniso 76 cycles, heat flux 56;
   at m=256 5.3x vs SA on heat flux, 2.7x on rotated aniso; PW and SA fail on two of them).
9. **Hard 3D** (sections 13, 16, 17): rotated full-tensor Q1 anisotropy: RS twin flat at 19-21 cycles to m=48 (n=111k),
   solve-phase gain vs SA 1.27 -> 2.08x growing with m; ~1.1x under GMRES; with setup flops counted the default twin
   loses, a cheaper twin (drop 0.15 or k=1 with R = P'^T) keeps 1.2-1.4x total (m=32-48).  Field-aligned 3D heat flux: RS twin fails (CR rate 0.82).
11. **Setup cost** (section 17): counted in flops, single solve, the twin pays only where every literature method's cycle
   count grows with m: at m=256 rescues on eps=1e-4 anisotropy, heat flux 2.4-2.6x, rotated aniso 2.2x; nowhere at
   m=64 (0/29); never where some E is h-robust (transport/AIR, space-time/PW, elliptic/SA).  3D: 1.2-1.4x with a
   cheaper twin.
10. **A-priori predictor** (section 15): the symmetric F-GS CR rate of E's split predicts the twin (corr 0.85 over 89
   pairs; rho_CR < 0.3: 0/51 fail; >= 0.85: 4/4 fail).  CR augmentation of a bad split does not help.

Figures: `latex/figures/emap_strongest_v2.pdf` (C/F twins, 2D), `latex/figures/emap_strongest_v3.pdf` (3D rotated anisotropy; PW twin k4 to m=512).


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


## 7. Hybrid twin: Jacobi flow + F-point GS smoother (`emap_hybrid.py` -> `results_emap_hybrid.jsonl`)

For the injection dual the fixed points of the flow (ideal interpolation W* = -A_ff^-1 A_fc) and of the restriction
update (ideal R, (3.4)) do not depend on M; M only sets how fast the k-step flow approaches them.  So the flow can use
the cheap, stable Jacobi F-relaxation while the twin smoother uses F-GS (forward pre, backward post), whose CR rate
is about half (`cr_rates.py`, m=24):

| case | nF/n | CR Jacobi | CR GS fwd | CR GS fwd+bwd |
|---|---|---|---|---|
| heat flux, AIR | 0.54 | 0.608 | 0.289 | 0.199 |
| aligned aniso, AIR | 0.50 | 0.548 | 0.244 | 0.155 |
| rotated aniso, RS | 0.67 | 0.831 | 0.605 | 0.445 |
| heat flux, RS | 0.65 | 0.760 | 0.467 | 0.346 |
| lognormal, RS | 0.50 | 0.342 | 0.115 | 0.087 |
| Poisson, PW roots | 0.75 | 0.766 | 0.492 | 0.294 |
| aligned aniso, PW roots | 0.75 | 0.923 | 0.688 | 0.574 |

Cycles/WU, maxit 200:

| case | variant | m=32 | m=64 | m=128 | m=256 | gain m=256 |
|---|---|---|---|---|---|---|
| heatflux_air | E | 36/466 | 49/756 | 52/863 | 175/3016 |  |
| heatflux_air | twin J | 13/167 | 13/189 | 14/214 | 15/234 | 12.9x |
| heatflux_air | twin FGS | 11/118 | 11/133 | 12/154 | 56/730 | 4.1x |
| heatflux_air | twin JG | 11/114 | 11/128 | 12/146 | 12/149 | 20.2x |
| heatflux_air | twin JG nu2 | 7/88 | 7/99 | 8/120 | 9/138 | 21.9x |
| aniso_air | E | 14/192 | 22/361 | 85/1562 | div |  |
| aniso_air | twin J | 9/115 | 10/149 | 19/292 | div |  |
| aniso_air | twin FGS | 20/212 | div | div | div |  |
| aniso_air | twin JG | 9/92 | 11/132 | 19/233 | div |  |
| aniso_air | twin JG nu2 | 6/74 | 9/132 | 16/240 | div |  |
| aniso_rs | E | 40/464 | 53/662 | 62/802 | 66/867 |  |
| aniso_rs | twin J | 27/281 | 27/315 | 27/331 | 27/341 | 2.5x |
| aniso_rs | twin FGS | 19/162 | 19/183 | 19/193 | 19/200 | 4.3x |
| aniso_rs | twin JG | 19/156 | 19/174 | 19/183 | 19/188 | 4.6x |
| aniso_rs | twin JG nu2 | 12/121 | 12/136 | 12/143 | 20/246 | 3.5x |
| stag_rs | E | 6/86 | 8/122 | 11/162 | 20/291 |  |
| stag_rs | twin J | 4/46 | 4/52 | 5/69 | 5/72 | 4.0x |
| stag_rs | twin FGS | 5/44 | 5/50 | 5/53 | 6/67 | 4.3x |
| stag_rs | twin JG | 4/35 | 5/50 | 5/53 | 6/67 | 4.3x |
| stag_rs | twin JG nu2 | 4/42 | 4/48 | 5/64 | 5/67 | 4.3x |
| lognormal_rs | E | 10/139 | 28/408 | 15/219 | 6/88 |  |
| lognormal_rs | twin J | 15/172 | 14/177 | 12/160 | 12/170 | 0.5x |
| lognormal_rs | twin FGS | 14/127 | 13/130 | 12/127 | 13/146 | 0.6x |
| lognormal_rs | twin JG | 15/134 | 14/138 | 12/125 | 11/122 | 0.7x |
| lognormal_rs | twin JG nu2 | 9/98 | 11/133 | 15/192 | 17/231 | 0.4x |
| heatflux_rs | E | 14/137 | 22/223 | 42/431 | 86/893 |  |
| heatflux_rs | twin J | 21/202 | 26/272 | 32/343 | 45/488 | 1.8x |
| heatflux_rs | twin FGS | 15/120 | 18/157 | 20/181 | 22/204 | 4.4x |
| heatflux_rs | twin JG | 16/120 | 20/163 | 23/192 | 31/262 | 3.4x |
| heatflux_rs | twin JG nu2 | 10/93 | 13/132 | 16/166 | 22/231 | 3.9x |

- `twin JG` (Jacobi flow, k=2, R one step, F-GS 1 pre/1 post) is the best and most robust C/F twin: heat flux AIR
  11-12 cycles flat, 149 WU at m=256 vs E 3016 (20x); rotated aniso RS 19 cycles flat (4.6x); stagnation 4.3x;
  heat flux RS 3.4x; it removes the instability of the F-GS flow (`twin FGS`) on AIR.
- Aligned aniso with AIR diverges at m=256 for E and every twin (E's own hierarchy breaks).
- For PW with roots the F-GS flow (section 5) beats the Jacobi flow (aligned aniso 514 vs 989-1175 WU at m=256):
  with 3/4 of the points in F the Jacobi flow approaches W* too slowly in k=2 steps.


## 8. Robustness sweep: all catalogue families x methods, fixed rungs (`emap_sweep.py ... 'E|tw E k2 R1 post|tw JG|tw FGS'`)

`results_emap_hyb_m32.jsonl`, `results_emap_hyb_m64.jsonl`; summary `emap_hyb_summary.py`, rule `emap_rule.py`.
Best literature E (min WU over RS, RSd, AIR, PW, SA) vs best twin (C/F methods and PWr), m = 64:

| family | problem | best E (method) | best twin (method, rung) | gain vs best E | per-method gains (E->twin) |
|---|---|---|---|---|---|
| F1 aniso | eps1e+00 th0.00 | 5/40 RS | 11/87 RS tw JG | 0.46 | RS 0.5, AIR 1.3, RSd 0.5, PW 2.1 |
| F1 aniso | eps1e-02 th0.00 | 10/159 AIR | 9/106 AIR tw JG | 1.50 | RS -, AIR 1.5, RSd -, PW 2.6 |
| F1 aniso | eps1e-02 th0.39 | 14/168 AIR | 9/97 AIR tw JG | 1.73 | RS 3.8, AIR 1.7, RSd rescue, PW rescue |
| F1 aniso | eps1e-02 th0.79 | 10/111 RSd | 11/83 RSd tw JG | 1.33 | RS 1.6, AIR 2.3, RSd 1.3, PW rescue |
| F1 aniso | eps1e-04 th0.00 | 22/361 AIR | 11/132 AIR tw JG | 2.75 | RS -, AIR 2.7, RSd -, PW 1.4 |
| F1 aniso | eps1e-04 th0.39 | 20/242 AIR | 10/114 AIR tw JG | 2.12 | RS 5.9, AIR 2.1, RSd rescue, PW - |
| F1 aniso | eps1e-04 th0.79 | 14/155 RSd | 11/84 RSd tw JG | 1.84 | RS 2.0, AIR 2.4, RSd 1.8, PW rescue |
| F2 jump | checker c1e+02 | 8/113 RSd | 13/120 RSd tw JG | 0.94 | RS 1.4, AIR rescue, RSd 0.9, PW 1.0 |
| F2 jump | checker c1e+06 | 6/85 RS | 13/122 RS tw FGS | 0.69 | RS 0.7, AIR rescue, RSd 0.7, PW 0.7 |
| F2 jump | layers c1e+02 | 9/83 SA | 10/102 AIR tw FGS | 0.81 | RS 1.0, AIR 1.9, RSd 1.0, PW 3.6 |
| F2 jump | layers c1e+06 | 9/83 SA | 11/112 AIR tw FGS | 0.74 | RS 0.9, AIR 0.9, RSd 0.9, PW rescue |
| F2 jump | lognormal c1e+02 | 9/83 SA | 11/112 RSd tw FGS | 0.74 | RS 1.0, AIR 0.6, RSd 0.8, PW 3.0 |
| F2 jump | lognormal c1e+06 | 9/83 SA | 13/127 RSd tw JG | 0.65 | RS rescue, AIR rescue, RSd rescue, PW 2.2 |
| F3 convdiff | const eps1e+00 | 9/83 SA | 10/107 RSd tw JG | 0.77 | RS 0.8, AIR 1.5, RSd 0.8, PW 1.9 |
| F3 convdiff | const eps1e-02 | 7/64 SA | 7/98 AIR tw FGS | 0.66 | RS 1.1, AIR 1.4, RSd 0.9, PW 0.6 |
| F3 convdiff | const eps1e-04 | 3/26 PW | 4/32 RS tw JG | 0.81 | RS 1.9, AIR 1.4, RSd 1.9, PW 0.3 |
| F3 convdiff | recirc eps1e+00 | 9/83 SA | 10/107 RSd tw JG | 0.77 | RS 0.8, AIR 0.8, RSd 0.8, PW 1.5 |
| F3 convdiff | recirc eps1e-02 | 8/74 SA | 12/128 RS tw FGS | 0.58 | RS 0.8, AIR 1.1, RSd 1.2, PW 1.5 |
| F3 convdiff | recirc eps1e-04 | 7/87 AIR | 7/62 RSd tw FGS | 1.41 | RS rescue, AIR 1.4, RSd rescue, PW 1.8 |
| F4 transport | curved | 5/74 AIR | 5/52 RSd tw JG | 1.41 | RS 2.1, AIR 1.2, RSd 2.1, PW 0.8 |
| F4 transport | stagnation | 6/78 AIR | 5/50 RS tw JG | 1.57 | RS 2.4, AIR 0.8, RSd 2.4, PW 0.7 |
| F4 transport | jump | 4/44 AIR | 5/39 RS tw JG | 1.14 | RS 3.5, AIR 0.9, RSd 3.4, PW 1.1 |
| F5 heatflux | eps1e-03 | 22/224 RS | 11/126 AIR tw JG | 1.78 | RS 1.5, AIR 5.7, RSd 5.4, PW 2.4 |
| F5 heatflux | eps1e-06 | 22/223 RS | 11/127 AIR tw JG | 1.76 | RS 1.4, AIR 6.0, RSd 5.6, PW 2.4 |
| F6 spacetime | adv cfl1 | 2/26 SA | 3/33 RS tw JG | 0.79 | RS 1.5, AIR 0.9, RSd 1.5, PW 0.3 |
| F6 spacetime | adv cfl4 | 6/61 PW | 4/42 RS tw JG | 1.45 | RS 1.9, AIR 1.1, RSd 1.9, PW 0.7 |
| F6 spacetime | diff cfl1 | 6/98 RS | 7/84 RSd tw FGS | 1.16 | RS 1.2, AIR 1.2, RSd 1.2, PW 0.6 |
| F7 graph | rgg | 12/88 RS | 31/188 AIR tw JG | 0.47 | RS 0.4, AIR 0.5, RSd 0.5, PW 0.8 |
| F7 graph | delaunay | 12/106 RS | 12/123 AIR tw FGS | 0.86 | RS 0.8, AIR 1.0, RSd 0.8, PW 0.9 |

problems: 29; twin better than the best literature E on 14; >=1.5x on 7; >=2x on 2; worse on 15; rescues 0


When does E -> E' pay off?  Twin ('tw JG' for C/F, PWr 'tw FGS' for PW) vs E's cycle count, every method x problem:

```
results_emap_hyb_m32.jsonl
  E cycles [  0,  10): n=57 | both converge 57, twin cheaper 30, median gain 1.00 | rescues  0 | twin fails  0 | both fail  0
  E cycles [ 10,  15): n=19 | both converge 19, twin cheaper 10, median gain 1.05 | rescues  0 | twin fails  0 | both fail  0
  E cycles [ 15,  25): n=10 | both converge 10, twin cheaper  8, median gain 1.10 | rescues  0 | twin fails  0 | both fail  0
  E cycles [ 25,  50): n=14 | both converge 14, twin cheaper 14, median gain 1.73 | rescues  0 | twin fails  0 | both fail  0
  E cycles [ 50,1000): n=16 | both converge  7, twin cheaper  6, median gain 3.76 | rescues  5 | twin fails  0 | both fail  4
results_emap_hyb_m64.jsonl
  E cycles [  0,  10): n=47 | both converge 47, twin cheaper 19, median gain 0.93 | rescues  0 | twin fails  0 | both fail  0
  E cycles [ 10,  15): n=17 | both converge 17, twin cheaper  9, median gain 1.09 | rescues  0 | twin fails  0 | both fail  0
  E cycles [ 15,  25): n=12 | both converge 12, twin cheaper  8, median gain 1.41 | rescues  0 | twin fails  0 | both fail  0
  E cycles [ 25,  50): n=10 | both converge 10, twin cheaper  6, median gain 1.51 | rescues  0 | twin fails  0 | both fail  0
  E cycles [ 50,1000): n=30 | both converge 12, twin cheaper 12, median gain 2.79 | rescues 13 | twin fails  0 | both fail  5
```

- The fixed twin never fails where E converges (0 of 116 pairs at either size).
- E needs >= 50 cycles: 13 rescues and median gain 2.8x (m=64); 25-50 cycles: median 1.5-1.7x; < 10 cycles: no gain.
- Against the best literature method per problem: the twins win across the anisotropy family (1.3-2.75x at m=64),
  heat flux (1.8x), transport (1.1-1.6x), space-time advection (1.45x), recirculating flow eps=1e-4 (1.4x); they lose
  wherever SA needs ~9 cycles (isotropic, jumps, smooth convection-diffusion, graphs).

## 9. Krylov acceleration (GMRES(30) preconditioner, strict WU incl. Gram-Schmidt; `emap_krylov_cases.py`)

Iterations/WU:

| case | variant | m=64 | m=128 | m=256 |
|---|---|---|---|---|
| heatflux_air | E | 17/352 | 23/532 | 50/1221 |
| heatflux_air | twin J | 9/164 | 10/190 | 10/193 |
| heatflux_air | twin JG | 9/136 | 9/141 | 9/143 |
| aniso_air | E | 16/343 | 28/729 | 56/1540 |
| aniso_air | twin J | 9/166 | 15/302 | 32/768 |
| aniso_air | twin JG | 9/139 | 15/256 | 34/695 |
| aniso_rs | E | 16/281 | 18/331 | 19/357 |
| aniso_rs | twin J | 13/209 | 13/216 | 14/241 |
| aniso_rs | twin JG | 11/144 | 11/149 | 12/168 |
| stag_rs | E | 8/182 | 10/235 | 18/515 |
| stag_rs | twin J | 4/72 | 5/97 | 5/101 |
| stag_rs | twin JG | 5/78 | 5/81 | 6/104 |
| lognormal_rs | E | 7/134 | 7/134 | 5/92 |
| lognormal_rs | twin J | 10/184 | 10/191 | 9/176 |
| lognormal_rs | twin JG | 9/137 | 9/142 | 9/148 |
| heatflux_rs | E | 17/262 | 27/478 | 47/819 |
| heatflux_rs | twin J | 15/229 | 18/291 | 23/399 |
| heatflux_rs | twin JG | 13/163 | 14/181 | 18/250 |
| pw_aniso4 | PW | 21/290 | 27/411 | 34/517 |
| pw_aniso4 | SA | 71/1035 | 100/1474 | 160/2379 |
| pw_aniso4 | PW twin | 26/337 | 26/339 | 27/358 |
| pw_heatflux | PW | 43/625 | 75/1123 | 127/1948 |
| pw_heatflux | SA | 38/540 | 62/930 | 110/1622 |
| pw_heatflux | PW twin | 21/280 | 26/379 | 40/577 |

Gains shrink under Krylov acceleration but persist where E struggles (heat flux AIR 8.5x at m=256, heat flux PW
3x below PW and 2.5x below SA at m=128); the PW twin on aligned anisotropy is only 1.2x under GMRES (it is a
rescue only for the stationary V-cycle).

## 10. Geometric multigrid (bilinear P, Galerkin, coarse points (odd,odd); method `GMG`), m = 64

```
poisson   GMG    OK  cyc   6 WU     63 oc 1.57 
poisson   tw J   OK  cyc  20 WU    255 oc 2.58 
poisson   tw JG  OK  cyc  13 WU    129 oc 2.58 
poisson   tw FGS OK  cyc  12 WU    148 oc 3.39 
aniso2    GMG    OK  cyc  39 WU    316 oc 1.32 
aniso2    tw J   OK  cyc  67 WU    613 oc 2.08 
aniso2    tw JG  OK  cyc  42 WU    297 oc 2.08 
aniso2    tw FGS OK  cyc  28 WU    201 oc 2.13 
aniso4    GMG    BAD cyc 150 WU   1214 oc 1.32 
aniso4    tw J   BAD cyc 150 WU   1224 oc 1.78 
aniso4    tw JG  BAD cyc 150 WU    945 oc 1.78 
aniso4    tw FGS BAD cyc 150 WU   1114 oc 2.14 
lognormal GMG    OK  cyc  13 WU    137 oc 1.57 
lognormal tw J   OK  cyc  24 WU    303 oc 2.56 
lognormal tw JG  OK  cyc  19 WU    186 oc 2.56 
lognormal tw FGS OK  cyc  16 WU    170 oc 2.85 
checker   GMG    BAD cyc 150 WU   1574 oc 1.56 
checker   tw J   BAD cyc 150 WU   1894 oc 2.58 
checker   tw JG  BAD cyc 150 WU   1464 oc 2.58 
checker   tw FGS BAD cyc   4 WU     44 oc 2.98 
layers    GMG    OK  cyc  34 WU    357 oc 1.56 
layers    tw J   BAD cyc 150 WU   1934 oc 2.65 
layers    tw JG  BAD cyc 150 WU   1497 oc 2.66 
layers    tw FGS BAD cyc   1 WU     11 oc 3.08 
heatflux  GMG    OK  cyc  51 WU    413 oc 1.32 
heatflux  tw J   BAD cyc 150 WU   1259 oc 1.88 
heatflux  tw JG  BAD cyc 150 WU    971 oc 1.88 
heatflux  tw FGS BAD cyc 150 WU   1046 oc 2.03 
stag      GMG    BAD cyc   1 WU     14 oc 1.94 
stag      tw J   OK  cyc  48 WU    762 oc 2.87 
stag      tw JG  OK  cyc  16 WU    194 oc 2.88 
stag      tw FGS OK  cyc  17 WU    208 oc 2.88 
recirc4   GMG    BAD cyc   1 WU     11 oc 1.57 
recirc4   tw J   BAD cyc 150 WU   1710 oc 2.31 
recirc4   tw JG  OK  cyc  25 WU    219 oc 2.31 
recirc4   tw FGS OK  cyc  20 WU    195 oc 2.66 
```

GMG has F = 3/4 of the points; F-relaxation CR is slow (cf. PW roots), so the twin loses on the elliptic problems where
GMG is good, but rescues the non-symmetric ones where Galerkin GMG diverges (stagnation transport 194 WU,
recirculating eps=1e-4 195 WU) and gains 1.6x on rotated anisotropy.


## 11. m = 512 (n = 262144), stationary V-cycle (`emap_m512.py` -> `results_emap_m512.jsonl`)

| case | variant | cycles | WU | oc |
|---|---|---|---|---|
| heatflux_air | E | div | - | 5.77 |
| heatflux_air | twin JG | 15 | 186 | 5.01 |
| aniso_rs | E | 68 | 900 | 2.27 |
| aniso_rs | twin JG | 19 | 191 | 3.56 |
| stag_rs | E | 29 | 429 | 1.99 |
| stag_rs | twin JG | 7 | 81 | 3.03 |
| heatflux_rs | E | cap | - | 1.74 |
| heatflux_rs | twin JG | 59 | 501 | 2.82 |
| pw_aniso4 | PW | cap | - | 1.33 |
| pw_aniso4 | SA | cap | - | 1.12 |
| pw_aniso4 | PW twin | 84 | 492 | 1.70 |
| pw_heatflux | PW | cap | - | 1.27 |
| pw_heatflux | SA | cap | - | 1.12 |
| pw_heatflux | PW twin | cap | - | 2.23 |


## 12. 3D (F8: 7-point FV, `emap_sweep.py` -> `results_emap_3d_m{16,24,32}.jsonl`)

m=24 (n=13824), V-cycle cycles/WU to 1e-8:

| family | problem | best E (method) | best twin (method, rung) | gain vs best E | per-method gains (E->twin) |
|---|---|---|---|---|---|
| F8 3D | aniso3d z 1e-2 | 6/112 RS | 9/110 AIR tw FGS | 1.02 | RS 1.0, AIR 1.1, RSd 1.0, PW 1.1 |
| F8 3D | aniso3d z 1e-4 | 10/108 AIR | 9/110 AIR tw FGS | 0.98 | RS 0.9, AIR 1.0, RSd 0.9, PW 1.1 |
| F8 3D | aniso3d yz 1e-3 | 4/34 AIR | 3/22 AIR tw FGS | 1.55 | RS 4.3, AIR 1.6, RSd 4.3, PW 1.5 |
| F8 3D | jump3d 1e4 | 6/94 RS | 16/173 RS tw JG | 0.54 | RS 0.5, AIR 0.6, RSd 0.4, PW 0.6 |
| F8 3D | helical3d 1e-6 | 7/114 RSd | 12/145 RSd tw FGS | 0.79 | RS 0.8, AIR 0.7, RSd 0.8, PW 0.9 |
| F8 3D | poisson3d | 8/77 SA | 10/125 RSd tw JG | 0.62 | RS 0.7, AIR 0.7, RSd 0.7, PW 0.4 |

problems: 6; twin better than the best literature E on 2; >=1.5x on 1; >=2x on 0; worse on 4; rescues 0

m=16:

| family | problem | best E (method) | best twin (method, rung) | gain vs best E | per-method gains (E->twin) |
|---|---|---|---|---|---|
| F8 3D | aniso3d z 1e-2 | 8/87 AIR | 9/101 RSd tw JG | 0.86 | RS 1.1, AIR 0.9, RSd 1.1, PW 0.8 |
| F8 3D | aniso3d z 1e-4 | 8/82 AIR | 9/102 AIR tw FGS | 0.81 | RS 1.0, AIR 0.8, RSd 1.0, PW 0.9 |
| F8 3D | aniso3d yz 1e-3 | 4/33 AIR | 3/22 AIR tw FGS | 1.53 | RS 4.3, AIR 1.5, RSd 4.3, PW 1.1 |
| F8 3D | jump3d 1e4 | 6/90 RS | 18/172 RSd tw FGS | 0.52 | RS 0.5, AIR 0.7, RSd 0.5, PW 0.6 |
| F8 3D | helical3d 1e-6 | 7/110 RS | 12/131 RSd tw FGS | 0.84 | RS 0.8, AIR 0.7, RSd 0.8, PW 0.7 |
| F8 3D | poisson3d | 8/76 SA | 9/102 RS tw JG | 0.75 | RS 0.8, AIR 1.1, RSd 0.8, PW 0.6 |

problems: 6; twin better than the best literature E on 1; >=1.5x on 1; >=2x on 0; worse on 5; rescues 0

Reading: E needs <= 10 cycles on every F8 problem, so by the payoff rule (section 8) little gain is expected. The one
gain is the double anisotropy (yz 1e-3), where RS/RSd semi-coarsening misses one weak direction and the twin repairs
it (4.3x for RS). The helical problem is diagonal-K only (not truly field-aligned) and is therefore easy. Harder 3D
cases (full-tensor rotated anisotropy, 3D recirculation) are in section 13.


## 13. Hard 3D problems (F9; `emap_problems.py`: `aniso3d_rot`, `convdiff3d`, `heatflux3d_fe`)

F8 was easy for E (<= 10 cycles), so F9 adds 3D problems where E struggles:
- `aniso3d rot eps`: trilinear Q1 FE (27-point), constant K = R diag(1, eps, eps) R^T, R = Rz(pi/8) Ry(pi/6), so the strong
  direction is skew to every grid axis (built by Kronecker products of the 1D mass/stiffness/derivative matrices);
- `convdiff3d`: upwind -eps Lap u + b.grad u, eps = 1e-4, recirculating (x,y) wind, with or without a uniform lift in z;
- `heatflux3d fe`: Q1 FE with per-element full tensor K = b b^T + eps (I - b b^T), helical b, eps = 1e-6 (truly field-aligned;
  the F8 'helical3d' kept only diag K).  The assembler reproduces the Kronecker build for K = I to 4e-16.

**Rotated 3D anisotropy, eps = 1e-3 (cycles/WU to 1e-8; best literature E is SA):**

| m (n) | SA (best E) | RS E | RS twin | gain vs best E |
|---|---|---|---|---|
| 16 (4096) | 35/205 | 22/288 | 19/161 (tw JG) | 1.27 |
| 24 (13824) | 54/312 | 31/444 | 21/204 (tw JG) | 1.53 |
| 32 (32768) | 72/416 | 37/552 | 19/232 (tw FGS) | 1.79 |

SA's cycle count grows linearly in m, while the twin of RS stays flat at 19-21 cycles (and RSd's twin rescues a failing
RSd at m=32).  eps = 1e-5 behaves the same (1.31x, 1.52x at m=16, 24).  The gain grows with m, the typical E -> E'
signature: E is not h-robust here, its twin's limit (the CR rate on RS's split) is.

**3D recirculation, eps = 1e-4:** RS/RSd twins 4.6-6.4x over their own E; against the best E (PW/AIR, 6-11 cycles) 1.1-1.4x.
With a helical lift the best E (PW, 7-9 cycles) is not beaten (0.8-0.9x).

**Field-aligned 3D heat flux (m=16 / 24, `hf3d_try.py`):**

| method | E | twin |
|---|---|---|
| RS | 72/619, 163/1432 | **fails** (rho ~ 0.97-0.98 for every rung) |
| RSd | - | 63/489, 116/983 |
| AIR | 15/630, 14/884 (oc 16-24) | 13/351, 15/514 (oc 13-17) |
| PW | 47/336, 77/553 | PW twin k4 PT 37/453, 47/710 (oc 4-5) |
| SA | 80/468, 91/526 | - |

This is the first case where the twin fails while E converges.  The theory explains it: the twin's limit is the CR
rate of F-relaxation on E's split; for RS here nF/n = 0.77 and the symmetric F-GS CR rate is 0.82 (AIR: nF/n = 0.39, CR
0.24; PW roots: 0.57).  **Refinement of the payoff rule:** compute the CR rate of E's split first (a few power
iterations of (I - U_ff^-1 A_ff)(I - L_ff^-1 A_ff), O(n)); a CR rate near 0.8 predicts a useless twin, whatever E does.


## 14. Pairwise twin at large m: the degradation was flow truncation, not the limit

`cr_scaling.py`: the twin's limiting rate (symmetric F-GS CR rate on E's split) vs m:

| case | m=16 | 32 | 64 | 128 |
|---|---|---|---|---|
| heat flux, PW roots | 0.625 | 0.628 | 0.636 | 0.620 |
| aligned aniso, PW roots | 0.573 | 0.575 | 0.575 | 0.575 |
| heat flux, AIR | 0.190 | 0.226 | 0.251 | 0.272 |
| heat flux, RS | 0.346 | 0.366 | 0.424 | 0.493 |
| rotated aniso, RS | 0.434 | 0.449 | 0.453 | 0.454 |

So the PW heat-flux twin's limit is h-independent; its failure at m=512 is elsewhere.  (The growing RS heat-flux rate
does explain that twin's growing cycle count.)  `pw_depth.py` (heat flux; two-grid vs deeper hierarchies):
the cycle count does not depend on depth (m=256: 58 two-grid vs 79 full V at k=2), but strongly on the flow length
k: k=4 gives 31/33/38 cycles at m=64/128/256 (k=2: 43/49/79).

Longer flows break coarse levels when R is flowed separately (Petrov-Galerkin R'AP' loses definiteness: negative
coarse diagonal on level 3 for aligned anisotropy at k=4); a norm-growth stop (`safe`) or a coarse-diagonal check
with k back-off (`kback`) do not catch it (indefinite with positive diagonal).  Galerkin R = P'^T with k=4 is
robust (`pw_k3.py`):

| m | aligned aniso eps=1e-4 | heat flux eps=1e-6 |
|---|---|---|
| 128 | 79/461 | 37/316 |
| 256 | 80/466 | 42/364 |
| 512 | **76/444** | **56/488** |

(old k=2 R1 twin at m=512: 84 cycles / heat flux failed; PW and SA fail both at m=512.)  k=6 with R = P'^T breaks
aligned anisotropy again (diverges at m=256, 512), so k=4 is a sweet spot rather than a converged limit; the truncated
(drop 0.05) longer flow accumulates error on coarse levels.

For the C/F hybrid twin (tw JG, Jacobi flow) k does not matter (`jg_k.py`, m=128: heat flux RS 22/21/19 cycles for
k=2/4/6, AIR 12/12/12, rotated aniso 19/19/19): the Jacobi flow on the F-block reaches its fixed point quickly.


## 15. A-priori predictor: CR rate of E's split (`cr_predict.py` -> `results_cr_predict_m64.jsonl`)

For every (problem, C/F method) pair of the m=64 sweep with a twin (tw JG / tw FGS), compute
rho_CR = rho((I - U_ff^-1 A_ff)(I - L_ff^-1 A_ff)) on E's own split (symmetric F-point GS, sparse power iteration; when
A_ff is diagonal, e.g. red-black splits, rho_CR = 0 and the iteration returns NaN - counted as 0), and compare
with the measured multilevel twin convergence factor (best of tw JG / tw FGS; 9.9 = failed).

89 pairs (plus 30 with diagonal A_ff):

| rho_CR | pairs | twin fails | median twin factor |
|---|---|---|---|
| < 0.3 | 51 | 0 | 0.18 |
| 0.3-0.5 | 17 | 1 | 0.44 |
| 0.5-0.7 | 17 | 0 | 0.67 |
| >= 0.85 | 4 | 4 | - |

corr(rho_CR, twin factor) = 0.85 on converging pairs.  The 4 predicted failures are RS/RSd on grid-aligned anisotropy
(eps 1e-2, 1e-4; rho_CR 0.94-1.00: RS semi-coarsens but the F-block keeps the strong lines).  The one unpredicted
failure is PWr on rotated anisotropy eps = 1e-4 (rho_CR = 0.41): a coarse-level effect, not the fine-level limit.
rho_CR is a two-grid lower bound; the multilevel factor exceeds it when rho_CR is small (coarse-level compounding:
the floor is ~0.2 for C/F twins), and tracks it closely for rho_CR >= 0.4.

**Practical rule:** set up E, compute rho_CR (cost ~ a few dozen F-sweeps), and build the twin only if rho_CR < ~0.7;
among several literature methods pick the one with the smallest rho_CR (that is also the 3D heat-flux lesson, section 13:
RS 0.82 -> twin fails; AIR 0.24 -> twin wins).

**CR augmentation of E's split (negative).** `cr_augment` (emap.py) adds, while the observed symmetric F-GS rate
exceeds 0.5, a maximal independent set of the slowest-to-relax F points to C (unit columns in P; the flow builds their
interpolation, since the fixed point -A_ff^-1 A_fc exists for any C), method suffix `+cr`.  On aligned FE anisotropy
(eps = 1e-4, m=64; RS split rho_CR = 0.995) it raises nc/n 0.25 -> 0.41 but rho_CR only to 0.87, and the RS twin still
fails (`cr_aug_try.py`); on heat flux / rotated anisotropy it adds nothing (rho_CR already < 0.5) and is neutral.
A good split for such problems needs a proper CR-based coarsening (line/semi-coarsening), not greedy augmentation.


## 16. Larger runs: 3D rotated anisotropy to m=48, PW twin k4 PT on the 2D set at m=256

**3D rotated Q1 anisotropy eps = 1e-3** (`rot3d_scaling.py` -> `results_rot3d_scaling.jsonl`; cycles/WU):

| m (n) | SA | PW | RS | RS tw JG | RS tw FGS | gain vs SA |
|---|---|---|---|---|---|---|
| 16 (4k) | 35/205 | - | 22/288 | 19/161 | - | 1.27 |
| 24 (14k) | 54/312 | - | 31/444 | 21/204 | - | 1.53 |
| 32 (33k) | 72/416 | - | 37/552 | - | 19/232 | 1.79 |
| 40 (64k) | 88/511 | 126/882 | 40/613 | 26/284 | 20/257 | 1.99 |
| 48 (111k) | 101/585 | 157/1103 | 45/701 | 30/337 | **21/281** | **2.08** |

The F-GS twin of RS stays at 19-21 cycles while every literature method grows; the gain over the best literature
method keeps growing with m (setup time of the FGS flow is larger: 113 s vs 14 s for SA at m=48, unoptimised Python).

**PW twin, k=4, R = P'^T at m=256** (`pw_k4_all.py` -> `results_pw_k4_all.jsonl`):

| problem | PW | SA | PW twin k2 R1 | PW twin k4 PT |
|---|---|---|---|---|
| Poisson | 82/721 | **9/84** | 45/471 | 25/336 |
| rotated aniso 1e-2 | fails | 166/1174 | fails | **51/433** (2.7x vs SA; m=512: 51/438 vs SA 186/1315, PW fails) |
| aligned aniso 1e-4 | 238/1855 | fails | 88/514 | **80/466** |
| lognormal | 74/684 | **9/84** | fails | 22/284 |
| heat flux 1e-6 | fails | 272/1924 | 79/588 | **42/364** (5.3x vs SA) |

k4 PT converges on all five problems at m=128, 256 and 512 (tested ones), fixing the k2 R1 failures (rotated aniso,
lognormal at 256, heat flux at 512).  SA remains much better on the easy elliptic problems.

PW twin k4 PT in 3D (Q1, 27-point) is not competitive: rotated aniso m=24/32 57/752, 111/1628 (oc 4.5-5.1; SA 312, 416
WU); field-aligned heat flux 47/710, 53/868 (oc 5.4-5.9; SA ~526 WU at m=24).  The pairwise P' fill-in on 27-point
stencils drives operator complexity to ~5, so in 3D the C/F twin (RS, tw FGS) is the one to use.

**GMRES(30) acceleration, 3D rotated anisotropy** (`rot3d_krylov.py`): iterations/WU

| m | SA | RS | RS tw FGS |
|---|---|---|---|
| 32 | 19/161 | 14/241 | 10/142 |
| 48 | 23/201 | 15/269 | 12/186 |

Under Krylov the 3D gain over SA shrinks to ~1.1x (stationary: 1.8-2.1x): SA's slow modes are few and GMRES removes them;
the twin keeps 1.4-1.7x over its own E (RS).  As in 2D (section 9), large Krylov gains need E to struggle *as a
preconditioner*, which SA here does not.

F9 sweep at m=32 (`results_emap_3dh_m32.jsonl`):

| family | problem | best E (method) | best twin (method, rung) | gain vs best E | per-method gains (E->twin) |
|---|---|---|---|---|---|
| F9 3D hard | aniso3d rot 1e-3 | 72/416 SA | 19/232 RS tw FGS | 1.79 | RS 2.4, AIR lost, RSd rescue |
| F9 3D hard | aniso3d rot 1e-5 | 76/439 SA | 19/232 RS tw FGS | 1.90 | RS 2.5, AIR lost, RSd rescue |
| F9 3D hard | convdiff3d helical 1e-4 | 9/85 PW | 7/114 RSd tw JG | 0.75 | RS 1.6, AIR 1.1, RSd 1.7 |
| F9 3D hard | convdiff3d recirc 1e-4 | 7/141 AIR | 10/111 RS tw FGS | 1.28 | RS 8.0, AIR 0.8, RSd 8.0 |

problems: 4; twin better than the best literature E on 3; >=1.5x on 2; >=2x on 0; worse on 1; rescues 0

3D near-pure transport (upwind, eps = 1e-8, m=24; `tr3d.py` -> `results_tr3d.jsonl`): easy for the literature methods
(PW 8/75 helical, AIR 6/84 recirc); twins 91-118 WU, i.e. no gain against the best E (they do repair RS on recirc:
45/659 -> 10/99, and rescue SA's stationary divergence only in the sense that SA is not the best E).  Consistent with
the payoff rule: no E struggles here.

**Using rho_CR to choose the method (negative / limited).** Picking, per problem, the C/F method with the smallest
rho_CR and using its best twin (m=64 sweep, 29 problems) gives median 0.84x the best literature E (wins 11/29, losses
< 0.8x on 13; an oracle choice among twins: 0.94x).  rho_CR predicts how well a twin converges, not whether it beats
the best E: it ignores cost (operator complexity of P') and ties at 0 for red-black-like splits.  The wins are exactly
the problems where E struggles (anisotropy 1.5-2.75x, heat flux 1.8x, recirculation eps=1e-4 1.4x, space-time cfl4
1.45x), i.e. the payoff rule of section 8 remains the decisive criterion; rho_CR only rules a twin out.


## 17. Setup cost (correction to the 3D claim)

All comparisons above count solve-phase work only.  `setup_flops.py` counts the multiply-adds of every scipy-level
sparse mat-mat product during setup (the twin flow, Galerkin products, and pyamg's own products), divided by nnz(A),
i.e. in solve work units.  pyamg kernels that are not scipy products (strength, splitting, AIR local solves) are not
counted, so E's setup is under-counted.  Wall clock (`setup_cost.py`) is not a fair measure here: 60% of the twin
setup time is the numpy `row_drop` (not compiled), while pyamg's setup is compiled.

| case | variant | setup WU (flops) | solve WU | total |
|---|---|---|---|---|
| heat flux m=256 | AIR E | 118 | 3016 | 3134 |
| | AIR tw JG | 477 | 149 | **627** |
| | SA E | 7 | 1924 | 1931 |
| | PW tw k4 PT | 309 | 364 | 673 |
| rotated aniso m=256 | RS E | 20 | 867 | 887 |
| | RS tw JG | 221 | 188 | **409** |
| | SA E | 7 | 1174 | 1181 |
| | PW tw k4 PT | 263 | 433 | 696 |
| 3D rotated aniso m=32 | SA E | 8 | 416 | **424** |
| | RS E | 38 | 552 | 590 |
| | RS tw JG | 486 | 239 | 725 |
| | RS tw FGS | 5550 | 232 | 5782 |

- In 2D the gains survive with setup included (heat flux 3.1x over the best E, rotated aniso 2.9x, PW twin on heat
  flux 2.9x), for a single solve; with several right-hand sides they approach the solve-only numbers.
- **In 3D they do not**: the twin setup (flow products on a 27-point stencil, k=2 steps, ~0.5k WU; the F-GS Neumann
  preconditioner fills in to ~5.5k WU) exceeds SA's whole solve.  The 3D rotated-anisotropy gain of sections 13/16
  (1.8-2.1x) holds only per solve after setup is amortised over >= ~2 (tw JG) or >= ~30 (tw FGS) right-hand sides
  at m=32; SA's growing cycle count shifts this break-even with m, but not enough to matter at the sizes tested.
- Setup reduction (fewer flow steps on coarse levels, sparser truncation, a cheaper flow preconditioner than the
  3-term F-GS Neumann series) is the open engineering problem for 3D.

**Cheaper 3D twins** (`setup_reduce.py` -> `results_setup_reduce.jsonl`; 3D rotated aniso; setup counted in flops):

| m | variant | cycles | solve WU | setup WU | total | oc |
|---|---|---|---|---|---|---|
| 32 | SA E | 72 | 416 | 8 | 424 | 1.04 |
| 32 | tw JG (k2, drop .05, flowed R) | 23 | 239 | 487 | 727 | 3.78 |
| 32 | tw JG k1, R = P'^T | 21 | 264 | 125 | 390 | 4.54 |
| 32 | tw JG drop .15 | 35 | 201 | 151 | **352** | 2.11 |
| 32 | tw JG k1 PT drop .15 | 46 | 396 | 61 | 457 | 3.16 |
| 48 | SA E | 101 | 585 | 9 | 593 | 1.04 |
| 48 | tw JG drop .1 | 36 | 281 | 251 | 533 | 2.87 |
| 48 | tw JG drop .15 | 45 | 268 | 163 | **430** | 2.18 |
| 48 | tw JG drop .2 | 265 | 1509 | 144 | 1653 | 2.10 |
| 48 | tw JG k1 PT | 24 | 328 | 144 | 473 | 4.97 |

With stronger truncation (drop 0.15) or a single flow step with Galerkin R, the 3D twin is ahead of SA including setup:
1.2x at m=32, 1.38x at m=48 (growing with m).  The truncation window is narrow (drop 0.2 collapses: 265 cycles);
k1 PT is the safer choice (24 cycles, 1.25x at m=48).  So the 3D claim survives in weakened form: ~1.2-1.4x total
work for one solve at these sizes, vs 1.8-2.1x solve-only.

**Setup-inclusive payoff over the sweep, m=64** (`setup_sweep.py` -> `results_setup_sweep_m64.jsonl`, 29 problems,
variants: RS/RSd/AIR/PW/SA, tw JG of RS/RSd/AIR, tw FGS, PW tw k4 PT):  **the twin beats the best literature E on 0/29
problems once setup flops are counted** (median 0.52x; solve-only: 14/29 wins, 8 >= 1.5x, median 0.94x).  The closest
are aligned aniso eps=1e-4 (0.93x; solve-only 2.74x), heat flux (0.83-0.87x), stagnation transport (0.84x).  At m=64
E needs few cycles and the twin setup (~100-200 WU) cannot amortise in one solve.  At m=256 the 2D gains held with
setup (heat flux 3.1x, rotated aniso 2.9x, section 17 table); the break-even size is measured below.

**Setup-inclusive payoff at m=128, 256** (13 problems where E struggled at m=64; `setup_summary.py`):

| problem | m=128 total gain | m=256 total gain | (m=256 solve-only) |
|---|---|---|---|
| aligned aniso eps=1e-4 | 2.12 (PW twin) | **rescue** (all E fail, PW twin 567 WU) | rescue |
| rotated aniso eps=1e-4 th=0.39 | 1.41 | **rescue** (PW twin 1153 WU) | rescue |
| rotated aniso eps=1e-2 th=0.39 | 1.21 | 2.17 | 4.60 |
| heat flux eps=1e-3 / 1e-6 | 1.40 / 1.38 | 2.43 / 2.58 | 5.35 / 5.99 |
| aniso eps=1e-4 th=0.79 | 1.00 | 1.12 | 2.44 |
| aligned aniso eps=1e-2 | 0.81 | 0.82 | 0.74 |
| aniso eps=1e-2 th=0.79 | 0.57 | 0.54 | 1.26 |
| transport curved / stagnation / jump | 0.88 / 0.76 / 0.54 | 0.79 / 0.71 / 0.57 | 1.48 / 1.18 / 1.14 |
| recirc eps=1e-4 | 0.43 | 0.23 | 0.18 |
| space-time adv cfl4 | 0.51 | 0.47 | 1.37 |

**Revised payoff rule (setup included, single solve):** the twin pays only where the best literature E's cycle count
grows with m (anisotropy at angles where E is not robust, field-aligned heat flux): gains 1.2-2.6x at m=128-256 and
rescues where every E fails, increasing with m.  Where some literature method is h-robust (transport with AIR, PW on
space-time, SA on elliptic problems) the twin's setup (~100-250 WU) is never recovered in one solve, although
solve-only it often wins.  At m=64 no problem crosses break-even.
    results_setup_sweep_m128.jsonl
      F1 aniso     eps1e-02 th0.00        bestE    279 AIR  twin    346 PWr PW tw k4 PT  total 0.81 solve-only 1.24
      F1 aniso     eps1e-02 th0.39        bestE    473 AIR  twin    391 RS tw JG         total 1.21 solve-only 2.96
      F1 aniso     eps1e-02 th0.79        bestE    130 RSd  twin    229 RSd tw JG        total 0.57 solve-only 1.29
      F1 aniso     eps1e-04 th0.00        bestE   1196 PW   twin    563 PWr PW tw k4 PT  total 2.12 solve-only 4.83
      F1 aniso     eps1e-04 th0.39        bestE   1041 AIR  twin    740 AIR tw JG        total 1.41 solve-only 2.55
      F1 aniso     eps1e-04 th0.79        bestE    263 RS   twin    264 RS tw JG         total 1.00 solve-only 2.27
      F3 convdiff  recirc eps1e-04        bestE    154 AIR  twin    355 RSd tw JG        total 0.43 solve-only 0.46
      F4 transport curved                 bestE    123 AIR  twin    139 RSd tw JG        total 0.88 solve-only 1.73
      F4 transport stagnation             bestE     94 AIR  twin    123 AIR tw JG        total 0.76 solve-only 1.37
      F4 transport jump                   bestE     66 AIR  twin    121 AIR tw JG        total 0.54 solve-only 0.94
      F5 heatflux  eps1e-03               bestE    432 RS   twin    309 RS tw JG         total 1.40 solve-only 2.87
      F5 heatflux  eps1e-06               bestE    442 RS   twin    320 RS tw JG         total 1.38 solve-only 2.94
      F6 spacetime adv cfl4               bestE     70 PW   twin    137 RSd tw JG        total 0.51 solve-only 1.40
      wins 5/13, median 0.88
    results_setup_sweep_m256.jsonl
      F1 aniso     eps1e-02 th0.00        bestE    293 AIR  twin    358 PWr PW tw k4 PT  total 0.82 solve-only 0.74
      F1 aniso     eps1e-02 th0.39        bestE    887 RS   twin    409 RS tw JG         total 2.17 solve-only 4.60
      F1 aniso     eps1e-02 th0.79        bestE    132 RSd  twin    244 RSd tw JG        total 0.54 solve-only 1.26
      F1 aniso     eps1e-04 th0.00        bestE    inf RS   twin    567 PWr PW tw k4 PT  total inf solve-only inf
      F1 aniso     eps1e-04 th0.39        bestE    inf RS   twin   1153 PWr PW tw k4 PT  total inf solve-only inf
      F1 aniso     eps1e-04 th0.79        bestE    332 RS   twin    298 RS tw JG         total 1.12 solve-only 2.44
      F3 convdiff  recirc eps1e-04        bestE    287 AIR  twin   1238 AIR tw JG        total 0.23 solve-only 0.18
      F4 transport curved                 bestE    134 PW   twin    170 RS tw JG         total 0.79 solve-only 1.48
      F4 transport stagnation             bestE    106 AIR  twin    149 AIR tw JG        total 0.71 solve-only 1.18
      F4 transport jump                   bestE     70 AIR  twin    123 RSd tw JG        total 0.57 solve-only 1.14
      F5 heatflux  eps1e-03               bestE    871 RS   twin    359 RSd tw JG        total 2.43 solve-only 5.35
      F5 heatflux  eps1e-06               bestE    905 RS   twin    350 RSd tw JG        total 2.58 solve-only 5.99
      F6 spacetime adv cfl4               bestE     71 PW   twin    150 RSd tw JG        total 0.47 solve-only 1.37
      wins 6/13, median 0.82

**Cheaper 2D twins, m=128** (`setup_reduce2d.py` -> `results_setup_reduce2d.jsonl`; total = setup flops + solve WU):

| problem (E) | E | tw JG | JG drop .15 | JG k1 R=P'^T | JG k1 drop .1 | JG k1 tR0 |
|---|---|---|---|---|---|---|
| heat flux (RS) | 442 | 310 | 322 | 1301 | **238** | diverges |
| rot aniso 1e-2 th.39 (RS) | 822 | 391 | 340 | 298 | **295** | diverges |
| stagnation (AIR) | 94 | 123 | 129 | 912 | 117 | **80** |
| aniso 1e-2 th.79 (RSd) | **130** | 229 | 258 | 138 | 183 | 142 |
| aniso 1e-4 th.79 (RS) | 263 | 264 | 460 | 178 | 393 | **144** |

Cheaper flows cut the setup 2-5x and move break-even (heat flux 1.86x, rotated aniso 2.8x over RS / 1.6x over the best
E (AIR, 473), aniso 1e-4 th.79 1.8x, stagnation 1.17x), but no single cheap variant is robust: an unflowed R (tR0)
diverges on the non-M-matrix problems, R = P'^T fails on heat flux and the non-symmetric transport, stronger
truncation hurts the eps = 1e-4 anisotropy.  `JG k1 drop .1` converges on all five and is never worse than E by more
than 1.5x - the best single compromise found; per-problem tuning is worth another ~1.3-1.8x.

**Cheap twin at large m, setup included** (`cheap_scaling.py` -> `results_cheap_scaling.jsonl`; cheap = tw JG with
k=1, drop 0.1; total = setup flops + solve WU, one solve):

| m | problem | RS E | AIR E | SA E | tw JG | cheap | gain vs best E |
|---|---|---|---|---|---|---|---|
| 256 | heat flux | 905 | 3134 | 1931 | 384 | **343** | 2.6x |
| 256 | rot aniso 1e-2 | 887 | 1377 | 1181 | 409 | **319** | 2.8x |
| 512 | heat flux | 2173 | diverges | fails (300 cyc) | 643 | **633** | 3.4x |
| 512 | rot aniso 1e-2 | 921 | fails | 1322 | 419 | **331** | 2.8x |

With setup counted, the twin's gain on the problems where E is not h-robust is 2.6-3.4x at m=256-512 and grows
with m on heat flux; the cheap flow (k=1, drop 0.1) has 40% of the tw JG setup and the lowest total throughout.


## 18. Choosing the complement Q directly (no dual): `emap_q.py`

Only the complement subspace range(Q) matters.  The twin needs the projector onto range(Q) along range(P'), which is
I - P'Phi for any fixed Phi with ker Phi = range Q and Phi P_0 = I.  Here Q is chosen directly, sparse:
- **Q:** a spanning-tree difference basis of ker T^T, q_ij = (b_j e_i - b_i e_j)/sqrt(b_i^2 + b_j^2) for the tree edges of each
  aggregate (2 nnz per column, T^T q = 0);
- **smoother:** M' = Q N Q^T with N = Gauss-Seidel on A_Q = Q^T A Q (range M' in range Q, so no projector is needed);
- **flow:** P <- P - Q Y with Y = drop(w D^-1 Q^T A P), so P' - P_0 in range Q holds exactly whatever the truncation;
- **fixed point:** Q^T A P* = 0, P* = (I - Q A_Q^-1 Q^T A) P_0, range P* = A^-1 range T;
- **two-grid limit:** rho_Q = rho(I - N A_Q), compatible relaxation on ker T^T.

**Caveat: this is not a new complement.** ker Phi = ker T^T forces Phi ~ T^T, so this is the T^T dual of sections 1-4 in
new coordinates.  What is new is (a) the smoother, built from Q alone, and (b) exact truncation.

**Two-grid limit rho_Q (m=64).** Pointwise GS on A_Q is slow in the tree basis; per-aggregate block GS (one exact
solve per aggregate) is good and h-independent (Poisson, SA aggregates: 0.836/0.832/0.837 pointwise for m=32/64/128):

| problem | SA, pointwise / block | SA theta=0.25, block | PW, pointwise / block |
|---|---|---|---|
| Poisson | 0.83 / **0.21** | 0.21 | 0.78 / **0.14** |
| rotated aniso 1e-2 | 0.98 / 0.52 | 0.54 | 0.86 / 0.41 |
| aligned aniso 1e-4 | 1.00 / 0.99 (square aggregates) | **0.36** | 0.92 / 0.48 |

So ker T^T is a good subspace (rates like C/F CR rates) provided the aggregates follow strength.  The earlier "SA twin
fails" was the smoother (Jacobi M projected), not the subspace.

**Multilevel (cycles / solve WU / setup WU / oc; block-GS smoother, block-Jacobi flow, R = P'^T):**

| m | problem | SA | PW | Q-twin PW k2 drop .05 | Q-twin PW k2 drop .2 |
|---|---|---|---|---|---|
| 64 | Poisson | 9/83/8/1.34 | 40/348 | 11/318/220/4.95 | 11/315/211/4.94 |
| 128 | Poisson | 9/84/9/1.33 | 56/491 | 11/349/256/5.49 | 11/345/243/5.46 |
| 64 | rot aniso 1e-2 | 84/592/7/1.13 | 150/1156 | 22/489/229/4.10 | 23/386/130/3.04 |
| 128 | rot aniso 1e-2 | 121/855/7/1.12 | 254/1981 | 27/682/279/4.77 | 52/966/152/3.42 |
| 64 | aligned aniso 1e-4 | fails | 95/729 | 28/624/227/4.04 | 87/1237/83/2.66 |
| 128 | aligned aniso 1e-4 | fails | 153/1188 | 27/688/285/4.78 | 205/3189/95/2.99 |
| 64 | heat flux | 70/494/7/1.13 | 97/727 | 35/839/256/4.63 | 24/452/138/3.68 |
| 128 | heat flux | 139/983/7/1.12 | 256/1927 | 191/4973/291/5.06 | 32/635/149/3.85 |

(SA theta=0.25 aggregates: similar cycle counts with oc 5-8.)

**Findings:**
- **Cycles:** nearly h-independent and robust (Poisson 11; anisotropies 22-28 at drop .05), including aligned anisotropy,
  where SA fails.
- **Width of P':** 45-80 nnz per column, operator complexity 3-5.5 (PW aggregates) or 5-8 (SA aggregates), setup 130-450 WU.
  Total work loses to SA on Poisson and rotated anisotropy and is comparable on heat flux; truncation is erratic
  (heat flux m=128: 191 cycles at drop .05, 32 at drop .2).
- **A compact pattern for Y is worse:** with ring 1, Poisson/PW needs 113 cycles, worse than P = T (64).  T^T P' = I forces
  every column to have zero mean on each neighbouring aggregate, so a column confined to the next ring oscillates.  The
  ideal P* = A^-1 T (T^T A^-1 T)^-1 decays exponentially, but needs about 2 rings of aggregates.
- **Against the root complement** (PWr, P_0 = PW's P, complement = non-roots, section 14, m=128): rot aniso 364 WU / oc 2.34,
  aligned aniso 461 / 1.64, heat flux 316 / 2.57.  The root complement gives a local P' but a slower limit (0.57-0.63);
  ker T^T gives a fast limit (0.14-0.5) but a wide P'.

**Conclusion:** the trade-off sits in the complement subspace, not in its basis.  A sparse basis of a given complement
makes the smoother and the constraint cheap, but the support of the ideal P' depends only on the subspace.  The open
direction is an intermediate complement between "roots" (point coarse variables) and "aggregate means".


## 19. Intermediate complements: local averages over cores (`emap_q.py: build_TQ_core`)

**Coarse variable** of aggregate a: Phi_a x = sum_{i in S_a} b_i x_i / sum_{S_a} b_i^2, where the core S_a is the root (the point
with the most strong in-aggregate links) plus its strong in-aggregate neighbours within graph distance r.
- r = 0: root only (point coarse variables);
- r = all: whole aggregate, ker T^T (section 18).

**Sparse basis of the complement ker Phi:** unit vectors e_i at non-core points, plus star differences
(b_j e_r - b_r e_j)/|.| inside each core.  Columns are grouped by aggregate; the smoother is per-aggregate block GS on
A_Q = Q^T A Q; the flow is block Jacobi in Q coordinates; R = P'^T.

**Two-grid limit rho_Q (m=64; `emap_q_core.py`):**

| problem | SA25 aggregates: r=0 / 1 / 2 / all | PW aggregates: r=0 / 1 / 2 / all |
|---|---|---|
| Poisson | 0.505 / 0.209 / 0.214 / 0.214 | 0.221 / 0.151 / 0.139 / 0.139 |
| rotated aniso 1e-2 | 0.643 / 0.532 / 0.535 / 0.535 | 0.383 / 0.372 / 0.414 / 0.414 |
| aligned aniso 1e-4 | 0.387 / 0.363 / 0.363 / 0.363 | 0.538 / 0.449 / 0.478 / 0.478 |
| heat flux | 0.616 / 0.582 / 0.581 / 0.581 | 0.563 / 0.505 / 0.523 / 0.523 |

r=1 already has the limit of the full aggregate mean.  With per-aggregate block solves, even the root complement (r=0)
is far better than the pointwise F-GS used for PWr before (0.57-0.63).

**Multilevel, PW aggregates, k=2 flow steps, setup included** (`emap_q_core_scal.py` -> `results_emap_q_core_scal.jsonl`;
cycles / total WU = solve + setup flops / oc):

| m | problem | SA | PW | Q r=0 drop .1 | Q r=1 drop .1 |
|---|---|---|---|---|---|
| 128 | Poisson | 9 / **92** / 1.33 | 56 / 500 | 76 / 1535 / 3.71 | 11 / 547 / 5.46 |
| 256 | Poisson | 9 / **93** / 1.34 | 82 / 729 | 241 / 4829 | 21 / 891 / 5.75 |
| 128 | rotated aniso 1e-2 | 121 / 862 | 254 / 1989 | 31 / **389** / 2.23 | 23 / 612 / 3.80 |
| 256 | rotated aniso 1e-2 | 166 / 1181 | fails | 47 / **583** / 2.30 | 40 / 1006 / 4.07 |
| 128 | aligned aniso 1e-4 | fails | 153 / 1196 | 32 / **441** / 2.31 | 36 / 863 / 3.80 |
| 256 | aligned aniso 1e-4 | fails | 238 / 1863 | 31 / **446** / 2.39 | 58 / 1402 / 4.14 |
| 128 | heat flux | 139 / 990 | 256 / 1934 | 32 / **471** / 2.69 | 86 / 1995 / 4.15 |
| 256 | heat flux | 272 / 1931 | fails | 42 / **613** / 2.73 | fails |

At m=64, setup included, the r=0 twin with drop .2 already beats SA and PW: rot aniso 296 (SA 599), aligned aniso 396 (PW 736),
heat flux 335 (SA 501).

**Findings:**
- **The intermediate core (r=1) does not pay.** Its P' is still 34-50 nnz per column (oc 3.8-5.8), compact ring patterns
  still hurt (Poisson 72 cycles), and it wins only on Poisson, where SA is 6-10x cheaper anyway.
- **The root complement with per-aggregate block smoothing is the best aggregation-based twin found.**
  - With setup included, for a single solve, it beats the best literature method by 2.0-2.2x on rotated anisotropy,
    2.1-3.1x on heat flux, and 2.7-4.2x on aligned anisotropy (31-32 cycles, flat m=128-256; SA fails, PW grows).
  - It also beats the earlier root twin (PWr with pointwise F-GS, k4 PT) on aligned anisotropy (446 vs about 730 total at m=256).
  - It fails on Poisson: 76 -> 241 cycles under truncation, although its two-grid limit is 0.22.  Coarse-level or
    truncation degradation, not diagnosed yet.
- **The C/F cheap twin on RS remains cheaper** where RS's split is good (heat flux 343, rot aniso 319 at m=256), but it
  diverges on aligned anisotropy.  The Q r=0 twin is the robust choice across the three anisotropic problems.

**Lesson:** the per-aggregate block smoother on the complement is what made aggregation twins work.  Among complements,
the trade-off is limit vs width of P': point (root) coarse variables give local P' with an adequate limit
(0.22-0.56 with block smoothing), aggregate or core means give a better limit but wide P', and the width costs more
than the limit gains.
