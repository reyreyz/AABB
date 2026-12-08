# E → E′ study: literature AMG methods mapped by the flow of transfer operators

Setup (`emap.py`, `emap_problems.py`, `emap_sweep.py`, `emap_summary.py`):
- On every level, E's own one-level setup (PyAMG solver of the method, default parameters) is run on the current operator.
- A rung of the ladder from arXiv:2603.26513 maps (P, R) → (P′, R′), and the coarse operator is A_{l+1} = R′AP′.
- E and E′ share E's native smoother: symmetric Gauss–Seidel for RS, SA and root-node; post F-F-C Jacobi for AIR.
- Total WU to a 1e-8 relative residual, under the strict work rule. Setup cost is not counted.

The rungs:
- **inj k2:** injection (4.2) with W = (I + T_ff)T_fc (4.3), and R = P′ᵀ.
- **inj k2 R1:** the same P, with the restriction flowed towards (3.4).
- **E P1, E P1 k2, E P2:** flow (4.5) of E's own P.
- **E P1R1, E P1R1 k2:** flow of P plus restriction R′ = R − R A Σ_{ℓ<k} (𝒬T)^ℓ 𝒬 M, with 𝒬 = I − P P₀† (3.4).
- **E P1R1 cr:** the non-Markovian rung (3.9), with compatible relaxation as the smoother.

Throughout, M = D⁻¹ on F-points for CF methods, and lumped dropping 0.05 is applied.

## Correction: the rungs below are MJ-type cycles, not twins

The rungs in this section pair the flowed P′ (and R′) with **E's own smoother**. In the paper's terms these are MJ-type cycles, not twins. The rung labelled "non-Markovian" projected E's Gauss–Seidel correction through QQ†, which is neither the explicit non-Markovian cycle nor the twin.

The approximate Markovian twin is E(P′, R, M′), with the twin smoother M′ = QQ†M for the same M the flow used. For CF methods that is plain F-relaxation. Twin results are in the next section, and the files of this section were renamed `*_MJrungs.*`.

## (MJ-type rungs) m = 32 (n ≈ 1,000), 29 problem settings × 5 methods (RS classical/direct interpolation, SA, AIR, root-node)

| family | cases | best rung >1.2× cheaper | base fails, a rung converges | everything fails |
|---|---|---|---|---|
| F1 anisotropic diffusion | 35 | 8 | 1 | 8 |
| F2 jumping coefficients | 30 | 5 | 2 | 2 |
| F3 convection–diffusion | 30 | 6 | 1 | 0 |
| F4 upwind transport | 15 | 3 | 0 | 0 |
| F5 anisotropic heat flux | 10 | 2 | 0 | 0 |
| F6 space–time | 15 | 6 | 0 | 0 |
| F7 graph Laplacians | 10 | 4 | 0 | 0 |

Largest gains (base E → best E′, cycles/WU):
- **Recirculating convection–diffusion, ε=1e-4, classical RS:** 71/895 → 6/84 (10.6×), with E P1R1 k2. SA fails there; the injection-start ladder converges in 19 cycles.
- **Space–time advection, CFL 1, RS:** 3/39 → 1/16 (2.4×), with inj k2 R1.
- **Space–time advection, CFL 4, root-node:** 8/101 → 5/49 (2.1×).
- **Lognormal coefficient field (contrast 1e6), RS:** 12/169 → 6/88 (1.9×), with E P1.
- **Anisotropic heat flux, RS with direct interpolation:** 29/281 → 11/166 (1.7×).
- **Rotated anisotropy ε=1e-4, θ=π/8, SA:** 82/575 → 43/372 (1.55×).
- **Random geometric graph Laplacian, RS:** 13/92 → 8/61 (1.5×).
- **Upwind transport, root-node:** 1.3–1.44×, with the injection start.
- **AIR:** fails on the checkerboard coefficients; E P1R1 converges in 7 cycles.

Which methods gain:
- RS gains most (median best gain 1.18×), then root-node (1.03×).
- AIR rarely gains (0.96×). This is consistent with the theory: AIR's R already approximates the ideal restriction (3.4), so the flow has little left to correct.
- SA rarely gains (0.83×).

No single rung wins everywhere. The median gain of every fixed rung is below 1, because each rung adds cost per cycle. So a rung has to be chosen per problem class, or by a cheap two-grid estimate.

Full table: `results_emap_m32_MJrungs.md`. Data: `results_emap_sweep_m32_MJrungs.jsonl`.

## Approximate Markovian twins E(P′, R, M′)

Twin smoother: M′ = QQ†M, with M the flow's relaxation and weight ω = min(1, 4/(3ρ)) on the relaxed block. For CF methods, Q†M_F = 0, so M′ is plain F-relaxation; it runs ν pre-sweeps (plus 1 post-sweep in the "post" rung).

First check at m = 32, cycles/WU (base E → best twin):
- **Recirculating convection–diffusion, ε=1e-4, RS:** 71/895 → 6/58 (15×). With AIR: 6/63 → 4/46.
- **Space–time advection, CFL 4, RS:** 5/64 → 1/9 (7×).
- **Curved transport, RS:** 7/92 → 5/45 (2×). With AIR: 5/61 → 4/53.
- **Rotated anisotropy ε=1e-2, θ=π/8, RS:** 40/464 → 27/281 (1.65×).
- **Lognormal coefficients, RS:** 12/169 → 16/182. No gain.

**Aggregation methods (SA, root-node) are not twinnable here.** Their twins fail, or cost 10× more than E, even with k = 8. Aggressive aggregation leaves about 8/9 of the points as F-points, so compatible relaxation on that coarse space is slow, and the theory needs fast CR for a finite k (footnote 12). The twin sweep therefore covers the CF methods: RS (classical and direct interpolation) and AIR.

### Twin sweep, m = 32: 29 settings × {RS, RS direct interpolation, AIR} (full table: `results_emap_twin_m32.md`)

| family | cases | best twin >1.2× cheaper | base fails, twin converges | everything fails |
|---|---|---|---|---|
| F1 anisotropic diffusion | 21 | 7 | 1 | 4 |
| F2 jumping coefficients | 18 | 0 | 2 | 0 |
| F3 convection–diffusion | 18 | 6 | 0 | 0 |
| F4 upwind transport | 9 | 6 | 0 | 0 |
| F5 anisotropic heat flux | 6 | 4 | 0 | 0 |
| F6 space–time | 9 | 5 | 0 | 0 |
| F7 graph Laplacians | 6 | 0 | 0 | 0 |

Largest gains (base E → twin, cycles/WU):

| case | base E | twin | gain |
|---|---|---|---|
| recirculating convection–diffusion, ε=1e-4, RS | 71/895 | 6/58 | 15.6× |
| space–time advection, CFL 4, RS | 5/64 | 1/9 | 6.9× |
| rotated anisotropy ε=1e-2, θ=π/8, RS direct interpolation | 96/911 | 29/290 | 3.2× |
| anisotropic heat flux, AIR | 36/462 | 13/165 | 2.8× |
| rotated anisotropy ε=1e-4, θ=π/8, RS | 57/662 | 30/319 | 2.1× |
| upwind transport, RS | — | — | 1.9–2.1× |
| anisotropy, AIR | — | — | 1.5–1.7× |
| checkerboard coefficients, AIR | fails | 14–15 cycles | rescued |

**A single default rung**, "tw E k2 R1 post": flow of E's P with k=2, restriction flowed towards (3.4), twin smoother with ν=2 pre-sweeps and 1 post-sweep.
- It never fails where E converges, and it rescues 3 failures.
- Geometric-mean gain over the 80 cases where both converge: 0.98×. It is more than 1.2× cheaper in 26 cases and more than 1.25× dearer (gain < 0.8) in 36.
- Wins concentrate in the advective and anisotropic families (F1, F3–F6). Losses are on isotropic elliptic problems: jumping coefficients, graph Laplacians, isotropic Poisson. There, F-relaxation on E's coarse space is slow and E's Gauss–Seidel smoother is the better choice.

Reading: **the map improves E exactly where compatible relaxation on E's coarse space is fast.** These are the hyperbolic, advection-dominated and strongly anisotropic problems, as the theory predicts (finite k needs fast CR, footnote 12). It does not improve E on isotropic elliptic problems.

### Twin sweep, m = 64 (full table: `results_emap_twin_m64.md`) and the change from m = 32

| family | cases | best twin >1.2× cheaper | base fails, twin converges | everything fails |
|---|---|---|---|---|
| F1 anisotropic diffusion | 21 | 9 | 2 | 4 |
| F2 jumping coefficients | 18 | 0 | 5 | 0 |
| F3 convection–diffusion | 18 | 2 | 2 | 0 |
| F4 upwind transport | 9 | 6 | 0 | 0 |
| F5 anisotropic heat flux | 6 | 4 | 0 | 0 |
| F6 space–time | 9 | 2 | 0 | 0 |
| F7 graph Laplacians | 6 | 0 | 0 | 0 |

**Where the twin's cycle counts stay flat while E's grow**, so the gain increases with n (cycles/WU, m=32 → m=64):

| case | E | twin | gain |
|---|---|---|---|
| anisotropic heat flux ε=1e-6, AIR | 36/466 → 49/756 | 13/167 → 13/189 | 2.8× → 4.0× |
| anisotropic heat flux ε=1e-3, RS direct interpolation | 29/281 → 83/833 | 22/217 → 27/290 | 1.3× → 2.9× |
| rotated anisotropy ε=1e-4, θ=π/8, RS | 57/662 → 94/1174 | 30/319 → 30/362 | 2.1× → 3.2× |
| grid-aligned anisotropy ε=1e-4, AIR | 14/192 → 22/361 | 9/115 → 10/150 | 1.7× → 2.4× |
| rotated anisotropy ε=1e-2, RS | 40/464 → 53/662 | 27/281 → 27/315 | 1.65× → 2.1× |
| upwind transport, stagnation, RS | 6/86 → 8/122 | 4/46 → 4/52 | 1.9× → 2.3× |
| upwind transport, jump, RS | 7/95 → 11/137 | 6/51 → 7/64 | 1.9× → 2.1× |

**Robustness.** At m = 64, E fails where the twin converges in 9 cases:
- recirculating convection–diffusion ε=1e-4, RS (twin: 6–7 cycles);
- lognormal coefficients, contrast 1e6, for RS, RS direct interpolation and AIR (twin: 14–26 cycles);
- checkerboard coefficients, AIR (twin: 12 cycles);
- rotated anisotropy, RS direct interpolation.

**Not robust gains.** The 6.9× on space–time advection at CFL 4 was a small-size effect: it is 1.8× at m = 64. The recirculating gain for AIR drops from 1.38× to 1.12×. Isotropic elliptic problems (jumps where E converges, graph Laplacians, isotropic Poisson) still show no gain.

### m = 32 → 64 → 128, default twin rung ("tw E k2 R1 post"; full m=128 table: `results_emap_twin_m128.md`)

Cycles/WU for E and for the twin, then the gain WU(E)/WU(twin). "rescued" means E fails and the twin converges.

| case | E | twin | gain |
|---|---|---|---|
| heat flux ε=1e-6, AIR | 36/466, 49/756, 52/863 | 13/167, 13/189, 14/214 | 2.8, 4.0, 4.0× |
| heat flux ε=1e-3, RS direct interpolation | 29/281, 83/833, fail | 22/217, 27/290, 32/354 | 1.3, 2.9×, rescued |
| aligned anisotropy ε=1e-4, AIR | 14/192, 22/361, 85/1562 | 9/115, 10/150, 19/292 | 1.7, 2.4, 5.4× |
| rotated anisotropy ε=1e-2, θ=π/8, RS | 40/464, 53/662, 62/802 | 27/281, 27/315, 27/331 | 1.65, 2.1, 2.4× |
| rotated anisotropy ε=1e-2, θ=π/8, AIR | 8/85, 14/168, 32/401 | 8/93, 9/122, 13/185 | 0.9, 1.4, 2.2× |
| rotated anisotropy ε=1e-2, θ=π/8, RS direct interpolation | 96/911, fail, fail | 29/290, 33/367, 36/423 | 3.2×, rescued, rescued |
| rotated anisotropy ε=1e-4, θ=π/4, RS direct interpolation | 10/105, 14/155, 25/280 | 12/107, 13/128, 13/135 | 1.0, 1.2, 2.1× |
| curved transport, RS | 7/92, 8/111, 12/177 | 4/47, 5/68, 5/72 | 2.0, 1.6, 2.5× |
| stagnation transport, RS | 6/86, 8/122, 11/162 | 4/46, 4/52, 5/69 | 1.9, 2.3, 2.3× |
| constant-wind convection–diffusion ε=1e-4, RS | 3/41, 4/61, 6/86 | 3/27, 4/42, 4/44 | 1.5, 1.5, 2.0× |
| recirculating convection–diffusion ε=1e-4, RS | 71/895, fail, fail | 6/58, 7/78, 23/278 | 15.6×, rescued, rescued |

Limits at m = 128:
- **Recirculating convection–diffusion:** the twin's cycles grow (7 → 23). It still converges where RS fails, but it is now 3× dearer than AIR (21/305 vs 7/101).
- **Rotated anisotropy ε=1e-4, θ=π/8, RS:** both E and the twin fail.
- **Heat flux with classical RS:** the twin becomes cheaper only at m = 128 (1.27×).

## Strongest cases up to m=256 (figure `latex/figures/emap_strongest_cases.pdf`)

`emap_cases.py` -> `results_emap_cases.jsonl` -> `emap_cases_plotdata.py` -> `latex/pgfplots/emap_cases.tex`.
Default twin rung `tw E k2 R1 post`, maxit 150, tol 1e-8 (relative residual), strict WU. Cycles / WU:

| case | m=32 | 64 | 128 | 256 |
|---|---|---|---|---|
| heat flux eps=1e-6, AIR: E | 36/466 | 49/756 | 52/863 | cap 150 (7.9e-8) / 2585 |
| twin | 13/167 | 13/189 | 14/215 | 15/234 |
| aligned aniso eps=1e-4, AIR: E | 14/192 | 22/361 | 85/1562 | diverges |
| twin | 9/115 | 10/149 | 19/292 | diverges |
| rotated aniso eps=1e-2 pi/8, RS: E | 40/464 | 53/662 | 62/802 | 66/867 |
| twin | 27/281 | 27/315 | 27/332 | 27/341 |
| stagnation transport, RS: E | 6/86 | 8/122 | 11/162 | 20/291 |
| twin | 4/46 | 4/52 | 5/69 | 5/72 |

Heat flux, rotated anisotropy and stagnation transport: twin cycle counts flat in m, gains 3.5x/>11x, 2.5x and 4.0x at m=256.
Aligned anisotropy with AIR: the base AIR itself diverges at m=256 and the twin inherits it, so this case is not robust.

## Non-injective duals (negative result)

The twins above all use the injection dual P0^dag = [0 I] (for CF methods), so Q has zero C-rows and M' = F-relaxation.
Test of genuinely non-injective duals (`emap.dual_cf`, `emap_duals.py` -> `results_emap_duals.jsonl`):
with P = [W; I], any sparse Z gives the exact left inverse P0^dag = [Z, I - Z W];
`ls`: Z = diag(I + W^T W)^-1 W^T (~(P^T P)^-1 P^T), `pg`: Z = diag(RP)^-1 R_F (~(RP)^-1 R; = ls for RS).
Then (QY)_C = -Z(Y_F - W Y_C) != 0 and the twin smoother is x += d - P(Z d_F), d = M_F r.
`reproj`: re-apply Q after each truncation so P0^dag P' = I exactly; `nodrop`: no truncation at all.
Rung otherwise `tw E k2 R1 post`. Cycles/WU (oc = operator complexity), maxit 150:

| case | m | E | twin inj | twin ls | twin pg | twin ls reproj | twin pg reproj | twin ls nodrop | twin pg nodrop |
|---|---|---|---|---|---|---|---|---|---|
| heatflux_air | 32 | 36/466 (oc 4.3) | 13/167 (oc 4.2) | 14/282 (oc 5.5) | 19/521 (oc 6.4) | 13/344 (oc 7.1) | fail (oc 12.8) | 13/1831 (oc 22.3) | 13/2853 (oc 34.4) |
| heatflux_air | 64 | 49/756 (oc 5.1) | 13/189 (oc 4.7) | 17/394 (oc 6.5) | NaN | 17/535 (oc 8.6) | fail (oc 19.6) | 18/5670 (oc 48.4) | fail (oc 80.2) |
| aniso_air | 32 | 14/192 (oc 4.5) | 9/115 (oc 4.1) | fail (oc 4.8) | fail (oc 5.9) | 12/288 (oc 5.6) | fail (oc 12.5) | 10/1499 (oc 22.7) | 13/3217 (oc 39.5) |
| aniso_air | 64 | 22/361 (oc 5.5) | 10/149 (oc 4.9) | fail (oc 5.8) | NaN | fail (oc 7.0) | fail (oc 18.4) | 16/5770 (oc 55.0) | 13/8578 (oc 94.2) |
| aniso_rs | 32 | 40/464 (oc 2.0) | 27/281 (oc 2.9) | fail (oc 3.0) | fail (oc 3.0) | 66/2704 (oc 6.0) | 67/2746 (oc 6.0) | 26/3007 (oc 16.1) | 26/3007 (oc 16.1) |
| aniso_rs | 64 | 53/662 (oc 2.1) | 27/315 (oc 3.2) | fail (oc 3.7) | fail (oc 3.7) | fail (oc 9.2) | fail (oc 9.2) | 27/7538 (oc 35.9) | 27/7538 (oc 35.9) |
| stag_rs | 32 | 6/86 (oc 2.0) | 4/46 (oc 2.1) | 6/123 (oc 2.9) | 6/123 (oc 2.9) | 5/143 (oc 3.9) | 5/143 (oc 3.9) | 5/242 (oc 5.8) | 5/243 (oc 5.8) |
| stag_rs | 64 | 8/122 (oc 2.1) | 4/52 (oc 2.4) | fail (oc 3.4) | fail (oc 3.5) | 114/4253 (oc 5.4) | 114/4252 (oc 5.4) | 103/10565 (oc 12.5) | 103/10504 (oc 12.4) |

- Truncation (drop 0.05) breaks biorthogonality (||P0^dag P' - I||_max ~ 0.07-0.13) and the twin diverges on 3 of 4 cases.
- Re-projection restores it to machine precision, but fills P' (oc up to 9) and is never better than injection.
- Without truncation (exact flow) cycle counts at best equal the injection twin (13 vs 13, 26-27 vs 27), oc explodes
  (16-94) and grows with m; on stagnation transport it degrades to 103 cycles at m=64. So the loss is not truncation.
- pg with AIR's R gives zero diagonals in RP (NaN) or diverges.
- Interpretation: the twin's convergence is governed by relaxation on range(Q), Q^dag M A Q. With the injection dual
  Q = [I; 0] and this is M_ff A_ff, the F-relaxation the CF splitting was built for; Z tilts range(Q) into C-components
  that M_F does not damp.  For CF methods the injection dual is the right one, not merely the cheap one.
- Small run-to-run differences (e.g. heat flux pg m=32: 19 vs 21 cycles) come from the randomized spectral-radius
  estimate that sets wf; the injection twins reproduce exactly.
