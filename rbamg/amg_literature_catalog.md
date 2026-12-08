# AMG literature catalogue for the E → E′ study (arXiv, 2016–2026)

Source: arXiv API. I took every abstract mentioning multigrid since 2016 (1,185 papers) and filtered them to 338 that are AMG-relevant (`amg_literature_arxiv.json`, which records family and method tags per paper). Below are the scalar problem families that can be reproduced as sparse matrices at small sizes. Each lists representative recent papers, the literature methods E used on it, and the parameter ranges to sweep.

| # | family | representative arXiv papers | literature E | sweep parameters |
|---|---|---|---|---|
| F1 | rotated anisotropic diffusion | 1610.03154 (root-node AMG), 2602.05686 (SA, heterogeneous/anisotropic), 2601.20119 (SA on stretched meshes) | RS, SA, root-node, energy-min SA | ε ∈ {1, 1e-2, 1e-4}, θ ∈ {0, π/8, π/4}, n ∈ {32², 64²} |
| F2 | high-contrast / jumping coefficients | 2602.05686, 2005.01275 (local spectral coarsening), 2606.04864 | RS, SA | contrast ∈ {1e2, 1e4, 1e6}, layout ∈ {checkerboard, layered, lognormal} |
| F3 | convection–diffusion | 2307.00229 (constrained ℓAIR), 2401.11146 (generalized optimal AMG theory, nonsymmetric) | AIR, RS, SA | Péclet ∈ {1, 1e2, 1e4}, wind ∈ {constant, recirculating} |
| F4 | upwind / DG transport (single direction of S_N) | 1910.11463 (parallel AIR for S_N), 2301.05521 (AIRG), 2408.08262 (reduction for Boltzmann) | AIR (ℓAIR distance 1/2), RS | angle, curved wind, upwind-FD vs. upwind DG(p=1) |
| F5 | highly anisotropic heat flux (magnetized plasma) | 2301.13351 (AIR for anisotropic heat flux), 2210.16442 | AIR, RS | anisotropy ratio ∈ {1e3, 1e6, 1e9}, field-line geometry |
| F6 | space–time all-at-once (heat, advection) | 2203.13382, 2209.06916, 2208.01526 (MGRIT for advection) | MGR/MGRIT (F-relaxation + injection), space–time AIR | CFL ∈ {0.5, 1, 4}, implicit Euler / BDF2, diffusion vs advection |
| F7 | graph Laplacians | 2509.09023 (adaptive AMG near-null space), 2612.07698 | aggregation SA, RS | random geometric, Delaunay, scale-free graphs |
| F8 | shifted Laplacian (Helmholtz preconditioner) | 2401.11146 (indefinite) | SA, RS (complex shift) | shift β ∈ {0.5, 1}, k h ∈ {0.3, 0.6} |
| F9 | Markov chains (done; `results_markov.md`) | 1402.4005 (bootstrap AMG); SAM and MLA (SISC 2008/2010, not on arXiv) | SAM, MLA, bootstrap AMG | tandem / lattice / planar / drift |

Families left out for now: systems PDEs (elasticity, Stokes, Maxwell, H(div)/H(curl)), which need block or nodal methods, and GPU/performance papers, which have no new problem families.

## The E → E′ ladder (Theory of Relaxation-Based AMG, arXiv:2603.26513)

For a literature method E with transfer operators P, R and relaxation T = I − M A:
1. **E (Markovian):** I − P(R Â P)⁻¹ R Â T^k, the method as published.
2. **Injection start (4.2) and first flow step (4.3):** W = Σ_ℓ T_ff^ℓ T_fc, on E's C-points or aggregate roots.
3. **Flow of E's own P (4.5):** P_{τ+1} = Σ_{ℓ=0}^{k} (Q_τ T)^ℓ P_τ, with a fixed dual P₀† (P₀† P₀ = I) and Q_τ = I − P_τ P₀†.
4. **Left flow of R towards R Â Q = 0 (3.4).**
5. **Non-Markovian propagator (3.9):** P′ in the coarse operator, and compatible relaxation Q(Q†TQ)^kQ† as the smoother.

Each rung reuses E's smoother and E's coarsening on every level. Total WU to 1e-8 is measured under the strict work rule.
