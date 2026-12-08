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

## m = 32 (n ≈ 1,000), 29 problem settings × 5 methods (RS classical/direct interpolation, SA, AIR, root-node)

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

Full table: `results_emap_m32.md`. Data: `results_emap_sweep_m32.jsonl`.
