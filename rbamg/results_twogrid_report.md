# Two-grid E vs E′ — overnight report

E is a literature AMG method (pyamg two-level hierarchy, exact coarse solve): RS, RS-direct, AIR, SA, UA, PW.
E′ = E(P̃, R̃, M) is its relaxation-based twin. It keeps E's coarse/fine split ℂⁿ = 𝒞 ⊕ ℱ and replaces the transfers and the smoother.
The split is the 𝒞/ℱ injection complement, or the root complement r0 for aggregation.

## 0. Notation (as in *Relaxation-Based Construction of Algebraic Multigrid Methods*)
| symbol | meaning |
|---|---|
| A x = b, n = n_c + n_f | linear system; n_c coarse, n_f fine (complement) dimensions |
| x^{(ℓ+1)} = x^{(ℓ)} + M r^{(ℓ)}, k | relaxation with preconditioner M; k relaxation steps |
| Â = MA, T = I − Â | relaxation operator and error propagator |
| P, R; A_σ = RÂP (RAP for Â = A) | prolongation, restriction, Petrov–Galerkin coarse operator |
| [P Q], [P̄; Q̄] = [P Q]⁻¹ | basis of ℂⁿ and its dual blocks: P̄P = I, Q̄Q = I, P̄Q = 0, Q̄P = 0 |
| e = P e_σ + Q e_φ | coarse and fine error components |
| P₀, Q₀, P₀^†, Q₀^† | canonical injections; R₀ = injection restriction; T = [T_cc T_cf; T_fc T_ff] and so on |
| 𝒬 = I − P P̄ | complementary projector of the semi-Markovian cycle |
| Q̄TQ | compatible-relaxation (CR) operator; its rate ρ(Q̄TQ) |
| R Â Q = 0 | condition (RAQ): ideal restriction / Markovian coarse equation |
| P_τ, flow time τ | flow P_{τ+1} = Σ_{ℓ=0}^{k} (𝒬_τ T)^ℓ P_τ, with stationary dual P̄_τ = P₀^†, so 𝒬_τ = I − P_τ P₀^† |
| Π_Â = I − Q(Q̄ÂQ)⁻¹Q̄Â | k → ∞ limit of one flow step: P_{τ+1} = Π_Â P_τ |
| P̃ = Π_Â P, R̃ = R(I − ÂQ(Q̄ÂQ)⁻¹Q̄) | effective transfers of the complete scheme; A_σ = RÂP̃ = R̃ÂP |
| e_TG | two-level error propagator; semi-Markovian e_TG = Q(Q̄TQ)^k Q̄ |
| ρ′, ρ_E | spectral radius of the two-grid E′ and E propagators |

How this maps to the code:
* The transfers use Â = A, i.e. M = I in Π_Â. For a block upper-triangular M (GS-type), (Q̄ÂQ)⁻¹Q̄Â = (Q̄AQ)⁻¹Q̄A, so this is no restriction.
* Q̄ means the test operator used with Q, which is Qᵀ in the code.
  - For the 𝒞/ℱ injection, Qᵀ = Q₀^† is the exact dual.
  - For the aggregation root complement, Qᵀ is not the dual of [P Q]. Every "Q̄" formula below is then meant with Qᵀ.
* Level index in §7: superscript [l], so A^{[0]} = A and A^{[l+1]} = A_σ^{[l]}. (ℓ is the relaxation-step index, as in the paper.)
* The coarse-filter tolerance is τ, as in the paper's numerics. The number of flow steps is N_τ, so flow time runs τ = 0 … N_τ.
* Each N_τ step is one paper flow step with k = 1 and M = Q N Q̄ (complement relaxation, see §2): P_τ + 𝒬_τ T P_τ = P_τ − Q N Q̄ A P_τ, because 𝒬_τ Q = Q.

## 1. Objects
* Q: complement basis.
  - 𝒞/ℱ: Q = Q₀, the ℱ-injection.
  - Aggregation r0: unit vectors at non-root points, plus root differences.
  - Q̄AQ (= A_ff for 𝒞/ℱ).
* Effective (k → ∞) transfers: P̃ = Π_A P₀ = (I − Q(Q̄AQ)⁻¹Q̄A)P₀ and R̃ = R₀(I − AQ(Q̄AQ)⁻¹Q̄).
  - They satisfy Q̄AP̃ = 0 (the invariant-subspace condition) and R̃AQ = 0 (condition RAQ).
  - For 𝒞/ℱ, P̃ = [I; W_ideal] with W_ideal = −A_ff⁻¹A_fc, and R̃ is the ideal restriction [I  −A_cf A_ff⁻¹].
* P̄: local coarse functional with P̄Q = 0 and P̄P₀ = I (𝒞/ℱ: P₀^†, injection).
  - It stays valid for every P = P₀ + QY, hence it is stationary under the flow.
* Coarse correction I − P(RAP)⁻¹RA, with A_σ = RAP.

## 2. Key identity (exact transfers)
Take complement relaxation x ← x + Q N Q̄ (b − Ax), i.e. M = QNQ̄ and T = I − QNQ̄A. Then:
* the CR operator is Q̄TQ = I − N Q̄AQ;
* in the basis [P̃ Q], the coarse correction with (P̃, R̃) is diag(0, I);
* the relaxation is diag(I, Q̄TQ).

So ρ(E′) = ρ(Q̄T_post Q · Q̄T_pre Q). This is the semi-Markovian propagator e_TG = Q(Q̄TQ)^k Q̄, since R̃AQ = 0.
With effective transfers, **only the CR operator matters**, and this drove every fix below.

Check: q-smoother ff|ff; ρ of the full n-dim two-grid vs ρ((Q̄TQ)⁴) computed on the n_f-dim fine space alone.
| problem, method | full two-grid | (Q̄TQ)⁴ |
|---|---|---|
| heat flux, RS | 0.0136 | 0.0136 |
| aniso θ=.39, PW | 0.0021 | 0.0021 |
| rgg, SA | 0.5902 | 0.5902 |
| recirc, RS | 0.0000 | 0.0000 |
| heatflux3d, PW | 0.1363 | 0.1372 |
| checker 1e6, UA | 0.1806 | 0.1806 |

## 3. Smoothers (each fixed per method / symmetry of A, never per problem)
| symbol | sweep | meaning |
|---|---|---|
| q | M = Q N_B Q̄, N_B = line-block GS on Q̄AQ | blocks = chains of mutually strong couplings (≤ 2 strongest neighbours per point); stays in range Q |
| p | 𝒬 M_B with 𝒬 = I − P̃P̄, M_B = line-block GS on A | the paper's projected smoother |
| a | M_B on A, unprojected | stable with inexact P |
| c / C | projected / plain 𝒞-point line GS | AIR's C-relaxation |

Why two same-direction sweeps (ff) instead of fb:
* For 2-cyclic A_ff (5-point stencils), forward GS = (red, black) updates, and updating a colour twice in a row is the same as once.
* So fb = RBR ≈ one GS sweep (ρ_J²), while ff = RBRB (ρ_J⁴).
* Check (AIR, convdiff ε=1e-2): ρ_fb = 0.0547, ρ_ff = 0.0030 ≈ 0.0547².
* Forward and backward pairs give the same ρ (no wind information is used).

## 4. Exact-transfer results (`results_twogrid_final.md`)
Rules: RS/RSd → symmetric A: p,p | p,p, nonsymmetric: q,q | q,q ; AIR → post q,q,c (cost 2n_f+n_c = AIR's FFC) ; SA/UA/PW → symmetric A: √diag-weighted complement
(P̄_a = w_aᵀ, w = diag(A)^½, Q = span{e_j − (w_j/w_r)e_r}), p,p|p,p ; nonsymmetric: root complement r0, p,q_b|q_b,p.
E_best = E with the best of {as shipped, point GS ff, line-block GS, full-A line GS}: the matched-smoother baseline.

| set | pairs | vs E: better/tie/worse | vs E_best: better/tie/worse | non-trivial wins (E_best ≥ 0.2, E′ ≤ E_best/2) |
|---|---|---|---|---|
| 2D m=32 | 174 | 143 / 30 / 1 | 131 / 42 / 1 | 66 |
| 3D m=12 | 66 | 64 / 2 / 0 | 57 / 9 / 0 | 27 |

2D at m = 64 (n = 4096, `results_twogrid_final_m64_summary.txt`), same final rules: vs E_best better 132, tie 41, worse 1
(SA convdiff const ε=1e-2: 0.045 → 0.060), worse than E as shipped 0, non-trivial wins 81 (66 at m = 32: the gap grows with refinement).

3D at m = 16 (n = 4096, `results_twogrid_final_m16_3d_summary.txt`), same final rules: E′ vs E_best better 57, tie 9, worse 0;
e.g. heatflux3d RS 0.82 → 0.086, PW 0.72 → 0.034; convdiff3d recirc RS 0.59 → 0.000; jump3d SA 0.996 → 0.033; rot3d RS 0.41 → 0.047.

Weighted complement vs root complement (symmetric aggregation pairs): better on 30/45 (2D) and 20/27 (3D), geo-mean ρ
ratio 0.59 / 0.54, 0 losses vs E_best; e.g. jump3d SA 0.30 → 0.033, layers 1e6 PW 0.114 → 0.018, aniso θ=.79 SA 0.21 → 0.10.
It is worse on nonsymmetric convection (3D convdiff), hence r0 there.

Best-vs-best (E′ also allowed the best of its own smoother options per problem, exactly as E_best is): 2D m=32 better 132,
tie 42, worse 0; 3D m=12 better 58, tie 8, worse 0.

Only loss (fixed rules): SA, convdiff const ε=1e-2: E_best 0.020 (E with forward GS, which here is the downwind ordering) vs E′ 0.044.

Mesh dependence (`results_twogrid_meshdep.jsonl`), m = 32 → 48 → 64: E degrades, E′ flat, e.g.
heat flux RS 0.31→0.41→0.50 vs 0.014→0.022→0.025; aniso θ=.39 SA 0.82→0.87→0.89 vs 0.030→0.031→0.035;
recirc ε=1e-4 PW 0.32→0.37→0.41 vs 0.015→0.028→0.016; checker 1e6 SA 1.00 vs 0.06–0.10.

Hard-pair table (134 pairs with ρ_E ≥ 0.2 at 2D m=64 / 3D m=16, exact and sparse E′): `results_twogrid_hard_table.md`.
Figure: `latex/figures/twogrid_scatter.{png,pdf}` — ρ(E′) vs ρ(E_best), all 240 pairs at 2D m=64 / 3D m=16.

## 5. Sparse transfers (`results_twogrid_sparse2_summary.txt`)
P̃ is dense; the flow P_{τ+1} = P_τ − Q N_B Q̄ A P_τ (paper flow with k = 1, M = Q N_B Q̄; N_B symmetric line-block GS on Q̄AQ), started from E's own P_E for 𝒞/ℱ
(N_τ = 1) or from the tentative P_tent for aggregation (N_τ = 2), entries < 5% of the column max dropped on non-core rows with **row-sum rescaling**
(keeps P̄P = I and the near-kernel), R = Pᵀ for symmetric A (AIR keeps its own R_E: dropping R destroys R̃AQ ≈ 0).
Projected sweeps are unstable once P_τ ≠ P̃ (𝒬 = I − P_τP̄ is an oblique, non-A-stable projector): sparse rules use only a and q
sweeps (symmetric order for symmetric A) and C-relaxation for AIR.

| set | pairs | vs E | vs E_best | non-trivial wins | median nnz/col P_τ vs E's P |
|---|---|---|---|---|---|
| 2D m=32 | 174 | 142 / 30 / 2 | 118 / 34 / 22 | 56 | 10.7 vs 4.6 |
| 3D m=12 | 66 | 61 / 5 / 0 | 51 / 10 / 5 | 13 | 10.9 vs 5.6 |

Examples: recirc ε=1e-4 RS 0.87 → 0.001 at equal width (3 vs 3); heat flux RSd 0.65 → 0.051 (8 vs 5);
rgg RS 0.43 → 0.056 (16 vs 8); aniso θ=.39 PW 0.86 → 0.12 (14 vs 4); checker 1e2 AIR 0.57 → 0.013 (4 vs 2).
Losses vs E_best are mostly small-ρ cases (≤ 0.07, where E_best uses a line smoother) plus SA aniso θ=.79 (0.37 → 0.42).

### Work-normalised (`results_twogrid_work_summary.txt`)
W = work per cycle in units of nnz(A) = smoothing sweeps + residual + (nnz P + nnz R + nnz A_σ)/nnz A; rate per work ρ^(1/W).
* median W: E 5.7, sparse E′ 6.7 (2D) / 5.7 vs 6.5 (3D); operator complexity 1.33 → 1.74 (2D), 1.44 → 1.96 (3D).
* problems with ρ_E ≥ 0.2: sparse E′ wins per unit work on 92/93 (2D) and 39/39 (3D); median gain in digits per unit work 3.5× (2D), 2.6× (3D).
* per-work losses are almost all cases where both E and E′ are exact (ρ ≈ 0) and E′ costs more per cycle; real ones: SA convdiff const ε=1e-2, SA recirc ε=1.

### Sparse mesh dependence (`results_twogrid_meshdep_sparse.jsonl`, fixed N_τ and drop), m = 32 → 48 → 64
heat flux RS 0.31→0.50 (E) vs 0.051→0.067→0.080; heat flux PW 0.72→0.87 vs 0.13→0.18→0.22; aniso θ=.39 PW 0.86→0.93 vs
0.12→0.14→0.16; recirc ε=1e-4 RS 0.87→0.96 vs 0.001→0.003→0.002; rgg PW 0.62→0.60 vs 0.105→0.085→0.089. Mild growth
of E′, much slower than E's. **Failure:** checker 1e6 with SA/PW at m ≥ 48 (sparse 0.98–1.00; dense E′ 0.10/0.17;
E itself 1.00/0.6). E's aggregates miss the per-square near-kernel; only exact Q-elimination recovers it, and any
truncation (column- or row-wise, with/without row-sum, pattern-restricted energy minimisation) loses it.

Negative: the √diag-weighted complement does **not** help sparse transfers: its Q̄AQ is poorly conditioned for the line-GS
flow (q-only smoothing 0.6–1.0), so N_τ = 1–2 flow steps stay far from P̃ (checker 0.999, rgg SA 0.66 even with dense-ish P);
sparse rules therefore keep the root complement r0.

### Sparse at 2D m=64 / 3D m=16 (fixed N_τ, drop 0.05)
vs E: better 137 / worse 2 (2D), 64 / 0 (3D); vs E_best: 120 / 19 (2D), 54 / 4 (3D); non-trivial 64 / 13; median nnz 11.7 vs 4.9.
The fixed drop 0.05 is too aggressive for some problems at m=64: lognormal 1e6 PW 0.72 (E 0.61) → 0.18 with drop 0.01 (25 nnz);
grid-aligned aniso SA 0.30 → 0.13 needs ~110 nnz/col (long-range weights along strong lines). No single drop rule fits all.

### Drop-tolerance sweep (`results_twogrid_sparse_drop_summary.txt`), 69 weak sparse cases (ρ′ ≥ 0.15), drop ∈ {0.05, 0.02, 0.01}
17/69 cases at least halve ρ′ with a smaller drop. Gains concentrate in 𝒞/ℱ, PW and AIR anisotropy at 20–30 nnz/col:
RS aniso θ=.39 ε=1e-2 0.22 → 0.026 (28 nnz); RS θ=.79 ε=1e-4 0.156 → 0.015 (12); PW θ=.79 0.26 → 0.025 (30); PW ε=1e-4 θ=.39 0.27 → 0.06;
AIR ε=1e-4 θ=.79 0.15 → 0.064; lognormal PW 0.72 → 0.18. SA/UA on rotated aniso, heat-flux, rgg, delaunay, layers and 3D are insensitive
(coarse-space limited: the exact-transfer rate is reached already). Checker 1e6 SA 0.98 → 0.63 at 37 nnz — still open.
3D SA aniso gets slightly worse with smaller drop (0.42 → 0.47): the row-sum rescale over more entries hurts there.

### Fixed rule v3 (`results_twogrid_sparse3_summary.txt`): N_τ = 2, drop 0.02 for RS/RSd/AIR/PW on every pair (SA/UA unchanged)
2D m=64, 116 pairs: v3 vs v2 better 34 / worse 15, median nnz/col 6.1 → 8.3; vs E 88/1; vs E_best 80/8 (v2: 78/10);
non-trivial wins (E_best ≥ 0.1, ρ′ ≤ E_best/2) 42 → 49. 3D m=16, 44 pairs: v3 vs v2 17/2; vs E 42/0; non-trivial 13 → 18.
By method, v3 vs v2 better/worse: RS 12/3, RSd 10/3, PW 20/6, AIR 9/5. AIR loses badly on grid-aligned aniso
(ε=1e-4: 0.28 → 0.58; ε=1e-2: 0.042 → 0.141), so the recommended fixed rule is v3 for RS/RSd/PW and v2 (N_τ = 1, drop 0.05) for AIR.
The losses that remain vs E_best are mostly AIR (E_blk with F-line blocks is very strong on aligned anisotropy) and rgg RS/RSd (still 4–5× better than E_best).

### Near-kernel-preserving rescale + 4 flow steps: v5 for SA/UA/PW (`results_twogrid_sparse5_summary.txt`)
Diagnosis (checker 1e6 SA, m=64): under A v = λ D v there are 18 island-constant modes at λ ≈ 10^-7.5. The exact flow captures them
(A-norm defect 0.31), drop 0.05 + row-sum does not (0.73). Cause: the row-sum rescale preserves P 1_c, but SA's tentative is normalised,
so the coarse representative of the near-kernel b = 1 is P̄1 = sqrt|agg| ≠ 1_c (P₀ P̄1 = 1 exactly). Rule v5: after each drop, rescale
non-core rows multiplicatively so (P P̄1)_i keeps its pre-drop value (for 𝒞/ℱ and PW P̄1 = 1_c, i.e. the old row sum), and use N_τ = 4 flow steps
(3D SA cases were flow-step limited: N_τ = 2 without any drop gives only 0.50 / 0.78). An additive min-norm version and multi-vector versions
(smoothed random candidates) were worse or unstable.
2D m=64, 87 pairs: vs v2 better 28 / worse 25 (losses all < 0.03 in ρ), vs E 75/1, non-trivial wins 42 → 47; same nnz (19.5).
3D m=16, 33 pairs: vs v2 15/7, vs E 33/0, non-trivial wins 13 → 21.
Largest gains (v2 → v5, E in brackets): checker 1e6 SA/UA 0.983 → 0.204 (1.000); lognormal 1e6 PW 0.717 → 0.190 (0.609);
layers 1e6 SA 0.210 → 0.109; jump3d 1e4 SA/UA 0.862 → 0.236 (0.996); aniso3d z 1e-4 SA 0.494 → 0.231 (0.833); convdiff ε=1 PW 0.070 → 0.027.
Remaining gap to the exact twin is a sparsity limit: grid-aligned aniso SA (exact 0.004, sparse 0.32) needs long-range weights along lines
that SA's square aggregates do not supply.

### RS/RSd with N_τ = 4 (v6, `results_twogrid_sparse6_summary.txt`): no gain — 𝒞/ℱ is drop-limited, not flow-limited
v6 (N_τ = 4, drop 0.05) vs v3 (N_τ = 2, drop 0.02): better 6 / worse 14 (2D), 1 / 7 (3D). v3 stays.

### Recommended fixed sparse rule (`results_twogrid_sparse_rec.md`)
RS/RSd v3, AIR v2, SA/UA/PW v5 — fixed per method, never per problem.
| set | pairs | vs E better/tie/worse | vs E_best better/tie/worse | non-trivial wins | median nnz/col | median ρ: E / E_best / sparse E′ / exact E′ |
|---|---|---|---|---|---|---|
| 2D m=64 | 174 | 138 / 35 / 1 | 121 / 35 / 18 | 73 | 12.8 | 0.335 / 0.142 / 0.042 / 0.004 |
| 3D m=16 | 66 | 64 / 2 / 0 | 53 / 9 / 4 | 31 | 11.9 | 0.433 / 0.192 / 0.043 / 0.009 |
The 18 + 4 losses vs E_best are mostly cases where E_blk (line GS) on grid-aligned anisotropy or E_ff on advection
already reaches ≤ 0.02, plus grid-aligned SA/UA (coarse-space/sparsity limit above).

### Work-normalised, recommended rule (`results_twogrid_work_rec_summary.txt`), rate ρ^(1/W)
2D m=64: better per work 142 / worse 32 of 174; on all 95 pairs with ρ_E ≥ 0.2 the twin is better per work (median 4.5× more digits per unit work, min 1.11×).
3D m=16: 63 / 1 of 66; all 39 pairs with ρ_E ≥ 0.2 better (median 3.3×, min 1.61×). Every per-work loss has ρ_E ≤ 0.15 (29 of 33 have ρ_E < 0.1):
E is already fast there and the twin's extra P/R/A_σ nnz (median W 6.9 vs 5.7) is not repaid.

### AIR with a flowed sparse R (v7, `results_twogrid_sparse7_summary.txt`)
Diagnosis (aniso ε=1e-4 θ=0, m=64): the sparse P (6 nnz/col) is not the bottleneck — with exact R̃ it gives 0.025 (exact twin 0.026);
with R_E it gives 0.28–0.58. ‖R_E A Q‖ = 0.020 vs 0 for R̃, though R_E and R̃ differ by only 1.7 %. v7: R flowed like P (N_τ^R = 1),
drop 0.01, NO row-sum (the earlier "dropping R breaks AIR" was the row-sum rescale) → ‖R A Q‖ 0.012, 8.8 nnz/row (R_E 11.7), ρ 0.039.
2D m=64, 29 problems: v7 vs v2 better 11 / worse 1; vs E_best 15/1 (v2 11/5); non-trivial wins 6 → 11
(e.g. aniso ε=1e-4 θ=.79 0.151 → 0.045, heat flux 0.109 → 0.045, delaunay 0.077 → 0.040, isotropic 0.213 → 0.103 at 35 nnz/row R).
3D m=16, 11 problems: 2/2 — aniso3d rot gets worse (0.039 → 0.067/0.088) with R at half R_E's nnz; heatflux3d improves 0.080 → 0.055.
Rule: AIR v7 in 2D; mixed in 3D (kept as is, reported both).

### Smoother check (v8, `results_twogrid_sparse8_summary.txt`): complement sweeps are needed — negative for pure line GS
Same v5 transfers, smoother aq (a f, q f | q b, a b) vs aa (line-block GS on A only): aa better 11 / worse 55 (2D), 2 / 23 (3D);
median ρ 0.104 → 0.160 (2D). aa wins only on grid-aligned aniso SA/UA (0.323 → 0.222) and rgg SA/UA. aq stays.

### AIR v9 (`results_twogrid_sparse9_summary.txt`): flowed R with an R_E row budget — adopted
v7's R lost in 3D rotated aniso because drop 0.01 halved R's nnz (19.7 vs 39.7 for R_E). v9 keeps, per row of R, the union of
entries above 0.01·column max and the nnz(R_E row) largest ones. 2D: v9 vs v2 13/1, vs v7 5/0; 3D: vs v2 5/0, vs v7 4/0.
3D aniso rot 0.039 (R_E) → 0.033 at equal nnz; heatflux3d 0.080 → 0.040; 2D aniso ε=1e-4 0.281 → 0.036. AIR rule = v9 in 2D and 3D.

### Grid-aligned aniso with SA/UA — remains open (coarse-space limit of E's aggregates)
Tried: smaller drop (0.01: 0.134 at 111 nnz/col), energy-scaled drop, flow from P_E (0.19; drop 0.02 0.11 at 66 nnz), pure line-GS smoother
(0.222), per-column budget = nnz(P_E column) unioned with the threshold (0.306 at 33 nnz; 2× budget 0.219 at 46 nnz). Exact twin 0.004,
E_best 0.119. The harmonic weights decay slowly along strong lines, so a sparse P needs ~a line length per column; SA's square
aggregates are not aligned with the anisotropy. Fixing this means changing E's aggregation, outside E → E′.

### Ideas from Brandt–Livne (multilevel stochastic optimization draft) — tested, negative
(a) Bootstrap: slowest modes of the sparse two-grid map (subspace iteration, r = 4–8) as test vectors, ridge-LS refit of P on its pattern
(x_i = argmin Σ_v (v_i − x·(P̄v)_J)² + λ‖x − p_i‖², plus the P̄1 constraint), 3 rounds: aligned aniso SA 0.323 → 0.38–0.50.
(b) Relaxed test vectors (50–200 sym-GS sweeps on Ax = 0, r = 8–16), same ridge fit: aligned aniso 0.323 → 0.37–0.45;
checker 1e6 SA 0.204 → 0.23–0.36. More ridge (less change) is always less bad: the Euclidean LS fit fights the energy-optimality the
flow already provides (P̃ is the A-orthogonal choice; their mock cycle / HCR corresponds to our identity ρ(E′) = ρ(Q̄TQ)).

## 6. Caveats
* Two-grid only, exact coarse solve; ρ by power iteration (300 its).
* Sparse E′ transfers are ~2.3× wider than E's (cost included in the work-normalised rates above). The multilevel recursion is in §7.
* The smoother rules were chosen after seeing results on this problem set (fixed per method/symmetry, but not blind).

## Mock-cycle sparsity budget (complete, 240 pairs)

Rule: ρ(Q̄TQ) = CR rate of the complement sweeps on Q̄AQ (Brandt's mock cycle). Target = max(2 ρ(Q̄TQ), 0.05). Halve drop until the target is met or nnz exceeds 3x the start.

| | 2D m=64 (174) | 3D m=16 (66) |
|---|---|---|
| budget increased | 15 | 4 |
| adaptive vs fixed (better/same/worse) | 15/159/0 | 4/62/0 |
| vs E (fixed = adaptive) | 139/34/1 | 64/2/0 |
| vs E_best (fixed = adaptive) | 125/35/14 | 54/9/3 |
| hard pairs reduced 10x: fixed -> adaptive | 20 -> 27 (of 94) | 4 -> 4 (of 39) |
| geo-mean reduction on hard pairs | 5.8 -> 7.2 | 4.4 -> 4.6 |
| nnz/col on adapted pairs | 30 -> 46 | 31 -> 67 |
| per-work gain on adapted pairs (median, approx.) | 1.39 | 1.06 |
| corr(log ρ(Q̄TQ), log exact twin) | 0.82 | 0.86 |

Takeaways: the budget never hurts and flags exactly the pairs where sparsity was the bottleneck. The big 2D wins are PW and RS anisotropic, e.g. 0.378 -> 0.025. The win/loss counts against E and E_best do not change, and the 14 E_best losses remain. SA/UA aligned aniso improves 0.32 -> 0.20 but stays behind E_best (0.12). In 3D the rate improves but doubling the nnz roughly cancels it per work. ρ(Q̄TQ) is a cheap, reliable predictor of the exact-limit rate.


## 7. Multilevel E′ (`ml_twin.py`, paper section `latex/sec_rbamg.tex`) — status after the code audit (2026-12-10)

### Configuration (fixed, not tuned per problem)
* Per level: the two-level setup of E on A^{[l]}, then the transfers of §5 (fixed rule per method), local O(n) flow (column clusters of ≈48,
  BFS subdomains, radius doubled until the ring values are < 0.1·drop·colmax), A^{[l+1]} = A_σ^{[l]} = R^{[l]}A^{[l]}P^{[l]}, then the coarse filter.
* Coarse filter: drop a_ij if |a_ij| < τ·min(m_i, m_j), m_i = max_{k≠i}|a_ik|. Symmetric levels: path rerouting through a common
  neighbour (filtered ⪯ unfiltered A_σ, row sums kept). Nonsymmetric levels: row i's dropped mass goes to its strong couplings (|a_ik| ≥ m_i/4) in
  proportion to |a_ik|.
* `twin_auto`: τ = .005 → .001 → 0; ρ̂ from 15 cycles, (‖e15‖/‖e5‖)^{1/10}; accept the first with ρ̂ ≤ 0.3, else the least estimated
  work W·ln1e-8/ln ρ̂. Level 0 is shared between candidates.
* Work W per V-cycle (WU = nnz(A_0) multiply-adds): residual + transfers + sweeps, each sweep counted as an in-place block-GS step,
  c = nnz(M) − nnz(D) + nnz(L_D) + nnz(U_D) − n_M (`ml_twin.sweep_cost`). The old count (1·nnz(A^{[l]}) per sweep) is kept as `Wnom`,
  and what the Python code actually executes as `Wexec` (see the audit, item A1).

### Current results (own problems, `results_ml_twin_m128.jsonl`, `results_ml_twin_on_m128_fauto.jsonl`, `results_wops_m128.jsonl`)
| n = 128², 24 E→E′ pairs | value |
|---|---|
| ρ better than ML-E_best | 24/24; median 0.91 → 0.18 (≈ 20× more digits per cycle) |
| ML-E_best / twin not converged in 200 cycles | 9 / 1 (SA checker 1e6, where nothing converges) |
| WU to 1e-8 better | 23/24; median ratio 0.09, geometric mean 0.13 |
| median W per cycle | twin 12.4, ML-E 8.2 |
| with effective factors (1e-8)^{1/its} instead of ρ | 23/24 better, ≈ 20× digits per cycle (robust to non-normal transients) |

Scaling, n = 32² … 256² (`results_ml_scaling*.jsonl`, `results_wops_scaling.jsonl`, `results_setup_time.jsonl`):
| problem | cycles | WU exp. | oc exp. | setup-time exp. |
|---|---|---|---|---|
| RS Poisson / PW Poisson | 6→6 / 7→7 | 0.04 / 0.03 | 0.03 / 0.02 | 1.03 / 1.07 |
| RS recirc ε=1e-4 | 4→9 | 0.25 | 0.05 | 1.12 |
| RS aniso 1e-4, θ=.39 (unfiltered at large n) | 13→8 | 0.05 | 0.20 | 1.36 |
| RSd heat flux | 6→8 | 0.09 | 0.02 | 1.12 |
| AIR checker 1e2 (unfiltered at large n) | 9→8 | 0.01 | 0.08 | 1.14 |
| AIR aniso (unfiltered at 256²) | 6→11 | 0.29 | 0.15 | 1.31 |
| SA aniso 1e-2 | 10→19 | 0.16 | 0.01 | 1.22 |
| UA lognormal | 12→12 | 0.02 | 0.01 | 1.12 |
| PW recirc ε=1 | 6→7 | 0.07 | 0.03 | 1.08 |

History (n = 256², `latex/data/hist_*.dat`): the twin reaches 1e-10 within 140–280 WU on all six problems. After 1000 WU the pyamg
hierarchies stand between 3e-3 and 6e-7; on AIR checker every pyamg variant diverges.

### Own vs pyamg-library assembly (`problems_pyamg.py`, `lib_compare.py` → `results_lib_compare.txt`)
P1 FE (`gallery.fem.gradgradform`) for the jump problems, `stencil_grid` for constant convection–diffusion (identical matrix),
`advection_2d` for transport (constant wind: **not** the same problem, the sign(y) jump is gone).
| | n = 64² own / lib | n = 128² own / lib |
|---|---|---|
| ρ better (of 10) | 10 / 7 | 10 / 8 |
| WU better (of 10) | 10 / 7 | 9 / 8 |
| median WU ratio | 0.19 / 0.37 | 0.15 / 0.23 |

The 5-point FV checkerboard leaves high-coefficient blocks that touch only at corners uncoupled (islands with a near-kernel each), which
makes the pyamg baselines look bad. With P1 FE, AIR is good (≈10 cycles), and the twin's advantage on AIR roughly disappears (ratio
0.8–1.0). The scaling of the two library problems is flat (WU exponent 0.01–0.04).

### Code audit: bugs found and fixed
| # | bug | effect | fix / status |
|---|---|---|---|
| A1 | Twin work "undercounted ×1.3–1.65" — **retracted.** That factor measured our Python execution: `splu` of the block-lower matrix L_B fills, L_IJ = A_IJ U_JJ⁻¹ (dense upper triangle per tridiagonal block, ×8 on rotated aniso) | the algorithm's in-place cost is −14 … +4 % of the nominal count; the published WU stand | `sweep_cost` model; `Wexec` kept to show the implementation overhead |
| A2 | `strong_labels`: `np.flatnonzero(lab == c)` per component → O(n·nc) = O(n²) | setup exponent 1.1–1.4 was this, not "radius doubling" as the text claimed | argsort grouping, identical labels; setup at 512² 81 s → 39 s |
| A3 | `flow_local`: scipy minor-axis fancy indexing (`M[Sq][:, Sq]`, …) allocates O(n) per cluster → O(n²) | superlinear setup | `_sub` extractor with a reusable lookup, identical P/R (≤3e-15) |
| A4 | Coarse filter drop rule τ√(m_i m_j) | next to a contrast-c jump it drops entries up to τ√c·m_i (measured: 9% of the row at c=1e2, the row's largest coupling at c=1e6) | τ·min(m_i, m_j) |
| A5 | Nonsymmetric lumping weights a_ik/Σa_ik | unbounded for mixed-sign strong couplings: up to 4.8 on AIR aniso, also heat flux; filtered AIR aniso at 256² needed 36 cycles | weights |a_ik|/Σ|a_ik| (bit-identical where signs agree): 36 → 18 cycles |
| A6 | Lognormal field redrawn on every m×m grid | the scaling problem changed with n; realised contrast 482 → 1340 | one 1024² reference field sampled at cell centres, max/min ≈ 530 for all m; results essentially unchanged |
| A7 | History figure: "ML-E_best" excluded ML-E; the first fix extrapolated late rates and misranked | RS recirc showed a "best" worse than ML-E | work to 1e-8, else error at 1000 WU; ML-E included |
| A8 | `ml_work`: AIR blk/ff charged for C sweeps they don't do | baselines overcounted ≈12% | fixed |
| A9 | `twin_auto` returned the min-work candidate even after an accept (docstring: first accepted) | never triggered | fixed |
| A10 | `measure()` returned its = maxit when unconverged | indistinguishable from converging at 200 | returns None |
| A11 | `rho_estimate` returned NaN for an exact cycle (0/0) | the selector would reject a perfect candidate | returns 0 |
| A12 | Section text | "unit square" (transport is on [−1,1]²), "seven families" (five), aggregation restriction k=2 (code: 4), lognormal contrast, scaling panel "per unknown" (it is WU), setup explanation, filter description | corrected |

Effect of A4 + A5 on the auto twin (v1 kept as `*_v1.jsonl`, per-case table in `results_v2_compare.txt`): median work change 1.00 at
both sizes; gains up to ×0.14 (own SA checker 1e6 at 64²: no convergence → 27 cycles; PW recirc 1e-4 at 128²: ×0.55 at bounded fill),
losses up to ×1.95 (library AIR checker / layers at 64², own AIR layers at 128² ×1.54). The losses come from the selector, see below.

### Open (not fixed)
* **Selector.** "First ρ̂ ≤ 0.3" stops at an acceptable but slower filtered hierarchy (AIR layers 128²: 11 cycles at τ=.005, 7 at .001
  never tried). Evaluating all candidates would fix it at ≈3× the selector cost.
* **AIR checker c=1e6 is fragile.** Local vs global flow differ by ≈2e-4 in level-1 P; that alone moves the level-1 two-grid ρ from
  0.04 to 0.65 (V-cycle 0.05 vs 0.65). A tighter ring tolerance does not fix it (τ_ring = 1e-3 → 0.50): a forward block-GS sweep
  propagates along the ordering, so truncating the subdomain perturbs interior values regardless of the ring test.
* **AIR checker with filtering.** Both row-sum-preserving lumpings diverge at τ = .005 (diagonal |a| lumping: ρ 0.94); no reported
  number depends on it (the selector falls back to τ = 0).
* **Row rescale in the flow** multiplies coarse AIR rows by up to 4×; its guard is an absolute 1e-14.
* **Implementation:** the line sweeps execute ≈1.5–8× the multiply-adds of an in-place block GS (wall-clock only; iterates unchanged).
* **Near-duplicate pairs.** RS/RSd and SA/UA (same problem) give practically the same twin; the baselines differ, so each is a separate
  E→E′ comparison, but 24/24 overstates the number of distinct twins.
* Scaling ML-E_best uses E and blk only (no ff), unlike the 24-case comparison.
