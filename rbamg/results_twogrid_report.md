# Pyamg methods vs their flowed counterparts — overnight report

**Baselines.** Each baseline is a pyamg two-level hierarchy with an exact coarse solve. The methods are RS, RS-direct, AIR, SA, UA and PW.

**Flowed method.** Its flowed counterpart keeps pyamg's 𝒞/ℱ split (or its aggregates) and replaces two things:
* the transfers, which come from the flow (ideal in the limit, approximate ideal when sparse);
* the relaxation, which is done on the complement (compatible relaxation).

The complement Q is one of:
* the ℱ-injection Q₀ for 𝒞/ℱ splittings;
* the root complement for aggregation: unit vectors at non-root points, plus root differences.

**Conventions.**
* Only symbols from the paper are used. Every other quantity is named in words.
* "Convergence factor" is the spectral radius of the two-grid error propagator E_TG, computed by power iteration.
* Problem sizes are given as n = 64² and the like.
* The analysis uses the paper's fixed basis [P Q], with P the coarse-point unit vectors (𝒞/ℱ: injection; aggregation: P₀ on its root rows). Then P̄P = I and the dual block of Q is exactly Q̄ = Qᵀ, as in the code (`twin_basis_check.py`).
* The flowed method is the Markovian twin of the paper's non-Markovian scheme for the baseline's relaxation T = I − MA:
  - The twin takes k projected sweeps x ← x + QQ̄M r, then the coarse correction with P′ = P − QΣ_{ℓ<k}(Q̄TQ)^ℓ Q̄ÂP (CLAIMS.md, Claim 1).
  - For Gauss–Seidel ordered ℱ first, QᵀM = M_ff Qᵀ with M_ff Gauss–Seidel on QᵀAQ, so the twin sweep is the complement sweep x ← x + QM_ffQᵀ r, the ℱ-block of the baseline's relaxation (exact to 0 in `twin_basis_check.py`; natural order, as in pyamg, differs by 0.06–0.29).
  - As k → ∞, M_ff cancels and P′ → P̃ (to 6e-16). Written with A (RÂ = R̂A), the noise vanishes iff RAQ = 0.
* Earlier versions of these notes used the basis [P̃ Q] and an M⁻¹-weighted dual; that detour is not needed with the fixed basis.

## 1. Objects
* **Ideal transfers.** P̃ = Π_Â P₀ = (I − Q(Q̄AQ)⁻¹Q̄A)P₀ and R₀(I − AQ(Q̄AQ)⁻¹Q̄). These are the k → ∞ limit of one flow step, and the effective transfers of the complete scheme.
  - Call R = R₀(I − AQ(Q̄AQ)⁻¹Q̄) the ideal restriction. Then Q̄AP̃ = 0, and RAQ = 0 (condition RAQ).
  - For 𝒞/ℱ, P̃ = [I; W_ideal] with W_ideal = −A_ff⁻¹A_fc, and the ideal restriction is R = [I  −A_cf A_ff⁻¹].
* **P̄.** A local functional with P̄Q = 0 and P̄P₀ = I (𝒞/ℱ: P₀^†).
  - It stays valid for every P = P₀ + QW, so it is the stationary dual of the flow, P_τ^† = P₀^†.
* **Coarse operator and correction.** A_σ = RAP; coarse correction I − P(RAP)⁻¹RA.

## 2. Key identity (ideal transfers)
**Setup.** The twin sweep (complement sweep): x^{(ℓ+1)} = x^{(ℓ)} + Q M_ff Q̄ r^{(ℓ)}.
* So the projected relaxation is Q M_ff Q̄ and T = I − Q M_ff Q̄ A.
* For Jacobi this is the paper's F-relaxation Â = Q₀ D_ff⁻¹ Q₀ᵀ A; for Gauss–Seidel (ℱ first) and line-block Gauss–Seidel it is the twin of that relaxation.

**Derivation.**
* The CR operator is Q̄TQ = I − M_ff Q̄AQ.
* With P̃ and the ideal restriction, in the basis [P̃ Q] the coarse correction is diag(0, I) and the relaxation is diag(I, Q̄TQ).
* Hence E_TG = Q(Q̄TQ)^k Q̄. This is the semi-Markovian propagator, because RAQ = 0.

**Consequence.** The two-grid convergence factor is the spectral radius of the CR operators of pre- and post-relaxation. With ideal transfers **only compatible relaxation matters**, and this drove every fix below.

**Check.** Relaxation: two forward complement sweeps before and after. Compare the full n-dimensional two-grid with the n_f-dimensional (Q̄TQ)⁴ alone:

| problem, method | full two-grid | (Q̄TQ)⁴ |
|---|---|---|
| heat flux, RS | 0.0136 | 0.0136 |
| anisotropy angle .39, PW | 0.0021 | 0.0021 |
| rgg, SA | 0.5902 | 0.5902 |
| recirc, RS | 0.0000 | 0.0000 |
| heatflux3d, PW | 0.1363 | 0.1372 |
| checker contrast 1e6, UA | 0.1806 | 0.1806 |

## 3. Relaxation (each fixed per method / symmetry of A, never per problem)
| name | sweep | meaning |
|---|---|---|
| complement sweep | M = Q M_ff Q̄, M_ff = line-block Gauss–Seidel on Q̄AQ | blocks = chains of mutually strong couplings (at most the 2 strongest neighbours per point); stays in the range of Q |
| projected sweep | 𝒬M with 𝒬 = I − P̃P̄, M = line-block Gauss–Seidel on A | the projected relaxation of the semi-Markovian cycle |
| plain sweep | M = line-block Gauss–Seidel on A, unprojected | stable with approximate ideal P |
| C-relaxation | projected / plain 𝒞-point line Gauss–Seidel | AIR's C-relaxation |

**Why two forward sweeps instead of forward–backward.**
* For a 2-cyclic A_ff (5-point stencils), a forward Gauss–Seidel sweep is a red update followed by a black update.
* Updating a colour twice in a row is the same as updating it once.
* So forward–backward is red–black–red, about one sweep (the square of the Jacobi rate). Forward–forward is red–black–red–black (the fourth power).
* Check (AIR, convdiff ε=1e-2): forward–backward 0.0547, forward–forward 0.0030 ≈ 0.0547².
* Forward and backward pairs give the same factor; no wind information is used.

## 4. Ideal-transfer results (`results_twogrid_final.md`)
**Rules.**
* RS / RS-direct:
  - symmetric A: two projected sweeps before and after;
  - nonsymmetric A: two complement sweeps before and after.
* AIR: after the coarse correction, two complement sweeps and one C-relaxation. The cost is twice the ℱ points plus the 𝒞 points, the same as AIR's FFC.
* SA / UA / PW:
  - symmetric A: a √diagonal-weighted complement (the functional of each aggregate is weighted by √diagonal), with projected sweeps;
  - nonsymmetric A: root complement, with a projected and a complement sweep before, and the reverse after.

**Baselines.** "pyamg" is the method as shipped. "pyamg-best" is pyamg with the best of {as shipped, point Gauss–Seidel forward–forward, line-block Gauss–Seidel, full-A line Gauss–Seidel}: the matched-relaxation baseline.

| set | pairs | vs pyamg: better/tie/worse | vs pyamg-best: better/tie/worse | non-trivial wins (pyamg-best ≥ 0.2, flowed ≤ half of it) |
|---|---|---|---|---|
| 2D n=32² | 174 | 143 / 30 / 1 | 131 / 42 / 1 | 66 |
| 3D n=12³ | 66 | 64 / 2 / 0 | 57 / 9 / 0 | 27 |

**2D at n = 64²** (`results_twogrid_final_m64_summary.txt`), same final rules:
* vs pyamg-best: better 132, tie 41, worse 1 (SA convdiff const ε=1e-2: 0.045 → 0.060); worse than pyamg as shipped: 0.
* Non-trivial wins: 81 (66 at n = 32²); the gap grows with refinement.

**3D at n = 16³** (`results_twogrid_final_m16_3d_summary.txt`), same final rules:
* vs pyamg-best: better 57, tie 9, worse 0.
* Examples: heatflux3d RS 0.82 → 0.086 and PW 0.72 → 0.034; convdiff3d recirc RS 0.59 → 0.000; jump3d SA 0.996 → 0.033; rot3d RS 0.41 → 0.047.

**Weighted vs root complement** (symmetric aggregation pairs):
* Better on 30/45 (2D) and 20/27 (3D); geometric-mean factor ratio 0.59 / 0.54; 0 losses vs pyamg-best.
* Examples: jump3d SA 0.30 → 0.033; layers 1e6 PW 0.114 → 0.018; anisotropy angle .79 SA 0.21 → 0.10.
* It is worse on nonsymmetric convection (3D convdiff), hence the root complement there.

**Best vs best.** The flowed method is also allowed the best of its own relaxation options per problem, exactly as pyamg-best is:
* 2D n=32²: better 132, tie 42, worse 0.
* 3D n=12³: better 58, tie 8, worse 0.

**Only loss (fixed rules).** SA, convdiff const ε=1e-2: pyamg-best 0.020 vs flowed 0.044. Here pyamg-best uses forward Gauss–Seidel, which is the downwind ordering.

**Mesh dependence** (`results_twogrid_meshdep.jsonl`), n = 32² → 48² → 64². pyamg degrades, the flowed method stays flat:

| problem | pyamg | flowed |
|---|---|---|
| heat flux RS | 0.31 → 0.41 → 0.50 | 0.014 → 0.022 → 0.025 |
| anisotropy angle .39 SA | 0.82 → 0.87 → 0.89 | 0.030 → 0.031 → 0.035 |
| recirc ε=1e-4 PW | 0.32 → 0.37 → 0.41 | 0.015 → 0.028 → 0.016 |
| checker 1e6 SA | 1.00 | 0.06–0.10 |

**More detail.**
* Hard-pair table: `results_twogrid_hard_table.md`. It has 134 pairs with pyamg factor ≥ 0.2 at 2D n=64² / 3D n=16³, with ideal and approximate ideal transfers.
* Figure: `latex/figures/twogrid_scatter.{png,pdf}`, flowed vs pyamg-best for all 240 pairs at 2D n=64² / 3D n=16³.

## 5. Approximate ideal transfers (`results_twogrid_sparse2_summary.txt`)
**Construction.** P̃ is dense, so it is approximated by flow steps followed by a drop.
* Flow step: P_{τ+1} = P_τ − Q M_ff Q̄ A P_τ, with M_ff symmetric line-block Gauss–Seidel on Q̄AQ.
  - This is the paper's flow with k = 1 and M = Q M_ff Q̄: P_τ + 𝒬_τTP_τ = P_τ − Q M_ff Q̄ A P_τ, because 𝒬_τQ = Q.
* Starting point P₀ and number of steps:
  - 𝒞/ℱ: P₀ is pyamg's P, one flow step;
  - aggregation: P₀ is pyamg's tentative prolongation, two flow steps.
* Drop: entries below 5% of the column maximum are dropped on non-core rows, with **row-sum rescaling** (keeps P̄P = I and the near-kernel).
* Restriction: R = Pᵀ for symmetric A. AIR keeps its own R, because dropping R destroys RAQ ≈ 0.

**Relaxation.** Projected sweeps are unstable once P_τ ≠ P̃, because 𝒬 = I − P_τP̄ is an oblique projector that is not A-stable. The sparse rules therefore use only plain and complement sweeps (symmetric order for symmetric A), plus C-relaxation for AIR.

| set | pairs | vs pyamg | vs pyamg-best | non-trivial wins | median nonzeros per column of P: flowed vs pyamg |
|---|---|---|---|---|---|
| 2D n=32² | 174 | 142 / 30 / 2 | 118 / 34 / 22 | 56 | 10.7 vs 4.6 |
| 3D n=12³ | 66 | 61 / 5 / 0 | 51 / 10 / 5 | 13 | 10.9 vs 5.6 |

**Examples:**
* recirc ε=1e-4 RS 0.87 → 0.001 at equal width (3 vs 3);
* heat flux RS-direct 0.65 → 0.051 (8 vs 5);
* rgg RS 0.43 → 0.056 (16 vs 8);
* anisotropy angle .39 PW 0.86 → 0.12 (14 vs 4);
* checker 1e2 AIR 0.57 → 0.013 (4 vs 2).

The losses vs pyamg-best are mostly small-factor cases (≤ 0.07, where pyamg-best uses a line smoother), plus SA anisotropy angle .79 (0.37 → 0.42).

### Work-normalised (`results_twogrid_work_summary.txt`)
**Definitions.** Work per cycle is counted in multiples of the nonzeros of A: relaxation sweeps + residual + (nonzeros of P, R and A_σ) / nonzeros of A. The rate per unit work is the convergence factor raised to 1/(work per cycle).

**Results:**
* Median work per cycle: pyamg 5.7, flowed 6.7 (2D) / 5.7 vs 6.5 (3D). Operator complexity 1.33 → 1.74 (2D), 1.44 → 1.96 (3D).
* Problems with a pyamg factor ≥ 0.2: the flowed method wins per unit work on 92/93 (2D) and 39/39 (3D). Median gain in digits per unit work: 3.5× (2D), 2.6× (3D).
* The per-work losses are almost all cases where both methods are exact (factor ≈ 0) and the flowed one costs more per cycle. The real ones are SA convdiff const ε=1e-2 and SA recirc ε=1.

### Sparse mesh dependence (`results_twogrid_meshdep_sparse.jsonl`, fixed number of flow steps and drop), n = 32² → 48² → 64²
The flowed factors grow mildly, much more slowly than pyamg's:

| problem | pyamg | flowed |
|---|---|---|
| heat flux RS | 0.31 → 0.50 | 0.051 → 0.067 → 0.080 |
| heat flux PW | 0.72 → 0.87 | 0.13 → 0.18 → 0.22 |
| anisotropy angle .39 PW | 0.86 → 0.93 | 0.12 → 0.14 → 0.16 |
| recirc ε=1e-4 RS | 0.87 → 0.96 | 0.001 → 0.003 → 0.002 |
| rgg PW | 0.62 → 0.60 | 0.105 → 0.085 → 0.089 |

**Failure: checker 1e6 with SA/PW at n ≥ 48².**
* Approximate ideal 0.98–1.00, ideal 0.10/0.17, pyamg 1.00/0.6.
* pyamg's aggregates miss the per-square near-kernel; only exact elimination of the complement recovers it.
* Every truncation loses it: column- or row-wise, with or without row sums, and pattern-restricted energy minimisation.

**Negative: the √diagonal-weighted complement does not help approximate ideal transfers.**
* Its Q̄AQ is poorly conditioned for the line Gauss–Seidel flow (complement-only relaxation 0.6–1.0).
* So one or two flow steps stay far from P̃ (checker 0.999, rgg SA 0.66 even with a dense-ish P).
* The sparse rules therefore keep the root complement.

### Sparse at 2D n=64² / 3D n=16³ (fixed number of flow steps, drop 0.05)
* vs pyamg: better 137 / worse 2 (2D), 64 / 0 (3D).
* vs pyamg-best: 120 / 19 (2D), 54 / 4 (3D).
* Non-trivial wins 64 / 13; median nonzeros per column 11.7 vs 4.9.

The fixed drop 0.05 is too aggressive for some problems at n=64²:
* lognormal 1e6 PW: 0.72 (pyamg 0.61) → 0.18 with drop 0.01 (25 nonzeros);
* grid-aligned anisotropy SA: 0.30 → 0.13 needs about 110 nonzeros per column (long-range weights along strong lines).

No single drop rule fits all.

### Drop-tolerance sweep (`results_twogrid_sparse_drop_summary.txt`), 69 weak sparse cases (flowed factor ≥ 0.15), drop ∈ {0.05, 0.02, 0.01}
17/69 cases at least halve their factor with a smaller drop. The gains concentrate in 𝒞/ℱ, PW and AIR anisotropy at 20–30 nonzeros per column:
* RS anisotropy angle .39, ε=1e-2: 0.22 → 0.026 (28 nonzeros);
* RS angle .79, ε=1e-4: 0.156 → 0.015 (12);
* PW angle .79: 0.26 → 0.025 (30);
* PW ε=1e-4, angle .39: 0.27 → 0.06;
* AIR ε=1e-4, angle .79: 0.15 → 0.064;
* lognormal PW: 0.72 → 0.18.

Insensitive cases: SA/UA on rotated anisotropy, heat flux, rgg, delaunay, layers and 3D. These are coarse-space limited: they already reach the ideal-transfer factor.

Still open: checker 1e6 SA 0.98 → 0.63 at 37 nonzeros. 3D SA anisotropy gets slightly worse with a smaller drop (0.42 → 0.47), because the row-sum rescale over more entries hurts there.

### Fixed rule v3 (`results_twogrid_sparse3_summary.txt`): two flow steps, drop 0.02 for RS/RS-direct/AIR/PW on every pair (SA/UA unchanged)
**2D n=64², 116 pairs:**
* v3 vs v2: better 34 / worse 15; median nonzeros per column 6.1 → 8.3.
* vs pyamg 88/1; vs pyamg-best 80/8 (v2: 78/10).
* Non-trivial wins (pyamg-best ≥ 0.1, flowed ≤ half) 42 → 49.

**3D n=16³, 44 pairs:** v3 vs v2 17/2; vs pyamg 42/0; non-trivial wins 13 → 18.

**By method,** v3 vs v2 better/worse: RS 12/3, RS-direct 10/3, PW 20/6, AIR 9/5. AIR loses badly on grid-aligned anisotropy (ε=1e-4: 0.28 → 0.58; ε=1e-2: 0.042 → 0.141).

**Recommendation:** v3 for RS/RS-direct/PW, and v2 (one flow step, drop 0.05) for AIR. The remaining losses vs pyamg-best:
* mostly AIR, where pyamg with ℱ-line blocks is very strong on aligned anisotropy;
* rgg RS/RS-direct, still 4–5× better than pyamg-best.

### Near-kernel-preserving rescale + four flow steps: v5 for SA/UA/PW (`results_twogrid_sparse5_summary.txt`)
**Diagnosis** (checker 1e6 SA, n=64²):
* The generalized eigenproblem of A with its diagonal has 18 island-constant modes at λ ≈ 10^-7.5.
* The ideal transfers capture them (A-norm defect 0.31); drop 0.05 with row sums does not (0.73).
* Cause: the row-sum rescale preserves P applied to the coarse constant vector. But SA's tentative prolongation is normalised, so the coarse representative of the constant near-kernel is P̄ applied to the constant vector, which is √(aggregate size), not the coarse constant vector. (P₀ maps P̄ of the constant back to the constant exactly.)

**Rule v5:**
* After each drop, rescale non-core rows multiplicatively so that P applied to (P̄ of the constant) keeps its pre-drop value. For 𝒞/ℱ and PW this is the old row sum.
* Use four flow steps. The 3D SA cases were flow-step limited: two steps without any drop give only 0.50 / 0.78.
* An additive minimum-norm version and multi-vector versions (smoothed random candidates) were worse or unstable.

**Results:**
* 2D n=64², 87 pairs: vs v2 better 28 / worse 25 (all losses < 0.03 in factor); vs pyamg 75/1; non-trivial wins 42 → 47; same nonzeros (19.5).
* 3D n=16³, 33 pairs: vs v2 15/7; vs pyamg 33/0; non-trivial wins 13 → 21.

**Largest gains** (v2 → v5, pyamg in brackets):
* checker 1e6 SA/UA 0.983 → 0.204 (1.000);
* lognormal 1e6 PW 0.717 → 0.190 (0.609);
* layers 1e6 SA 0.210 → 0.109;
* jump3d 1e4 SA/UA 0.862 → 0.236 (0.996);
* aniso3d z 1e-4 SA 0.494 → 0.231 (0.833);
* convdiff ε=1 PW 0.070 → 0.027.

The remaining gap to the ideal transfers is a sparsity limit. Grid-aligned anisotropy SA (ideal 0.004, approximate 0.32) needs long-range weights along lines, which SA's square aggregates do not supply.

### RS/RS-direct with four flow steps (v6, `results_twogrid_sparse6_summary.txt`): no gain
𝒞/ℱ is drop-limited, not flow-limited. v6 (four steps, drop 0.05) vs v3 (two steps, drop 0.02): better 6 / worse 14 (2D), 1 / 7 (3D). v3 stays.

### Recommended fixed sparse rule (`results_twogrid_sparse_rec.md`)
RS/RS-direct v3, AIR v2, SA/UA/PW v5 — fixed per method, never per problem.

| set | pairs | vs pyamg better/tie/worse | vs pyamg-best better/tie/worse | non-trivial wins | median nonzeros per column | median factor: pyamg / pyamg-best / approximate ideal / ideal |
|---|---|---|---|---|---|---|
| 2D n=64² | 174 | 138 / 35 / 1 | 121 / 35 / 18 | 73 | 12.8 | 0.335 / 0.142 / 0.042 / 0.004 |
| 3D n=16³ | 66 | 64 / 2 / 0 | 53 / 9 / 4 | 31 | 11.9 | 0.433 / 0.192 / 0.043 / 0.009 |

The 18 + 4 losses vs pyamg-best are mostly cases where pyamg already reaches ≤ 0.02 (line Gauss–Seidel on grid-aligned anisotropy, or forward–forward on advection), plus grid-aligned SA/UA (the coarse-space/sparsity limit above).

### Work-normalised, recommended rule (`results_twogrid_work_rec_summary.txt`)
* **2D n=64²:** better per unit work on 142 / worse on 32 of 174. On all 95 pairs with a pyamg factor ≥ 0.2 the flowed method is better per unit work (median 4.5× more digits per unit work, minimum 1.11×).
* **3D n=16³:** 63 / 1 of 66. All 39 pairs with a pyamg factor ≥ 0.2 are better (median 3.3×, minimum 1.61×).
* **The per-work losses:** every one has a pyamg factor ≤ 0.15, and 29 of 33 are below 0.1. pyamg is already fast there, and the flowed method's extra nonzeros in P, R and A_σ (median work per cycle 6.9 vs 5.7) are not repaid.

### AIR with a flowed sparse R (v7, `results_twogrid_sparse7_summary.txt`)
**Diagnosis** (anisotropy ε=1e-4, angle 0, n=64²):
* The sparse P (6 nonzeros per column) is not the bottleneck: with the ideal restriction it gives 0.025 (ideal transfers 0.026); with pyamg's R it gives 0.28–0.58.
* The norm of RAQ is 0.020 for pyamg's R vs 0 for the ideal restriction, although the two differ by only 1.7%.

**v7:** R is flowed like P (one flow step), drop 0.01, NO row-sum rescale. (The earlier "dropping R breaks AIR" was caused by the row-sum rescale.) This gives a norm of RAQ of 0.012, 8.8 nonzeros per row (pyamg's R: 11.7), and a factor of 0.039.

**Results:**
* 2D n=64², 29 problems: v7 vs v2 better 11 / worse 1; vs pyamg-best 15/1 (v2: 11/5); non-trivial wins 6 → 11. Examples: anisotropy ε=1e-4 angle .79 0.151 → 0.045; heat flux 0.109 → 0.045; delaunay 0.077 → 0.040; isotropic 0.213 → 0.103 at 35 nonzeros per row of R.
* 3D n=16³, 11 problems: 2/2. aniso3d rot gets worse (0.039 → 0.067/0.088) with R at half of pyamg's nonzeros; heatflux3d improves 0.080 → 0.055.

**Rule:** AIR v7 in 2D. Mixed in 3D, so it was kept as is and both are reported.

### Relaxation check (v8, `results_twogrid_sparse8_summary.txt`): complement sweeps are needed
This is negative for pure line Gauss–Seidel. With the same v5 transfers, compare:
* the current relaxation: before, a plain then a complement sweep (forward); after, a complement then a plain sweep (backward);
* plain sweeps only.

Plain only is better 11 / worse 55 (2D) and 2 / 23 (3D); median factor 0.104 → 0.160 (2D). It wins only on grid-aligned anisotropy SA/UA (0.323 → 0.222) and rgg SA/UA. The current relaxation stays.

### AIR v9 (`results_twogrid_sparse9_summary.txt`): flowed R with a row budget from pyamg's R — adopted
**Problem:** v7's R lost in 3D rotated anisotropy because drop 0.01 halved R's nonzeros (19.7 vs 39.7 for pyamg's R).

**v9:** each row of R keeps the union of two sets:
* the entries above 0.01 × column maximum;
* as many of the largest entries as pyamg's R row has.

**Results:**
* 2D: v9 vs v2 13/1, vs v7 5/0.
* 3D: vs v2 5/0, vs v7 4/0.
* Examples: 3D anisotropy rot 0.039 (pyamg's R) → 0.033 at equal nonzeros; heatflux3d 0.080 → 0.040; 2D anisotropy ε=1e-4 0.281 → 0.036.

**Rule:** AIR uses v9 in 2D and 3D.

### Derivation ladder (`twogrid_ladder_run.py`, `twogrid_ladder_summary.py` → `latex/data/ladder_table.tex`)
Same 240 pairs, two-level, ideal transfers, two sweeps before and two after, one change per rung. Medians over the hard pairs (pyamg factor ≥ 0.2), factor / measured cycles to 1e-8:

| rung | 2D n=64² (95 hard) | 3D n=16³ (39 hard) |
|---|---|---|
| pyamg as shipped | 0.681 / 27 | 0.726 / 35 |
| ideal transfers + twin of Jacobi (paper's F-relaxation) | 0.483 / 22 (16 of 174 not converged) | 0.647 / 36 (11 of 66) |
| + twin of Gauss–Seidel (ℱ first) | 0.190 / 10 | 0.311 / 12 |
| + twin of line-block Gauss–Seidel | 0.074 / 6 | 0.144 / 8 |
| final rule (weighted complement, sweeps on A) | 0.024 / 5 | 0.047 / 6 |
| truncated transfers, final rule | 0.102 / 7 | 0.174 / 8 |

* Why complement sweeps: they are the Markovian twin of the non-Markovian scheme with the baseline's relaxation (Jacobi → F-relaxation, Gauss–Seidel ordered ℱ first → point GS on QᵀAQ). With the ideal transfers, E_TG P̃ = 0 and E_TG Q = Q(I − M_ffQᵀAQ)^k (checked to 1e-16), so only M_ff remains to choose. An unprojected sweep on all of A keeps memory with P̃ (RS heat flux 32²: ‖𝒬ÂP̃‖ = 0.42 against 2.5e-16).

### Final rule, measured (`twogrid_cycles_run.py` → `results_twogrid_cycles_*.jsonl`, `results_twogrid_stats.md`)
One run recomputes every factor and measures every cycle count (random exact solution, zero initial guess, residual reduced by 1e-8, cap 1000). It uses the fixed lognormal field and counts AIR work with the flowed R (`twogrid_work_air9_run.py`). The two-grid report and the paper section are generated from it.

| | 2D n=64² (174) | 3D n=16³ (66) |
|---|---|---|
| factor vs pyamg: better / tie / worse | 163 / 2 / 9 | 65 / 0 / 1 |
| factor vs pyamg-best | 141 / 5 / 28 | 56 / 0 / 10 |
| median factor: pyamg / pyamg-best / approximate ideal | 0.335 / 0.144 / 0.035 | 0.433 / 0.192 / 0.037 |
| measured cycles vs pyamg-best: fewer / equal / more | 128 / 27 / 19 | 53 / 10 / 3 |
| median cycles saved (where fewer) | 5 | 5 |
| pyamg factor ≥ 0.2: less measured work to 1e-8 | 92 of 95 | 38 of 39 |
| measured work ratio pyamg / flowed: median / min | 3.4× / 0.84× | 2.8× / 0.91× |

* Cycle counts derived from the factor (⌈8/−log₁₀ factor⌉) overstated the savings by about 2×, as did the factor-based work speed-up (4.7× / 3.3×): pyamg's first cycles reduce the error faster than its asymptotic factor.

### Grid-aligned anisotropy with SA/UA — remains open (coarse-space limit of pyamg's aggregates)
| attempt | result |
|---|---|
| smaller drop 0.01 | 0.134 at 111 nonzeros per column |
| energy-scaled drop | tried |
| flow from pyamg's P | 0.19; with drop 0.02, 0.11 at 66 nonzeros |
| pure line Gauss–Seidel relaxation | 0.222 |
| per-column budget (pyamg's column count, unioned with the threshold) | 0.306 at 33 nonzeros; twice the budget, 0.219 at 46 |

Reference factors: ideal transfers 0.004, pyamg-best 0.119.

The harmonic weights decay slowly along strong lines, so a sparse P needs about one line length per column. SA's square aggregates are not aligned with the anisotropy. Fixing this means changing pyamg's aggregation, which is outside the flowed-counterpart construction.

### Ideas from Brandt–Livne (multilevel stochastic optimization draft) — tested, negative
**(a) Bootstrap.**
* Test vectors: the slowest modes of the sparse two-grid map (subspace iteration, 4–8 vectors).
* Fit: on P's sparsity pattern, a ridge-regularised least-squares refit of each row to the test vectors' coarse values. The regularisation pulls the row toward its current value, and the constraint on P̄ of the constant is kept. 3 rounds.
* Result: aligned anisotropy SA 0.323 → 0.38–0.50.

**(b) Relaxed test vectors.**
* Test vectors: 50–200 symmetric Gauss–Seidel sweeps on Ax = 0, 8–16 vectors; same ridge fit.
* Results: aligned anisotropy 0.323 → 0.37–0.45; checker 1e6 SA 0.204 → 0.23–0.36.

**Why it fails.** More ridge regularisation (less change) is always less bad. The Euclidean least-squares fit fights the energy optimality that the flow already provides: P̃ is the A-orthogonal choice. Their mock cycle corresponds to compatible relaxation, i.e. the identity of §2.

## 6. Caveats
* Two-grid only, with an exact coarse solve; factors by power iteration (300 iterations).
* The approximate ideal transfers are about 2.3× wider than pyamg's. That cost is included in the work-normalised rates above.
* The multilevel recursion is in §7.
* The relaxation rules were chosen after seeing results on this problem set. They are fixed per method/symmetry, but not blind.

## Compatible-relaxation sparsity budget (complete, 240 pairs)
**Rule.** The CR rate is the spectral radius of Q̄TQ for the complement sweeps on Q̄AQ (Brandt's mock cycle).
* Target: the larger of twice the CR rate and 0.05.
* Halve the drop until the target is met or the nonzeros exceed 3× the start.

| | 2D n=64² (174) | 3D n=16³ (66) |
|---|---|---|
| budget increased | 15 | 4 |
| adaptive vs fixed (better/same/worse) | 15/159/0 | 4/62/0 |
| vs pyamg (fixed = adaptive) | 139/34/1 | 64/2/0 |
| vs pyamg-best (fixed = adaptive) | 125/35/14 | 54/9/3 |
| hard pairs reduced 10×: fixed → adaptive | 20 → 27 (of 94) | 4 → 4 (of 39) |
| geometric-mean reduction on hard pairs | 5.8 → 7.2 | 4.4 → 4.6 |
| nonzeros per column on adapted pairs | 30 → 46 | 31 → 67 |
| per-work gain on adapted pairs (median, approx.) | 1.39 | 1.06 |
| correlation of log CR rate with log ideal-transfer factor | 0.82 | 0.86 |

**Takeaways:**
* The budget never hurts, and it flags exactly the pairs where sparsity was the bottleneck.
* The big 2D wins are PW and RS anisotropic, e.g. 0.378 → 0.025.
* The win/loss counts against pyamg and pyamg-best do not change; the 14 pyamg-best losses remain.
* SA/UA aligned anisotropy improves 0.32 → 0.20 but stays behind pyamg-best (0.12).
* In 3D the rate improves, but doubling the nonzeros roughly cancels the gain per unit work.
* The CR rate is a cheap, reliable predictor of the ideal-transfer factor.

## 7. Multilevel flowed method (`ml_twin.py`, paper section `latex/sec_rbamg.tex`) — status after the code audit (2026-12-10)

### Configuration (fixed, not tuned per problem)
**Per level:**
* the two-level setup of pyamg on the current operator;
* the approximate ideal transfers of §5 (fixed rule per method);
* a local O(n) flow: column clusters of about 48, breadth-first subdomains, radius doubled until the ring values are below 0.1 × drop × column maximum;
* the next level's operator A_σ = RAP, then the coarse filter.

**Coarse filter.** Drop a_ij when |a_ij| is below τ times the smaller of the largest off-diagonal magnitudes of rows i and j. Call the dropped columns of row i 𝒪_i.
* Symmetric levels: path rerouting through a common neighbour. The filtered operator is ⪯ the unfiltered one, and row sums are kept.
* Nonsymmetric levels: Σ_{j∈𝒪_i} a_ij goes to row i's strong couplings (those at least a quarter of the row's largest off-diagonal), in proportion to their magnitudes.

**Selector (`twin_auto`).** Candidates τ = .005 → .001 → 0.
* Each candidate's factor is estimated from 15 cycles: the error-norm ratio between cycles 15 and 5, to the power 1/10.
* Accept the first candidate with an estimate ≤ 0.3. Otherwise take the one with the least estimated work to 1e-8.
* The finest level is shared between candidates.

**Work per V-cycle.** Counted in work units = multiply-adds per nonzero of the finest A: residual + transfers + sweeps.
* Each sweep is counted as an in-place block Gauss–Seidel step: nonzeros of the swept operator minus its block diagonal, plus the nonzeros of the block-diagonal LU factors, minus the number of swept rows (`ml_twin.sweep_cost`).
* `Wnom` keeps the old count (one sweep = the level's nonzeros).
* `Wexec` is what the Python code actually executes (see audit item A1).

### Current results (own problems, `results_ml_twin_m128.jsonl`, `results_ml_twin_on_m128_fauto.jsonl`, `results_wops_m128.jsonl`)
| n = 128², 24 method/problem pairs | value |
|---|---|
| factor better than multilevel pyamg-best | 24/24; median 0.91 → 0.18 (≈ 20× more digits per cycle) |
| not converged in 200 cycles: pyamg-best / flowed | 9 / 1 (SA checker 1e6, where nothing converges) |
| work units to 1e-8 better | 23/24; median ratio 0.09, geometric mean 0.13 |
| median work per cycle | flowed 12.4, multilevel pyamg 8.2 |
| with effective factors (1e-8 to the power 1/iterations) instead of the asymptotic factor | 23/24 better, ≈ 20× digits per cycle (robust to non-normal transients) |

Scaling, n = 32² … 256² (`results_ml_scaling*.jsonl`, `results_wops_scaling.jsonl`, `results_setup_time.jsonl`). The last three columns are growth exponents in n:

| problem | cycles | work units | operator complexity | setup time |
|---|---|---|---|---|
| RS Poisson / PW Poisson | 6→6 / 7→7 | 0.04 / 0.03 | 0.03 / 0.02 | 1.03 / 1.07 |
| RS recirc ε=1e-4 | 4→9 | 0.25 | 0.05 | 1.12 |
| RS anisotropy 1e-4, angle .39 (unfiltered at large n) | 13→8 | 0.05 | 0.20 | 1.36 |
| RS-direct heat flux | 6→8 | 0.09 | 0.02 | 1.12 |
| AIR checker 1e2 (unfiltered at large n) | 9→8 | 0.01 | 0.08 | 1.14 |
| AIR anisotropy (unfiltered at 256²) | 6→11 | 0.29 | 0.15 | 1.31 |
| SA anisotropy 1e-2 | 10→19 | 0.16 | 0.01 | 1.22 |
| UA lognormal | 12→12 | 0.02 | 0.01 | 1.12 |
| PW recirc ε=1 | 6→7 | 0.07 | 0.03 | 1.08 |

History (n = 256², `latex/data/hist_*.dat`):
* The flowed method reaches 1e-10 within 140–280 work units on all six problems.
* After 1000 work units the pyamg hierarchies stand between 3e-3 and 6e-7.
* On AIR checker every pyamg variant diverges.

### Own vs pyamg-library assembly (`problems_pyamg.py`, `lib_compare.py` → `results_lib_compare.txt`)
The library versions:
* the jump problems use P1 FE (`gallery.fem.gradgradform`);
* constant convection–diffusion uses `stencil_grid` (identical matrix);
* transport uses `advection_2d`. This is a constant wind, so it is **not** the same problem: the jump in sign of the wind is gone.

| | n = 64² own / lib | n = 128² own / lib |
|---|---|---|
| factor better (of 10) | 10 / 7 | 10 / 8 |
| work better (of 10) | 10 / 7 | 9 / 8 |
| median work ratio | 0.19 / 0.37 | 0.15 / 0.23 |

* The 5-point FV checkerboard leaves high-coefficient blocks that touch only at corners uncoupled. These islands each carry a near-kernel, which makes the pyamg baselines look bad.
* With P1 FE, AIR is good (about 10 cycles), and the flowed method's advantage on AIR roughly disappears (ratio 0.8–1.0).
* The scaling of the two library problems is flat (work exponent 0.01–0.04).

### Code audit: bugs found and fixed
| # | bug | effect | fix / status |
|---|---|---|---|
| A1 | Flowed work "undercounted ×1.3–1.65" — **retracted.** That factor measured our Python execution: `splu` of the block-lower matrix fills in (a dense upper triangle per tridiagonal block, ×8 on rotated anisotropy) | the algorithm's in-place cost is −14 … +4% of the nominal count; the published work units stand | `sweep_cost` model; `Wexec` kept to show the implementation overhead |
| A2 | `strong_labels`: `np.flatnonzero(lab == c)` per component, i.e. O(n × number of components) = O(n²) | the setup exponent 1.1–1.4 came from this, not from "radius doubling" as the text claimed | argsort grouping, identical labels; setup at 512² 81 s → 39 s |
| A3 | `flow_local`: scipy minor-axis fancy indexing (`M[Sq][:, Sq]`, …) allocates O(n) per cluster → O(n²) | superlinear setup | `_sub` extractor with a reusable lookup; identical P and R (≤3e-15) |
| A4 | Coarse filter dropped relative to the geometric mean of the two rows' largest off-diagonals | next to a coefficient jump it drops entries up to τ√contrast × the row's largest (measured: 9% of the row at contrast 1e2; the row's largest coupling at 1e6) | relative to the smaller of the two |
| A5 | Nonsymmetric lumping weights used signed entries over their signed sum | unbounded for mixed-sign strong couplings: up to 4.8 on AIR anisotropy, also heat flux; filtered AIR anisotropy at 256² needed 36 cycles | weights from magnitudes (bit-identical where signs agree): 36 → 18 cycles |
| A6 | Lognormal field redrawn on every grid | the scaling problem changed with n; realised contrast 482 → 1340 | one 1024² reference field sampled at cell centres, max/min ≈ 530 for all n; results essentially unchanged |
| A7 | History figure: "pyamg-best" excluded plain multilevel pyamg; the first fix extrapolated late rates and misranked | RS recirc showed a "best" worse than plain pyamg | work to 1e-8, else error at 1000 work units; plain pyamg included |
| A8 | `ml_work`: AIR block / forward–forward baselines charged for C-sweeps they don't do | baselines overcounted by ≈12% | fixed |
| A9 | `twin_auto` returned the minimum-work candidate even after an accept (docstring: first accepted) | never triggered | fixed |
| A10 | `measure()` returned the iteration cap when unconverged | indistinguishable from converging at 200 | returns None |
| A11 | `rho_estimate` returned NaN for an exact cycle (0/0) | the selector would reject a perfect candidate | returns 0 |
| A12 | Section text | "unit square" (transport is on [−1,1]²), "seven families" (five), aggregation restriction smoothing steps 2 (code: 4), lognormal contrast, scaling panel "per unknown" (it is work units), setup explanation, filter description | corrected |

**Effect of A4 + A5 on the automatic selection.** The previous version is kept as `*_v1.jsonl`; the per-case table is in `results_v2_compare.txt`.
* Median work change: 1.00 at both sizes.
* Gains up to ×0.14: own SA checker 1e6 at 64² goes from no convergence to 27 cycles; PW recirc 1e-4 at 128² improves ×0.55 at bounded fill.
* Losses up to ×1.95: library AIR checker / layers at 64², and own AIR layers at 128² (×1.54).
* The losses come from the selector, see below.

### Open (not fixed)
* **Selector.** "First estimate ≤ 0.3" stops at an acceptable but slower filtered hierarchy. Example: AIR layers 128² takes 11 cycles at τ=.005, and 7 at τ=.001, which is never tried. Evaluating all candidates would fix it at about 3× the selector cost.
* **AIR checker contrast 1e6 is fragile.**
  - Local and global flow differ by about 2e-4 in the level-1 P. That alone moves the level-1 two-grid factor from 0.04 to 0.65 (V-cycle 0.05 vs 0.65).
  - A tighter ring tolerance does not fix it (1e-3 → 0.50). A forward block Gauss–Seidel sweep propagates along the ordering, so truncating the subdomain perturbs interior values regardless of the ring test.
* **AIR checker with filtering.** Both row-sum-preserving lumpings diverge at τ = .005 (diagonal magnitude lumping: 0.94). No reported number depends on it, because the selector falls back to τ = 0.
* **Row rescale in the flow.** It multiplies coarse AIR rows by up to 4×, and its guard is an absolute 1e-14.
* **Implementation.** The line sweeps execute about 1.5–8× the multiply-adds of an in-place block Gauss–Seidel. This affects wall-clock time only; the iterates are unchanged.
* **Near-duplicate pairs.** RS/RS-direct and SA/UA (same problem) give practically the same flowed method. The baselines differ, so each pair is a separate comparison, but 24/24 overstates the number of distinct flowed methods.
* **Scaling baseline.** In the scaling study, multilevel pyamg-best uses only pyamg as shipped and line-block relaxation (no forward–forward), unlike the 24-case comparison.
