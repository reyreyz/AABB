# Handoff: write a compact reproduction package for Section 5 of the paper (draft v12)

You are a new Claude agent. The task is to write a **small, bare-bones Python package** that reproduces every numerical result
(Figs. 2–7, Table 2) of *A Theory of Relaxation-Based Algebraic Multigrid* (R. Moussa, K. Kahl), draft v12.
The user will upload it as the paper's reproducibility code. The research code that produced the figures exists and is correct, but it is
large and full of options from earlier experiments. Your job is to extract only what the paper uses.

## 0. Rules

- **Repository:** `reyreyz/AABB`, branch `ccr-77ba07c6-oj46p7`, directory `rbamg/`. Commit and push all your work there; put the package in `rbamg/repro/`.
- **Tokens:** the user pays per token. Never read whole files of the research code; grep and read only the functions named below.
  The paper text is in `rbamg/handoff/paper_v12.txt` (with line numbers); grep it, do not read it in full. Never open PDFs.
- **Ask the user before any run longer than a few minutes.** Say what, which sizes, and roughly how long.
- **Heavy runs** with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`.
- **Honesty:** report every mismatch with the numbers. Never tune the compact code to hit a number; find the difference to the research code.
- **Replies to the user:** short. Math in derivation style, in the paper's notation.
- **Commit messages end with**
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_019kUAU3aKPcCkFfAKK76r9z
  ```
  No model names anywhere in the code. No pull requests unless asked.
- **The code reproduces what was run, not what the v12 text says.** v12 has known text mistakes (§5 below); follow the research code.

## 1. Target package

```
rbamg/repro/
  README.md          how to install, one command per figure, expected runtime, expected key numbers
  requirements.txt   python>=3.13, pyamg==5.4.1, numpy>=2.3, scipy>=1.18  (versions used for the paper)
  problems.py        the problem generators used in Section 5 only (Table 1)
  relax.py           line-block GS: strength lines, T_f, T_F, the forward+backward sweep N_ff; weighted Jacobi, F-Jacobi
  transfers.py       pyamg elements (P, R, C/F or roots, Q, Pbar), P_eta, R_eta (A-form), column/row dropping with rescaling
  coarse.py          filt_delta (path lumping), diagonal filter, automatic delta
  cycles.py          two-level and V-cycle (ours and baseline), work-unit counting, rho by power iteration, cycles to 1e-8
  fig2_flow.py ... fig7_swirl.py   one script per figure; each writes the .dat files the LaTeX figures read
  run_all.sh         all figures in order (small sizes with --quick)
```

Constraints:
- **Bare bones.** No option flags except `--quick` (small sizes) and an output directory. No environment variables. No dead branches.
  Hard-code the paper's parameters. Target well under 1500 lines in total.
- Each function gets a docstring with the equation it implements, in the paper's notation (v12 numbers, e.g. "(4.1)").
- Output files: the same names and columns as the figure data the LaTeX reads (see §3), so the figures compile unchanged.
- Dense computations (Figs. 2, 3) with NumPy; sparse ones with SciPy; line solves with `scipy.sparse.linalg.splu`.

## 2. Common elements (all figures except Fig. 7)

Read these in the research code (`rbamg/`), only the named functions:

| Element | Research code | Notes |
|---|---|---|
| problems | `ml_twin_run.G[family][name]` → `emap_problems.py`, `problems_pyamg.py` | keep only the problems listed in §3 |
| pyamg setup per method | `twogrid.ml_E`, `ml_twin.complement_B`, `twogrid.phi_of` | RS, RSd, AIR: pyamg P, R. SA/UA/PW: tentative P. Q = identity on F (non-root), Pbar = scaled injection on C (roots), Pbar P = I |
| strength lines | `TB.strong_labels(M, theta=0.5, cap=128)` (grep its module) | lines of strongly coupled points, at most 128 points |
| T_f, T_b | `ml_twin.line_solver`, `ml_twin.paired_solver` | F-lines (lines of A_ff) first, then C-lines (lines of A_cc). `T_f = I-(D+L)^{-1}A` |
| T_F | `ml_twin.paired_solver` docstring | `T_F = I - Q L_ff^{-1} Q^T A` |
| P_eta, R_eta | `ml_twin.flow_sparse`, `ml_twin.twin_level` | `P_eta = P - Q Y`, Y from eta iterations on `A_ff Y = Q^T A P`, each with N = forward then backward line sweep on A_ff, dropping after each iteration. R_eta: `R - Z Q^T`, Z from eta iterations on `Z A_ff = R A Q` (transposed system in the code); if A is symmetric, `R_eta = P_eta^T` |
| dropping | `flow_sparse` | P: per column drop F entries < tau * column max (tau 0.02 RS/RSd, 0.05 otherwise), keep C rows, then rescale F rows so that `P c` is unchanged (c = 1 for C/F, coarse near-kernel for aggregation). R: per row of R (column of R^T) at 0.01, no rescale; AIR keeps at least as many entries per row as pyamg's R |
| eta | | 2 RS/RSd, 1 AIR, 4 SA/UA/PW |
| filter | `ml_twin._filter_path`, `_filter_path_ns`, `twin_auto` | path mode only (the paper's filter). delta from (0.005, 0.001, 0): first with estimated rho <= 0.3, else least estimated work |
| baseline | `ml_twin.ml_matched`, `pyamg_cycle` | pyamg's own P, R, RAP with the same relaxation as ours |
| measurements | `ml_twin.measure`, `rho_estimate`, `sweep_cost` | rho: 120 power iterations, geometric mean over the last half. Cycles to 1e-8 residual reduction, x0 = 0, random exact solution. WU = multiply-adds / nnz(A), GS in place, setup not counted |

The cycle used in Figs. 4–6, ours and baseline: **two sweeps T_F before the coarse correction, one sweep T_f after** (AIR too).
In the research code this is `RBCYCLE=tpt RBTPT=fpost1 RBPAIR=ff RBAIRPOST=none RBFMODE=path`.
The coarse operator and residual use **A, not Â** (`A_c = filt_delta(R_eta A P_eta)`).

## 3. Per figure (v12 numbering)

For each: the research script and settings, the data files the figure reads, and the numbers your compact code must reproduce.
The `.dat` files live in `rbamg/overleaf/sec5/Plot data/extra files/` (read their headers for the columns).
Tolerance: dense results (Figs. 2, 3) to 3 digits; iterative results (Figs. 4–7) rho to ~5%, cycle counts within ±1, WU within ~5%.
Random vectors: use fixed seeds and say which.

**Fig. 2 — flow of the transfer operators.**
- Research code: `tg_theory/flow_gap.py` (with `tg_theory/flow_opt.py`: `series`, `sin_angle`), output `tg_theory/flow_gap_gs_m16_saaniso.json`.
- Problem: SA, anisotropic diffusion eps=1e-2, theta=0.39, n=16^2. T = T_f (F-first). n_c at the largest gap: n_c=8, |λ9|/|λ8| = 0.618/0.675.
  C points by QR with column pivoting of a real basis of the dominant invariant subspace, iterated 3 times with the F-first ordering.
  P(0), R(0) injections. P-flow (4.1) with fixed Q, Pbar and Qbar(τ)=Q^T(I-P(τ)Pbar); R-flow (4.2) with fixed Qbar=E_F^T, Rbar=E_C and Q(τ)=(I-Rbar R(τ))Qbar^T.
  η ∈ {0,1,2,4,∞}, 80 steps. Note: the code indexes the sum by the highest power η (one more term than (4.1) with the same η) — state the convention in the README.
- Data: `flowgap_eta{0,1,2,4,inf}.dat`, columns `t sP sR raq raqa crP crR cr1 cr3 cr8 cr12 cr16`. Panel (c) plots `raqa` = ||R(τ)ÂQ(τ)||_2, panel (d) `cr3` = ||(Qbar(τ)TQ)^3||_2.
- Check at τ=80: sin∠P = 1.1e-3 (η=0), 5.4e-5, 7.7e-6, 1.1e-6, 3.0e-7 (η=∞); sin∠R = 8.2e-3 (η=0) ... 2.2e-6 (η=∞);
  ||RÂQ||: 0.18 at τ=0, 6.0e-4 (η=0), 4.2e-6 (η=2), 1.6e-7 (η=∞); ||K^3||: 0.465 → 0.360, the same for every η.

**Fig. 3 — exact two-grid propagator.**
- Research code: `TGR=flow python tg_theory/tg_propagator.py 32 4` → `tg_theory/tg_propagator_flow_m32.json`.
- Problems at n=32^2: RS recirculating flow eps=1e-4, RS heat flux eps=1e-6, SA and PW anisotropic eps=1e-2 theta=0.39.
  E = (3.4) dense, T = T_f, η_f=η_c=η, ρ_f=ρ_c=ρ, restriction R_η = R(I - ÂQ Σ_{ℓ=1}^{η} (Qbar T Q)^{ℓ-1} Qbar) with the P-side dual Qbar = Q^+(I-P Pbar).
- Data: `tgprop_<tag>.dat`, columns `j eta rho k mark gmark fnm` (eta: ρ=0,k=4 against η; rho: η=k=4 against ρ; mark: η=ρ=0; gmark: η=k, ρ=0; fnm: η=ρ=k; the last three against k).
- Check: ρ(E) at η=0 → η=1 → η=4 (ρ=0): 0.91→0.044→6.2e-3, 1.11→0.029→1.9e-2, 0.72→0.12→3.7e-2, 0.80→0.094→1.7e-2.
  At η=ρ=4: 1.4e-5, 1.1e-2, 2.8e-2, 5.5e-3.

**Fig. 4 — two-level, exact coarse solve.**
- Research code: `RBCYCLE=tpt RBTPT=fpost1 RBPAIR=ff RBAIRPOST=none RBFMODE=path RBPFX=f2fpost1 python tg_tpt.py scal 0 1` → `results_f2fpost1_tg_scaling.jsonl`.
- Five problems (`tg_tpt.SCAL`), n = 32^2, 64^2, 128^2, no filtering, cycles capped at 1000.
- Data: `tg2_<tag>.dat`, columns `n rhoB rhoF cycB cycF wuB wuF` (B baseline, F ours).
- Check at 128^2, ours vs baseline (ρ / cycles): rsrecirc 0.0036/4 vs 0.977/>1000; rsheat 0.073/7 vs 0.659/33; airaniso 0.014/4 vs 0.739/45;
  sachk 0.60/42 vs 0.9997/>1000; pwaniso 0.18/10 vs 0.955/372.

**Fig. 5 — V-cycle scaling.**
- Research code: same env as Fig. 4 with `RBPFX=f3fpost1 RBTAGS=rspois,pwpois,rsrecirc,airchk,saaniso python ml_tpt_run.py scal 0 1` → `results_f3fpost1_scaling.jsonl`.
  (`airaniso` was run too but removed from the figure.)
- n = 32^2 ... 256^2, max coarse 50, cycles capped at 200.
- Data: `scal3_<tag>.dat`, columns `n cyc cycB oc ocB wu wuB`.
- Check at 256^2, ours: cycles 6, 8, 12, 7, 23; WU 57, 66, 136, 108, 137; OC 2.18, 1.93, 2.75, 3.81, 1.26. Baseline: RS Poisson 9 cycles / 50 WU; diverges on AIR checker; ≥200 on RS recirc for all n and on PW Poisson, SA aniso for n ≥ 128^2.

**Fig. 6 — error against work at 256^2.**
- Research code: same env, `RBDATA=latex/data_fpost1 python ml_tpt_run.py hist 0 1` → `latex/data_fpost1/hist_<tag>.dat`
  (six problems: rsrecirc, rsaniso, airchk, saaniso, ualogn, pwrecirc; seed 11 for the exact solution; cap 200 cycles).
- Data: `histS_<tag>.dat`, columns `wtw etw wB eB` (B = matched baseline).
- Check: ours reaches 1e-8 in 159, 177, 155, 116, 162, 143 WU (in the order rsrecirc, rsaniso, airchk, saaniso, ualogn, pwrecirc — verify the mapping from the files); baseline stalls (4e-3 ... 2e-5 after 200 cycles) and diverges on AIR checker.

**Fig. 7 — non-Markovian V-cycle on the recirculating flow (no pyamg).**
- Research code: `swirl_nm.py` (read the module docstring and the functions for the hierarchy, the history term and the filter).
  Settings: `SWNUD=8 SWMD=7 SWFREL=1 SWFFILT=0.001 SWMC=5`, `python swirl_nm.py out.jsonl ml <m> trunc:0.05 3` for ours and variant `usual` for the baseline,
  m = 31, 47, 63, 95, 127, 191, 255. Results in `results_swirl_plot3b.jsonl` (check which file holds the plotted runs).
- Method: bilinear P, R=P^T, full coarsening to ≤5^2 (direct solve). Finest level: weighted Jacobi ω=0.8, k=ν=3 pre and post, Algorithm 1 with η=ρ=k=3,
  memory terms truncated row-wise at 0.05 and the same truncated terms used in P_k, A_c and the history. Coarser levels: F-Jacobi, no history, no post-smoothing,
  A_c lumped to the diagonal for |a_ij| < 1e-3 |a_ii|; ν=8 on grids ≤ 7^2. Coarse operator in A, not Â.
- Data: `swirl_hist_nm_m<m>.dat`, `swirl_hist_u3_m<m>.dat`, `swirl_scaling.dat`.
- Check: baseline diverges at every size (factors 2.04–84.5 per cycle); ours 0.145–0.218 per cycle, 42.9–50.3 WU per digit, OC 2.75–3.86.

**Table 2** needs no code; the README should map each row to its script.

## 4. Order of work

1. Write `problems.py`, `relax.py`, `transfers.py` and check the elements against the research code on one small problem (same P, Q, Pbar, same T_f to machine precision).
2. Fig. 3 and Fig. 2 at the paper sizes (dense, minutes). Compare with the JSON files.
3. Fig. 4 at 32^2 and 64^2, then Fig. 5 at 32^2 and 64^2 (minutes). Compare with the jsonl files. **Ask the user** before 128^2/256^2 and before Fig. 6.
4. Fig. 7 at 31^2–95^2, then ask before the larger sizes.
5. README with one command per figure, runtimes measured, and the check numbers above next to what the package gives.
6. Commit and push after each step.

## 5. Known mistakes in the v12 text (do not copy them into the README or docstrings)

- Fig. 4 caption: says T_f before and T_F^2 after; the run uses T_F^2 before and T_f after.
- l. 507–509: Qbar = Q(0)^T is not an admissible dual for P ≠ P(0); P_η does not depend on which admissible dual is used. Q^T is correct on the restriction side.
- Fig. 7 text: the hierarchy does not come from pyamg; the coarse operator is R A P_η (A, not Â).
- Table 2, last row: T is weighted Jacobi T_J; ρ reads "3 / 0".
- l. 534: ||(Qbar T Q)^3|| settles at 0.360; it does not reach |λ_{n_c+1}|^3 = 0.236.
- l. 188: P^(ℓ+1) = Q Qbar T P^(ℓ); l. 390: the first sum for R_η starts at ℓ = 1.

Report these to the user if they matter for the README; do not fix the paper yourself.
