# Handoff: finish the exact-pairing numerics of sec_rbamg and build the results PDF

Repository `reyreyz/AABB`, branch `ccr-77ba07c6-oj46p7`, directory `rbamg/`. Everything below is committed on that branch.

## 0. First, before doing anything: get the repository and ask the user

1. **Check that you can reach the repository.** Look for `reyreyz/AABB` with branch `ccr-77ba07c6-oj46p7`, either already in your workspace or reachable through GitHub. If you can reach it, clone or fetch that branch and check it out: `git fetch origin ccr-77ba07c6-oj46p7 && git checkout ccr-77ba07c6-oj46p7`. Then work in `rbamg/`.
2. **If you cannot reach it, stop and ask the user to connect it.** Do not try to rebuild anything from this note alone. Ways to connect it:
   - in Claude Code on the web (claude.ai/code), start the session with the GitHub repository `reyreyz/AABB` selected;
   - or connect GitHub to Claude, and install the Claude GitHub app on the repository if it isn't installed;
   - or, on a local machine, `git clone` the repository and check out the branch.
3. **Once you have the repository, ask the user before starting.** Tell them in a few lines:
   - what you are about to run: step 1 of §3, which finishes the two-level size study, then runs the multilevel scaling and the histories;
   - that it takes roughly an hour on 4 cores;
   - that you will then build the PDF.
   
   Start only after the user says yes. If they want something different, follow them.

## 0b. Read these first: the paper section and its PDF

They are in the repository on the branch. They show which experiments exist and how each table and figure is laid out.

| file | what it is |
|---|---|
| `rbamg/latex/sec_rbamg.tex` | The section itself: the theory (Derivation, Steps 1–4, eq. rb:twin), and every table and figure. `make_pair_doc.py` copies each table and figure environment from here into the new PDF, by its `\label`. |
| `rbamg/latex/sec_rbamg_standalone.tex` | The standalone wrapper (preamble plus `\input{sec_rbamg.tex}`). |
| `rbamg/latex/sec_rbamg_standalone.pdf` | The old compiled version. Use it to see what each table and figure should look like. **Its numbers are from the old configuration. Do not copy any of them**, and do not rebuild or overwrite this PDF. |
| `rbamg/latex/data/` | The old data files that the old PDF reads. Reference only; do not modify. |

If the user uploads copies of these files to you instead, treat them as the same files, for reading only.

## 1. What this is

We are rerunning the numerical experiments of `rbamg/latex/sec_rbamg.tex`. Only the cycle configuration changes; the experiments themselves stay exactly as in the paper. The new configuration is called *exact pairing*.

**Cycles**
- **Ours:** `T_b T_f C T'_f^2`. That is: two complement sweeps `T'_f` before the coarse correction `C` (flowed transfers), then `T_f`, then `T_b` after it.
- **Matched baseline:** pyamg's own hierarchy with `T_b T_f C T_f^2`, using the **same** `T` as ours.
- **AIR:** ours is `C T'_f`; the baseline is pyamg's default. This is unchanged from before.

**The shared sweep `T`** (`paired_solver` in `ml_twin.py`, turned on with env `RBPAIR=ff`)
- `T` is line-block Gauss–Seidel on `A`, ordered with the F points first.
- Its lines on the F block are the strength lines of `A_Q = Q^T A Q`, the same lines `T'_f` uses. Its lines on the C block are the lines of `A_cc`.
- `T'_f = I - Q L_Q^{-1} Q^T A`, where `L_Q` is the block-lower part of `A_Q` in those lines.
- **Why this is exact:** the splitting `M` of `T` is block lower triangular in `[F; C]`, so `Qbar T_f Q = I - L_Q^{-1} A_Q = Qbar T'_f Q`. In words, `T'_f` is exactly the restriction of the baseline's own `T_f`.
- **Verified by `check_pair.py`** (12 pairs, m = 16): the error is at most 4.4e-16, the matched baseline's level-0 F set equals ours on all 12 pairs, and on the 10 non-AIR pairs its `T` is identical to ours.

## 2. Status of the runs

Driver: `rbamg/run_pair_all.sh`. It sets `RBCYCLE=tpt RBFMODE=path RBTPT=theory RBAIRPOST=none RBPAIR=ff RBPFX=pair` and one thread each for OMP, OpenBLAS and MKL. Logs go to `rbamg/logs_pair/`. It runs its steps in order and skips any step whose `logs_pair/<step>.done` exists. Within a step, rows already present in the results file are skipped, so the driver can be resumed safely.

| step | paper item | results file | status |
|---|---|---|---|
| rates | Fig. rb:rates | results_pair_m128.jsonl | **done** (24 rows) |
| ladder | Table rb:ladder | results_pair_tg_m64.jsonl, results_pair_tg_m16_3d.jsonl | **done** |
| stg | Table rb:stg | results_pair_stg_m128.jsonl | **done** (30 rows) |
| tgscal | Fig. rb:tg | results_pair_tg_scaling.jsonl | interrupted, 14 of 15 rows (resumes) |
| scal | Fig. rb:scaling + scal_fit | results_pair_scaling.jsonl | not started (the longest step, about 30–60 min) |
| hist | Fig. rb:hist | writes latex/data_pair/hist_*.dat directly | not started |

Fig. rb:budget (powers against sweeps) is **not** part of this run. It uses complement sweeps and the flow only, with no sweep on `A`, so it does not depend on the configuration.

## 3. What to do

All commands run from `rbamg/`. The machine has 4 cores, and heavy jobs must use 1 thread each, as the driver already sets.

1. **Finish the runs.** Run `nohup ./run_pair_all.sh > logs_pair_driver.log 2>&1 &`. It finishes tgscal, then runs scal and hist, and writes `logs_pair/all.done` at the end. Check the logs for `Traceback` (`grep -l Traceback logs_pair/*.log`).
2. **Build the data and the PDF.** After the runs (or after any single step), run `./live_latex.sh`. It:
   - writes the paper's data files for the finished steps into `latex/data_pair/`: `rates.dat`, `ladder_table.tex`, `stg_table.tex`, `tg_*.dat`, `scal_*.dat`, `scal_fit.tex`; the `hist_*.dat` files come from step 1. The summary scripts are `rbamg_section_data_tpt.py`, `twogrid_ladder_summary_tpt.py`, `stg_summary_tpt.py` and `tg_scaling_pgf_tpt.py`. They read `RBPFX=pair` and write to `RBDATA=latex/data_pair`;
   - writes `latex/data_pair/run_numbers.tex` (`run_numbers.py`): macros for the numbers the text quotes, such as `\rbRatesMedT` and `\rbRatesRatioMedB`. A macro whose step is not done expands to a bold TBD;
   - generates `latex/sec_rbamg_pair_standalone.tex` (`make_pair_doc.py`) and compiles it twice with pdflatex into `latex/sec_rbamg_pair_standalone.pdf`.
   
   That PDF is **results only, with new values only**. It contains each table or figure of sec_rbamg, fed from `data_pair/`, with short neutral captions; a "pending" note for any step not yet done; and a table of all the number macros with their values. It deliberately copies no prose and none of the paper's captions, because those contain old numbers.
3. **Check the PDF.** It should compile with no `!` errors (`grep "^!" latex/sec_rbamg_pair_standalone.log`). All six items should be present, with no "Pending" left: Fig. rb:rates, Table rb:ladder, Table rb:stg, Fig. rb:tg, Fig. rb:scaling and Fig. rb:hist.
4. **Commit and push** everything on the branch, including untracked results, logs and the PDF.

## 4. Do NOT

- Do not touch `latex/data/` or `latex/sec_rbamg_standalone.pdf`. They are the old version and must stay as they are, restored to commit 46e5734. The exact-pairing data lives only in `latex/data_pair/`.
- Do not edit `sec_rbamg.tex`. If the user asks you to write the new results into LaTeX, follow `rbamg/HANDOFF_writing_style.md`: new files `sec_rbamg_new.tex` and `sec_rbamg_new_standalone.tex`, in the paper's style.
- Do not run extra studies: no ‖E^p‖ curves, no power-ladder or expansion-term studies, no other cycle variants. Only the six steps above.
- Do not run `run_theory_all.sh` or `run_theory_rest.sh`. Those were the previous (non-paired) theory run, `results_thy_*`.
- `logs_cmp/results_tg_symtwin_m64.jsonl` is an abandoned partial test. Do not use it.
- Do not open pull requests unless asked.

## 5. Reference numbers already in (exact pairing)

**Rates** (24 pairs, n = 128², V-cycle)
- Median ρ: ours 0.198, matched 0.919, pyamg as shipped 0.937.
- Ours has the smaller ρ than matched on 24 of 24.
- Not reaching 10⁻⁸ within 200 cycles: ours 1 (SA, checkerboard 10⁶), matched 11, as shipped 13.
- Work ratio to 10⁻⁸, ours / matched: median 0.127, geometric mean 0.131; ours uses less work on 23 of 24.

**Ladder** (median ρ, all / hard)

| rung | 2D (144 pairs) | 3D (66 pairs) |
|---|---|---|
| shipped | 0.388 / 0.717 | 0.432 / 0.725 |
| matched | 0.460 / 0.691 | 0.393 / 0.711 |
| ours, ideal | 0.009 / 0.061 | 0.050 / 0.149 |
| ours, truncated | 0.039 / 0.137 | 0.072 / 0.190 |

## 6. Optional

`RBPFX=pair python3 live_results.py` writes an HTML summary to `live/results_live_pair.html`. It is not needed for the PDF.
