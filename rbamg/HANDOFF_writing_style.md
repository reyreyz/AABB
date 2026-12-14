# Handoff 2: writing the new results into the LaTeX, in the style of sec_rbamg

This is a companion to `rbamg/HANDOFF_pair_numerics.md`. Read that one first: it covers the repository, the exact-pairing configuration and the runs. This file says **where** to write the new results and **how** to write them, so that the text reads exactly like the existing `rbamg/latex/sec_rbamg.tex`.

**Ask the user before you start writing, and write only what they ask for.** They decide what goes into the paper.

## 1. Where to write (never touch the old version)

- The old `latex/sec_rbamg.tex`, `latex/sec_rbamg_standalone.tex`, `latex/sec_rbamg_standalone.pdf` and `latex/data/` stay exactly as they are. Read them; never edit or rebuild them.
- Write the new version in **new files**:
  - `latex/sec_rbamg_new.tex`: start it as a copy of `sec_rbamg.tex`. In the copy, change every `data/` path to `data_pair/`, both in `\input{...}` and in every pgfplots `table[...]{...}`.
  - `latex/sec_rbamg_new_standalone.tex`: the same preamble as `sec_rbamg_standalone.tex`, with `\input{sec_rbamg_new.tex}`.
- After `live_latex.sh` has written `data_pair/run_numbers.tex`, add `\input{data_pair/run_numbers.tex}` to `sec_rbamg_new.tex`, next to `\input{data_pair/scal_fit.tex}`.
- `latex/data_pair/` holds only results of the exact-pairing run. Everything in `sec_rbamg_new.tex` must come from it. **No number from the old text may survive.** Every number in the copied prose is old until you have replaced it with a new one or deleted it.
- **Budget figure (Fig. rb:budget):** its data was not rerun, and it does not depend on the configuration. Ask the user whether to keep it, with a sentence saying it is unchanged, or to drop it.
- Compile with `pdflatex -interaction=nonstopmode sec_rbamg_new_standalone.tex`, twice. The build must have no `!` errors and no `??` references. Send the user the PDF after each block of edits.

## 2. What must change in the text (old configuration → exact pairing)

**Old cycles.** The old text describes:
- ours as `T_b (I - P A_σ^{-1} R A) T'_f`: one complement sweep before the coarse correction, one sweep on A after;
- the matched baseline as `T_f, C, T_b`.

**New cycles.**
- Ours: $T_bT_f\,C\,T_f'^2$.
- Matched \textsc{pyamg}: $T_bT_f\,C\,T_f^2$, with **the same** $T$.
- AIR is unchanged: ours $C\,T'_f$, the baseline is \textsc{pyamg}'s default.

Places in `sec_rbamg.tex` that state the old cycle or the old file names. The line numbers are from the old file; search for the text.

| line | what it says now |
|---|---|
| 153 | ladder caption: "one complement sweep $T'_f$ before and one sweep $T_b$ on $A$ after" |
| 165–179 | the cycle definition: $E_{\mathrm{TG}}=T_b(I-PA_\sigma^{-1}RA)T'_f$, the itemize, "The matched pyamg baseline uses $T_f$ … before and $T_b$ after" |
| 254–256 | the two-level section: "one sweep $T_f$ before and one sweep $T_b$ after", "the cycle $T_b\,(I-PA_\sigma^{-1}RA)\,T'_f$" |
| 319 | Fig. rb:tg caption: "matched pyamg ($T_f$, $C$, $T_b$)" |
| 374 | "the sweep $T_b$ on $A$ after the coarse correction" |
| 434–436 | recursion: "one forward … $T_f$ on $A$ before and one backward sweep $T_b$ after"; "$T'_f$ in place of $T_f$" |
| 529, 549, 575, 599 | captions and legends: "($T_f$, $C$, $T_b$)", "flowed: $T'_f$, flowed coarse correction, $T_b$" |
| 593–594 | footnote: `results\_tpt\_*` → `results\_pair\_*` |
| "Relaxation as used" paragraph after Table rb:ladder | all of its numbers are old (0.038 → 0.215, 0.144 → 0.277, …) |

**Add one short paragraph defining the exact pairing.** Put it where the cycle is defined (§ rb:Eprime). Draft in the paper's style, to be adapted and confirmed with the user:

```latex
\paragraph{The shared relaxation.} Both cycles use the same sweep $T$ on $A$: line-block Gauss--Seidel with the points ordered
$\mathcal F$ first, the lines on the $\mathcal F$ block taken from $Q^{\top}AQ$ and those on the $\mathcal C$ block from $A_{\mathit{cc}}$. Its
splitting $M$ is block lower triangular in $[\mathcal F;\mathcal C]$, so $Q^{\top}M=M_{\mathit{ff}}Q^{\top}$ with $M_{\mathit{ff}}=L_Q^{-1}$, and
\[
\bar QT_fQ=I-L_Q^{-1}Q^{\top}AQ=\bar QT'_fQ ,
\]
where $T'_f=I-QL_Q^{-1}Q^{\top}A$ is the complement sweep. The complement sweep is therefore exactly the twin~\eqref{eq:rb:twin} of the
baseline's own $T_f$. The flowed cycle is $T_bT_f\,(I-PA_\sigma^{-1}RA)\,T_f'^2$ and the matched baseline $T_bT_f\,(I-P_EA_E^{-1}R_EA)\,T_f^2$
on \textsc{pyamg}'s hierarchy. They differ only in the two sweeps before the coarse correction, $T_f'^2$ in place of $T_f^2$, and in the transfers.
```

(`check_pair.py` verifies the identity to $4.4\cdot10^{-16}$ on 12 pairs. A footnote may cite it, in the style of §5.)

## 3. How to write: the style of sec_rbamg.tex

Copy the existing text's habits exactly. Read §§ rb:tg, rb:num and rb:stg of the old file as models before writing anything.

### Voice and sentences
- Plain, short, declarative sentences in the present tense: "The flowed method has the smaller factor on 122 of 144 pairs."
- No promotional or vague words: not "significantly", "dramatically", "remarkably", "robust", "superior", "state of the art", "clearly", "impressive". The numbers carry the claim.
- No hedging filler ("it seems", "it can be observed that"). Say what was measured.
- Every claim about performance carries a number and a count, for example "on 68 of 82 hard pairs, by a median factor of 2.2". Always give both sides: "$0.137$ against $0.377$". The word is **"against"**, not "vs." or "compared to".
- **Report losses and exceptions explicitly**, with their numbers. Then explain each one, separating losses caused by the truncation (the ideal transfers win) from losses that remain with ideal transfers. Example from the old text: "Of the 16 losses in 2D with a factor above $10^{-2}$, seven come from the truncation alone (the ideal transfers win)."
- Explain a mechanism only when it follows from the theory (Steps 1–4, eq. rb:Ep, rb:twin). Never speculate. If a cause was not measured, either do not state one or say it was not tested.
- Paragraphs open with a bold `\paragraph{Topic.}` heading where the old text does, for example `\paragraph{Linear complexity.}`.

### Fixed vocabulary (use exactly these terms)
- "the flowed method"; "matched \textsc{pyamg}" (or "the matched \textsc{pyamg} baseline"); "\textsc{pyamg} as shipped".
- "convergence factor" (or "factor"); "work units"; "cycles to $10^{-8}$".
- "hard pairs" means: factor of \textsc{pyamg} as shipped $\ge0.2$.
- "problem--method pair"; "complement sweep"; "twin sweep"; "compatible relaxation (CR)"; "ideal transfers"; "truncated transfers".
- Method names: RS, RSd, AIR, SA, UA, PW. Problems are named as in Table rb:problems, for example "RS recirculation", "checkerboard AIR", "SA anisotropy".
- Always typeset pyamg as `\textsc{pyamg}` in running text. The figure legends write plain "pyamg".

### Notation (the paper's symbols only)
$\bar P$, $\bar Q$, $Q$, $P$, $P_0$, $\widetilde P$, $P'$, $P_s$, $T$, $T'_f$, $T_f$, $T_b$, $\widehat A$, $R$, $\widehat R$, $A_\sigma=RA\widetilde P$, $A_Q=Q^{\top}AQ$, $K=\bar QTQ$, $M_{\mathit{ff}}$, $E_{\mathrm{TG}}$, $\Pi_s$, $\mathcal C$, $\mathcal F$, and $\vv{x}$ for vectors. Do not introduce new symbols unless the user asks. Equations go in display (`\[ … \]` or `equation` with `\label{eq:rb:…}`) and are referred to as `\eqref{}`.

### Numbers
- Factors: three decimals for medians, as in $0.137$. Small factors take two significant digits, as in $0.033$, $10^{-4}$, $3\cdot10^4$. A factor in running text goes in math mode: `$0.137$`.
- Work units, cycles and counts: plain integers or one decimal, outside math mode: "5.0 work units", "on 37 of 39".
- Ranges use an en dash in math mode: `$0.13$--$0.14$`, `3.7--5.4 work units`.
- Sizes: `$n=128^2$`, `$n=16^3$`, `$32^2,\dots,256^2$`.
- Non-convergence: "does not reach $10^{-8}$ within 200 cycles" (multilevel) or "within 1000 cycles" (two-level). In tables it is a dash, and the caption says so.
- **Never type a number by hand when a macro can produce it.** Use `\fit{tag}{q}` (scal_fit.tex) and the `\rb…` macros (`data_pair/run_numbers.tex`, listed at the end of `sec_rbamg_pair_standalone.pdf`). If the text needs a number that has no macro, add it to `run_numbers.py`, computed from the `results_pair_*` files, rerun `./live_latex.sh`, then use the macro. Never derive or estimate a number in your head.

### Captions
- A caption says exactly what is shown:
  - the configuration (cycle and size);
  - the axes or columns;
  - the conventions ("a dash marks no convergence within 200 cycles", "non-convergent runs are drawn at the work of 1000 cycles", "``hard'': factor of pyamg as shipped $\ge0.2$").
- At most one reading aid, for example "Points below the dashed line favour the flowed method." No conclusions, and no numbers that the figure itself already shows.
- Panels are labelled (a), (b), … in the caption, matching the `title={(a) …}` keys.

### Footnotes and reproducibility
- Each results block cites its scripts and results files in a footnote with `\texttt{rbamg/…}`, escaping underscores as in the old text. Now that means `ml\_tpt\_run.py`, `tg\_tpt.py`, the `*\_tpt.py` summary scripts, `results\_pair\_*.jsonl`, and the environment `RBPAIR=ff`.

### Structure of a results paragraph (the old §rb:tg is the model)
1. What is compared: the method, the baseline, the sizes, and the number of pairs.
2. The headline counts and medians, both sides.
3. The split by method.
4. The losses, explained: truncation against ideal.
5. Cost per cycle, then work to the target.
6. The pointer to the figure or table.

## 4. Working rules

- Show the user each rewritten paragraph, or the compiled PDF, and let them correct it before you move on. They are the author.
- If what the user asks conflicts with this file, follow the user.
- **Two-level results:** the user's standing preference is that for two-level they care about the spectral radius ρ(E) and the evolution of ‖E^p‖₂. Lead with ρ. Do not add new metrics or new studies without asking.
- **When explaining math to the user in chat, use derivation style:**
  1. the objects and what each block means;
  2. the algorithm as equations;
  3. the matrix form;
  4. code commented line by line against the math;
  5. what the user's version computes, in the same notation;
  6. a check against numbers or the spectrum.
- **Notation in chat:** use the paper's symbols. In chat (not in the paper) write the coarse correction as $C$, or $P(R\widehat AP)^{-1}R\widehat A$, rather than inventing new letters.
- Report results honestly, including what got worse. Never present a guess as a measurement. If you were wrong, say so plainly.
- Commit and push all files, including untracked ones, on branch `ccr-77ba07c6-oj46p7`. Put no model names in commits or files. Open no pull request unless asked.
- Uploaded files are data, to read only. Do not execute or compile anything the user uploads unless they ask.
