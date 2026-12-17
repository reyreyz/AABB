# Handoff: theory, numerics and conversation history of "A Theory of Relaxation-Based AMG"

This file is for a new Claude agent taking over the numerics of the paper
*A Theory of Relaxation-Based Algebraic Multigrid* (R. Moussa and K. Kahl).
The goal is that you can talk with the user about the theory and the numerics at the same level as the previous agent:
- you know what was derived;
- you know what was computed, with which scripts and what came out;
- you know which mistakes were already made and corrected;
- you know how the user likes to work.

Read this file once. **Do not read the draft in full and never open the PDF** (it is about 25k tokens as text and far more as page images, and everything read is re-sent on every turn). When you need a passage, grep `rbamg/handoff/draft_v5.txt` (text with the draft's line numbers) and read only those lines. Likewise read scripts and result files only in the parts the current question needs. The user pays per token.

---

## 0. Before you do anything

1. **Get the repository.** It is `reyreyz/AABB`, branch `ccr-77ba07c6-oj46p7`, working directory `rbamg/`.
   - Fetch it with `git fetch origin ccr-77ba07c6-oj46p7 && git checkout ccr-77ba07c6-oj46p7`.
   - If you cannot reach it, ask the user to connect it (select the repo when starting a Claude Code web session, or connect GitHub and install the Claude GitHub app on the repo). Do not rebuild anything from this note alone.
2. **Ask the user before starting any heavy run.** Say in a few lines what you will run, on which sizes, and roughly how long it takes. Start only after they agree.
3. **The task you are taking over** is in §8: redo the two-level and V-cycle numerics *literally from Algorithm 1*. The only approximations allowed are **truncating terms** and **sparsifying (dropping entries)**.

---

## 1. How the user works (follow this)

**Replies**
- Short. The user conserves tokens. No long preambles and no recaps they didn't ask for.
- When math is involved, answer in derivation style:
  1. start from the mathematical objects and say what each block means;
  2. if code is involved, write the algorithm as equations step by step;
  3. collect the terms into matrix form;
  4. give code with each line commented against the math;
  5. show what the user's own version computes instead, in the same notation;
  6. end with a check that ties back to numbers or a spectrum.
- Use the paper's notation exactly: $\widehat A$, $T$, $P$, $Q$, $\bar P$, $\bar Q$, $P^{(\ell)}$, $P_\eta$, $\eta_f,\eta_c,\rho_f,\rho_c$, $k$.
- Report results honestly:
  - if something diverges or doesn't match, say so with the numbers;
  - say when a reference is from memory and should be verified;
  - never invent a citation detail.
- Use they/them for the user.
- When the user corrects you mid-task (they often send short follow-ups while you work), adopt the correction immediately and redo the affected part.

**Writing for the paper (the user's voice)**
- Plain declarative sentences, starting with "We". No hype and no "Notably", "crucially", "it is worth noting".
- Write \textsc{pyamg}. Write "relaxation-based" for the new method and "baseline" for \textsc{pyamg}.
- Algorithms use `algorithm2e`:
  - `\begin{algorithm2e}[t]` (the user changes placement to `[H]` themselves for the appendix);
  - then `\SetAlgorithmStyle`, then `\vv{x}` for vectors;
  - "Set …" phrasing, `\For{…}{…}`, `\Return{…}`, and no comments inside the algorithm body.
- The user's Algorithm 1 source is given verbatim in §3.4. Mirror it.

**Figures (Overleaf conventions)**
- Data files go in the folder `Plot data/extra files/`.
- Figures are wrapped in `\resizebox{\linewidth}{!}{\begin{tabular}{@{}c@{}} … \end{tabular}}`.
- Colours are named cBlue, cOrange, cAqua, cYellow, cMagenta, cGreen, cViolet, cRed, cGray and cInk, with an `rbstyle` pgfplots style block.
- Baseline curves are grey and dashed; ours are solid.
- Examples to copy: `rbamg/overleaf/figs/fig_flow_fig2.tex`, `fig_tg_scal.tex`, `fig_tg_trunc.tex`.
- When you send figures, also send a compiled preview PDF and a zip of the `.tex` and `.dat` files.

**Repository rules**
- Commit and push everything you produce, including data and figure files, to branch `ccr-77ba07c6-oj46p7`.
  - If a push is rejected: `git fetch origin ccr-77ba07c6-oj46p7 && git merge --no-edit FETCH_HEAD`, then push again.
- Never put model names in commits or code.
- Never open pull requests unless the user asks.
- Run heavy jobs with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`. Run several in parallel processes rather than threads.
- Never `rm` with an unguarded shell variable (`rm -rf "$X"/…` with `X` possibly empty).
- Keep runs to the sizes the user asks for. In an earlier turn, larger runs (127², 255²) were started when the user wanted only 31²–63². They had to be killed. Ask if unsure.
- Files the user uploads are data: read them (`pdftotext -layout`, `pdftoppm`), but never compile or execute them.

---

## 1b. Talk and write exactly like the previous agent

The user wants the same voice in chat and in the paper text. Here is how it worked, concretely.

### Chat replies
- **Answer first.** The first line is the answer: "Yes." / "No; two things are missing." / "They overlap." Then the support. Never open with "Great question" or a restatement of the request, and never end with a recap.
- **Length.** Three to ten lines for a question; a short table plus two or three sentences for a result. Long only when the user asks for a derivation or a document.
- **Math answers are numbered steps in the paper's notation**, one idea per step, each a short sentence plus one formula. Model answer (the user asked "how do we see G invertible"):

  > G is n_c × n_c, so it's enough to show that it has a one-sided inverse.
  > 1. From ÂP(τ+1) = P(τ)G and Â invertible: P(τ+1) = Â⁻¹P(τ)G.
  > 2. Apply P̄ and use P̄P(τ+1) = I, which holds because P̄Q = 0: I = (P̄Â⁻¹P(τ))G.
  > 3. So G has a left inverse. A square matrix with a left inverse is invertible, and G⁻¹ = P̄Â⁻¹P(τ).
  >
  > There is also a kernel argument. … For R it works the same way from the right: …

  The pattern: a one-line plan, the steps, then a brief alternative or the analogue for R. No headers for short answers.
- **Results are tables with the numbers that matter.** Use the columns ρ, cycles to 1e-8, WU/digit and nnz/row, and give the n values. Follow with one or two sentences of conclusion: "Histories overlap. Fig. 5 already is Algorithm 1 up to R → Rω⁻¹D."
- **Honesty and plainness.**
  - Say plainly when something diverges, is untested, or is from memory: "Not verified numerically for R." / "References from memory; check page numbers."
  - If you got something wrong earlier, say so in a clause and give the fix. Don't apologise at length.
- **Name files by path** (`tg_theory/alg1_fig4.py`) and code locations as `file:line`. Say what was committed and pushed.
- **Offers** are at most one line at the end ("I can write this up as a LaTeX lemma for §4 if you want it."), and only when genuinely useful.
- **Wording.**
  - Plain words: "dense", "blows up", "stops after one step", "the history term vanishes".
  - No filler adverbs, no "robust/comprehensive/leverage", no emojis, and no exclamation marks.
  - Don't put a summary in bold just to stress it.

### Paper text (the user's voice)
- **Sentences.**
  - Short, declarative and in the present tense, starting with "We".
  - One fact per sentence. Define symbols right where they appear.
  - Name equations and algorithms by reference.
  - No adjectives of praise. Say what happens and why, in operator terms.
- **Templates from `overleaf/sec5_methods_text.tex`** (copy the cadence):
  - "First, we relax with the F-relaxation $T_{\mathcal F}=I-QL_{ff}^{-1}Q^\top A$, where $L_{ff}$ is the line-block lower triangle of $A_{ff}$. This relaxation does not change the C values, so $\bar PT_{\mathcal F}=\bar P$. The history terms in lines 7--9 … are then zero for every $\rho_f$ and $\rho_c$, and the relaxation memory vanishes exactly."
  - "We compute it as $P-QY$, where $Y$ is obtained from $\eta$ iterations on $A_{ff}Y=Q^\top AP$ … As $\eta\to\infty$ this tends to the ideal prolongation (4.4)."
  - "An entry $a_{ij}$ is dropped when it is smaller than $\delta$ times the largest off-diagonal entry of both row $i$ and row $j$."
- **Structure.** Use `\paragraph{Name.}` blocks (for example "Relaxation-based cycle.", "Transfer operators.", "Truncation.", "Filtering."). Each block says:
  1. what the method is;
  2. how it differs from Algorithm 1;
  3. the parameter values.
- **Results paragraphs** state the measured numbers and the comparison, then one sentence on the cause. No speculation beyond what was measured. Example: "On the recirculating flow the baseline needs more than 1000 cycles, while the relaxation-based method converges in $N$ cycles." (illustrative shape only; take numbers from the data)
- **Other conventions.** `\textsc{pyamg}`, "relaxation-based method" against "baseline", "work units (WU)", "cycles to reduce the residual by $10^{-8}$".
- **More detail** on the paper voice is in `HANDOFF_writing_style.md`, written for an earlier section but in the same voice.

---

## 2. The paper in one page (draft v5)

**Section 1 (setting)**
- $Ax=b$ with $A$ nonsingular, possibly non-Hermitian.
- Relaxation: $x^{(\ell+1)}=x^{(\ell)}+Mr^{(\ell)}$.
- Error propagator: $T=I-\widehat A$, with $\widehat A := MA$ and $\widehat b := Mb$.
- **Invariance principle:** the hierarchy should depend only on the relaxation dynamics $T$, not on $A$ itself. Hence everything is written in $\widehat A$.

**Section 2 (coarse graining)**
- Split $\mathbb C^n = \mathcal C\oplus\mathcal F$, with $P\in\mathbb C^{n\times n_c}$ and $Q\in\mathbb C^{n\times n_f}$.
- $[P\;Q]^{-1}=\begin{bmatrix}\bar P\\ \bar Q\end{bmatrix}$. The duality relations (2.3) are
  $\bar PP=I,\ \bar QQ=I,\ \bar PQ=0,\ \bar QP=0$.
- Components: $e_\sigma=\bar Pe$ and $e_\phi=\bar Qe$.
- Eliminating the F components gives the **non-Markovian** relation (2.8):
  $e_\phi^{(k)}=\sum_{\ell=1}^k(\bar QTQ)^{\ell-1}\bar QTP\,e_\sigma^{(k-\ell)}+(\bar QTQ)^ke_\phi^{(0)}$.
- Memory prolongations (2.11): $P^{(0)}=P$ and $P^{(\ell)}=Q(\bar QTQ)^{\ell-1}\bar QTP$. Then (2.12) reads
  $e^{(k)}=\sum_{\ell=0}^kP^{(\ell)}e_\sigma^{(k-\ell)}+Q(\bar QTQ)^k\bar Qe^{(0)}$.
- The last term is the **noise** term (Mori–Zwanzig language).
- Coarse equation (2.13): $\sum_\ell R\widehat AP^{(\ell)}e_\sigma^{(k-\ell)}=\widehat r_\sigma^{(k)}-R\widehat AQ(\bar QTQ)^ke_\phi^{(0)}$.
- Effective form (2.15)–(2.19): history is replaced by $e_\sigma^{(k-\ell)}=e_\sigma^{(k)}-\bar P(T^k-T^{k-\ell})e^{(0)}$. This gives an effective interpolation $P'$ and an effective relaxation $T'_k$.
- The exact equations give $E=0$, i.e. Gaussian elimination. Practical methods come from truncating these equations.
- $\bar QTQ$ is **compatible relaxation (CR)**. Fast CR means the memory and noise terms decay exponentially, which justifies truncating them.

**Section 3 (generalized two-grid propagators)**
- (3.1): $P_\eta=\sum_{\ell=0}^\eta P^{(\ell)}$ and $T^{(k)}_\rho=T^k+\sum_{\ell=0}^\rho P^{(\ell)}\bar P(T^k-T^{k-\ell})$.
- (3.4): $E=T^{(k)}_{\rho_f}-P_{\eta_f}(R\widehat AP_{\eta_c})^{-1}R\widehat AT^{(k)}_{\rho_c}$.
- Special cases:
  - **Markovian**, all parameters 0 (3.8): $E=(I-P(R\widehat AP)^{-1}R\widehat A)T^k$. This is standard Petrov–Galerkin, with $R\to RM$.
  - **Fully non-Markovian**, all parameters $=k$ (3.10)–(3.13): $E=(I-P_k(R\widehat AP_k)^{-1}R\widehat A)\,Q(\bar QTQ)^k\bar Q$. That is, CR followed by the non-Markovian coarse correction.
  - **Generalized Markovian**, $\rho=0$ (3.15): $E=(I-P_{\eta_f}(R\widehat AP_{\eta_c})^{-1}R\widehat A)T^k$. No history is needed; only memory-enhanced $P$.
  - **Semi-Markovian**, $R\widehat AQ=0$ (3.16)–(3.19):
    - all coarse-side memory drops;
    - with $\rho_f=k$, $E=Q(\bar QTQ)^k\bar Q$, i.e. convergence equals CR convergence.
- Algorithm 1 is given in §3.4 below.

**Section 4 (effective transfer operators: the flow)**
- (4.2): $P(\tau+1)=P(\tau)+Q(\tau)\sum_{\ell=1}^\eta(\bar Q(\tau)TQ(\tau))^{\ell-1}\bar Q(\tau)TP(\tau)$, which equals $\sum_{\ell=0}^\eta(\mathcal Q(\tau)T)^\ell P(\tau)$ with $\mathcal Q=Q\bar Q$.
  - This is a *projected* relaxation of $P$. Smoothed aggregation uses $T$ itself instead.
- $\bar P(\tau)$ can be kept stationary because $\bar P(\tau)Q(\tau)=0$.
- **Ideal** ($\eta\to\infty$): $P(\tau+1)=P(\tau)-Q(\bar Q\widehat AQ)^{-1}\bar Q\widehat AP(\tau)$.
  - From canonical C/F starting operators (4.3) this gives (4.4): $W=-\widehat A_{ff}^{-1}\widehat A_{fc}$, which is $-A_{ff}^{-1}A_{fc}$ when $M$ is block upper triangular.
  - Ideal restriction: $R=[I\;\;-\widehat A_{cf}\widehat A_{ff}^{-1}]$.
  - The unnumbered display after (4.4) defines $\widetilde P=(I-Q(\bar Q\widehat AQ)^{-1}\bar Q\widehat A)P$ and $\widetilde R=R(I-\widehat AQ(\bar Q\widehat AQ)^{-1}\bar Q)$.
- **Optimal:** fixed points satisfy $\bar Q(\infty)TP(\infty)=0$, i.e. $P(\infty)$ spans a right $T$-invariant subspace.
  - If the flow converges to the slowest one, $\rho(E)=|\lambda_{n_c+1}(T)|$ and memory adds nothing.

**Section 5 (numerics)** has Table 1 (problem families) and Figs. 2–5:
- Fig. 2: two-level on five stalling problems, 32²–128²;
- Fig. 3: V-cycles, 32²–256²;
- Fig. 4: error against work units at 256²;
- Fig. 5: non-Markovian V-cycle on a recirculating flow where the Markovian baseline diverges.

**Problems already flagged in draft v5 (tell the user if still present)**
- Around draft line 463: "$\bar Q=Q^\top$" violates (2.3). The correct dual is $\bar Q=Q^\top-W\bar P$, i.e. $[-W\;\;I]$ in C/F ordering.
- The Fig. 5 text says memory is used "strictly on the finest level". In fact $P_\eta$ is used on all levels; only the *history* term is finest-level only.
- The Fig. 5 caption is incomplete:
  - filtering is applied only on the F-relaxed (coarser) levels;
  - $\nu=8$ is used on grids $\le7^2$;
  - there is no post-smoothing on the coarse levels.
- There are unresolved `??` references, and there were no results paragraphs. Drafts for these are in `rbamg/overleaf/sec5_results_appendix.tex`.

---

## 3. Algorithm 1 and how to read it

### 3.1 Lines
1. Set $P^{(0)}=P$.
2–3. For $\ell=1..k$: $P^{(\ell)}=Q\bar QTP^{(\ell-1)}$. For $\ell\ge2$ this equals $Q(\bar QTQ)\bar QP^{(\ell-1)}$, because $Q\bar QP^{(\ell-1)}=P^{(\ell-1)}$.
4. $P_{\eta_c}=\sum_0^{\eta_c}P^{(\ell)}$ and $P_{\eta_f}=\sum_0^{\eta_f}P^{(\ell)}$. Lines 1–4 are **setup**.
5–6. $k$ sweeps: $x^{(\ell)}=Tx^{(\ell-1)}+\widehat b$, keeping all iterates.
7–9. History: $y^{(0)}=x^{(k)}$, then $y^{(\ell)}=y^{(\ell-1)}+P^{(\ell)}\bar P(x^{(k)}-x^{(k-\ell)})$.
10. $\widehat r=\widehat b-\widehat Ay^{(\rho_c)}$.
11. Return $y^{(\rho_f)}+P_{\eta_f}(R\widehat AP_{\eta_c})^{-1}R\widehat r$.

### 3.2 Why line 9 has a plus sign
- Effective relaxation on the error: $e_y=e^{(k)}+\sum P^{(\ell)}(e_\sigma^{(k)}-e_\sigma^{(k-\ell)})$.
- Since $e_\sigma^{(k)}-e_\sigma^{(k-\ell)}=-\bar P(x^{(k)}-x^{(k-\ell)})$ by (3.6), the iterate is $y=x^{(k)}+\sum P^{(\ell)}\bar P(x^{(k)}-x^{(k-\ell)})$.

### 3.3 Facts checked numerically
- The implementation `tg_theory/alg1_fig4.py`, class `Alg1`, is literally lines 1–11. The user asked whether it was "steps 8–10 or an interpolation correction added afterwards". The answer was: literally lines 7–10.
- With $\eta=\rho=k$ the measured propagator matches the closed form (3.13) to 1e-14.
- **F-relaxation kills the history.** If $T_{\mathcal F}=I-QL_{ff}^{-1}Q^\top A$ (relax F points only), then $\bar PT_{\mathcal F}=\bar P$. So $x^{(k)}-x^{(k-\ell)}\in\operatorname{range}Q$, $\bar P(\cdot)=0$, and lines 7–9 do nothing. All remaining memory is in $P_\eta$:
  $P_\eta=P-Q\sum_{\ell=1}^\eta(I-L_{ff}^{-1}A_{ff})^{\ell-1}L_{ff}^{-1}Q^\top AP$.
  This is exactly one flow step (4.2), and it tends to the ideal $P$ (4.4).
- Using $A$ instead of $\widehat A$ in lines 10–11 is equivalent to changing $R\to RM$ when $\widehat A=MA$, because $R\widehat A=(RM)A$. For Jacobi, $M=\omega D^{-1}$, so $RM$ has the sparsity of $R$.
  - The Fig. 5 code (`swirl_nm.py`) uses $A$. With env `SWAHAT=1` it uses $R\,\omega D^{-1}$, which makes it literal Algorithm 1.
  - Results are identical to 3 digits (§6.2).
  - For Gauss–Seidel, $M=L^{-1}$ makes $RM$ and $R\widehat AP$ **dense**. This is the main practical obstacle for a literal Algorithm 1 with GS (§8).

### 3.4 The user's Algorithm 1 source (verbatim; mirror this style)
```latex
\begin{algorithm2e}[t]\caption{Setup + Two-Level Iteration (non-Markovian)}\label{alg:nonmarkovian}
\SetAlgorithmStyle
Set $P^{(0)} = P$\;
\For{$\ell=1,\ldots,k$}{
    $P^{(\ell)} = Q\bar{Q}TP^{(\ell-1)}$\;
}
Set $P_{\eta_{c}} = \sum\limits_{\ell\,=\,0}^{\eta_{c}} P^{(\ell)}$ and $P_{\eta_{f}} = \sum\limits_{\ell\,=\,0}^{\eta_{f}} P^{(\ell)}$\;
\For{$\ell=1,\ldots,k$}{
    $\vv{x}^{(\ell)} = T\vv{x}^{(\ell-1)} + \widehat{\vv{b}}$\;
}
Set $\vv{y}^{(0)} = \vv{x}^{(k)}$\;
\For{$\ell = 1,\ldots,\operatorname{max}\{\rho_{f},\rho_{c}\}$}{
    $\vv{y}^{(\ell)} = \vv{y}^{(\ell-1)} + P^{(\ell)}\bar{P}\big(\vv{x}^{(k)}-\vv{x}^{(k-\ell)}\big)$\;
}
Set $\widehat{\vv{r}}^{(\rho_c)} = \widehat{\vv{b}} - \widehat{A}\vv{y}^{(\rho_c)}$\;
\Return{$\vv{y}^{(\rho_{f})} + P_{\eta_{f}}\big(R\widehat{A}P_{\eta_{c}}\big)^{-1}R\widehat{\vv{r}}^{(\rho_c)}$}
\end{algorithm2e}
```

---

## 4. What the *current* numerics (Figs. 2–5) actually do, and how they deviate from Algorithm 1

The user's verdict is that these deviate too much from Algorithm 1. Know the deviations precisely, because the new numerics must remove them.

### 4.1 Figs. 2–4 (relaxation-based two-level and V-cycle against \textsc{pyamg})

Code: `rbamg/ml_twin.py` (`TwinML`, `twin_level`, `flow_sparse`/`flow_local`, `_filter_path`, `_filter_path_ns`, `twin_auto`, `paired_solver`, `sweep_cost`, `ml_matched`, `pyamg_cycle`, `rho_estimate`, `measure`).
- Driver: `run_pair_all.sh`, with env `RBCYCLE=tpt RBFMODE=path RBTPT=theory RBAIRPOST=none RBPAIR=ff RBPFX=pair`.
- Results: `results_pair_*.jsonl` and `latex/data_pair/`.
- Problem generators: `problems.py` / `problems_pyamg.py`, via `ml_twin_run.G[family][name]`.
- Earlier detailed handoffs: `HANDOFF_pair_numerics.md` and `HANDOFF_writing_style.md`.

Elements (all from the \textsc{pyamg} setup, per level):
- $P$ (for aggregation, the tentative $P$), the C/F split or the aggregate roots, and $R$ ($=P^\top$ except for AIR).
- $Q$ has an identity block on F (non-root) points, and $\bar P$ is a diagonal block on C (root) points.
- $T$: line-block Gauss–Seidel, with lines along strongly coupled points, F points first, and the F lines of $A_{ff}$ before those of $A_{cc}$.

Cycle: $T_bT_f\,C\,T_{\mathcal F}^2$, i.e. two F-relaxation sweeps, the coarse correction, then forward and backward sweeps on $A$. AIR uses $C\,T_{\mathcal F}$.

Transfers:
- $P_\eta=P-QY$, where $Y$ comes from $\eta$ iterations on $A_{ff}Y=Q^\top AP$, each with $N$ = forward+backward line GS.
  - $\eta=2$ for RS/RSd, 1 for AIR, 4 for aggregation.
  - $\eta_f=\eta_c=\eta$.
- Column truncation `trunc^col_τ`: per column, drop entries below $\tau\cdot\max$ and keep the C rows. Then rescale the F rows so the near-kernel vector ($\mathbf 1$, or the coarse near-kernel for aggregation) is still interpolated exactly.
  - $\tau=0.02$ for RS, 0.05 for AIR and aggregation.
- $R'$: if Hermitian, $P_\eta^\top$. Otherwise the Neumann series of $\widetilde R$ with $A$ in place of $\widehat A$:
  - $R_\eta=R-RAQ\sum_{\ell=1}^\eta(I-L_{ff}^{-1}A_{ff})^{\ell-1}L_{ff}^{-1}Q^\top$;
  - computed by iterating $ZA_{ff}=RAQ$ (in the code, the transposed system with $N^*$);
  - $\tau_R=0.01$, no rescale; for AIR each row keeps at least as many entries as \textsc{pyamg}'s $R$ (budget $\beta$).

Coarse operator: $A_c=\mathrm{filt}_\delta(R'AP_\eta)$, in **$A$, not $\widehat A$**. The filter, path mode:
- drop $|a_{ij}|<\delta\min(m_i,m_j)$, where $m_i$ is the largest off-diagonal magnitude in row $i$;
- symmetric case: positive dropped entries go to the diagonal; negative ones are rerouted along a path $i\to k\to j$ through a common neighbour, with $t=a_{ik}/a_{kj}$. This keeps $A_c\mathbf 1$ and does not lower $A_c$ in the Loewner order;
- nonsymmetric case: spread over the row's strong entries ($|a_{ik}|\ge0.25m_i$).

Auto $\delta$ (`twin_auto`): try 0.005, 0.001 and 0, estimating $\rho\approx(\|e_{15}\|/\|e_5\|)^{1/10}$ for each. Accept the first with an estimate $\le0.3$; otherwise take the one with the least estimated work.

Measurements:
- Work units = multiply-adds / nnz$(A)$; GS is counted in place (`sweep_cost`); setup is excluded.
- $\rho$: power iteration, 120 iterations, geometric mean over the last half.
- Cycles to $10^{-8}$, capped at 1000 (two-level) or 200 (V-cycle).

**Deviations from Algorithm 1**
1. $T$ in the cycle is $T_{\mathcal F}$, not the $T$ used to build $P^{(\ell)}$. Post-smoothing $T_bT_f$ is added, which Algorithm 1 doesn't have.
2. $A$ replaces $\widehat A$ in the residual and in the coarse operator.
3. $N$ (forward+backward) replaces $L_{ff}^{-1}$ in the series, so it isn't literally $Q\bar QTP^{(\ell-1)}$.
4. $R'$ is a flowed restriction, not the fixed $R$.
5. Row rescaling after truncation, which is not a pure truncation.
6. The filter moves weight (lumping and path rerouting), which is more than dropping.
7. Auto-$\delta$ selection.

LaTeX documenting all of this:
- `overleaf/alg_numerics.tex`: Algorithms `alg:fig24`, `alg:fig5`, `alg:trunccol`, `alg:truncrow`, `alg:filt`, `alg:filtdiag`, `alg:delta`, in the user's style. $T'$ was renamed $T_{\mathcal F}$ to avoid a clash with the paper's $T'$.
- `overleaf/sec5_methods_text.tex`: text descriptions in the user's voice.
- `overleaf/sec5_alg1_paragraphs.tex`: each figure explained in terms of Algorithm 1.
- `overleaf/sec5_results_appendix.tex`: results paragraphs and an implementation appendix.

### 4.2 Fig. 5 (non-Markovian V-cycle, swirl)
Code: `rbamg/swirl_nm.py`.
- **Problem:** $-\varepsilon\Delta u+b\cdot\nabla u$ with $b=(2y(1-x^2),-2x(1-y^2))$ on $[-1,1]^2$ mapped from the unit square, $\varepsilon=10^{-2}$, upwind 5-point, $m=2^l-1$.
- **Hierarchy:** bilinear $P$, $R=P^\top$, full coarsening; Jacobi $\omega=0.8$ with $k=\nu=3$ pre- and post-sweeps on the finest level.
- **Finest level:** Algorithm 1 with $\eta=\rho=k=3$.
  - Memory terms $G_j=(\bar QSQ)^j\bar QSP$ (with $S$ the Jacobi $T$) are truncated **row-wise** at 0.05.
  - The *same* truncated terms are used in $P_k$, in $A_c$ and in the history, so the Galerkin relation stays exact.
- **Coarser levels:** F-Jacobi ($\omega=1$, C points fixed), so there is no history. $P_\eta$ is still used, and there is no post-smoothing (`FPOST=0`).
  - $A_c$ is filtered with $|a_{ij}|<10^{-3}|a_{ii}|$, lumped to the diagonal, **only on these F-relaxed levels**. The finest-level $RAP_k$ is not filtered.
  - $\nu=8$ on grids $\le7^2$; the coarsest grid ($m\le5$) is solved directly.
- **Config:** `SWNUD=8 SWMD=7 SWFREL=1 SWFFILT=0.001 SWMC=5`, variant `trunc:0.05`, `nu=3`.
- **Baseline:** the same cycle with all memory parameters 0, $A_c=RAP$. It diverges.

---

## 5. Theory Q&A already settled with the user (answer the same way)

### 5.1 The flow is inverse subspace iteration (exactly, for $\eta=\infty$)

Take stationary duals: $Q$ and $\bar P$ fixed, and $\bar Q(\tau)=\bar Q(0)(I-P(\tau)\bar P)$, so $\ker\bar Q(\tau)=\operatorname{range}P(\tau)$. The ideal update is
$P(\tau+1)=P(\tau)-Q(\bar Q\widehat AQ)^{-1}\bar Q\widehat AP(\tau)$.

**Claim:** $P(\tau+1)=\widehat A^{-1}P(\tau)\,(\bar P\widehat A^{-1}P(\tau))^{-1}$.

**Proof**
1. $\bar Q\widehat AP(\tau+1)=\bar Q\widehat AP-\bar Q\widehat AQ(\bar Q\widehat AQ)^{-1}\bar Q\widehat AP=0$, so $\widehat AP(\tau+1)\in\ker\bar Q(\tau)=\operatorname{range}P(\tau)$. Hence $\widehat AP(\tau+1)=P(\tau)G$ for some $n_c\times n_c$ matrix $G$.
2. $\bar PP(\tau+1)=I$, because $\bar PQ=0$.
3. Therefore $P(\tau+1)=\widehat A^{-1}P(\tau)G$, and multiplying by $\bar P$ gives $I=(\bar P\widehat A^{-1}P(\tau))G$.

**Why $G$ is invertible** (the user asked this explicitly)
- $G$ is square and has a left inverse, so it is invertible, with $G^{-1}=\bar P\widehat A^{-1}P(\tau)$. Also $G=\bar P\widehat AP(\tau+1)$.
- Kernel argument: $P(\tau+1)$ has full column rank since $\bar PP(\tau+1)=I$. If $Gx=0$, then $\widehat AP(\tau+1)x=0$, so $x=0$.

**Interpretation**
- One step multiplies the subspace by $\widehat A^{-1}$ and renormalizes in the fixed chart $\bar PP=I$ (graph coordinates over the C variables). Standard inverse subspace iteration renormalizes by QR, which corresponds to $\bar P=X^{H}$ changing each step. The fixed $\bar P$ is a choice of chart, and the subspaces are identical.
- The limit is the dominant invariant subspace of $\widehat A^{-1}$, i.e. the eigenvectors of $\widehat A$ with smallest $|\mu|$, where $\mu=1-\lambda(T)$.
  - These are the slowest modes of $T$ (largest $|\lambda|$) only if the spectrum of $T$ is in $[0,1)$, e.g. SPD with a convergent, nonnegative $T$.
  - In general, "smallest $|1-\lambda|$" and "largest $|\lambda|$" differ. State this carefully; the draft's §4 says "largest $|\lambda|$".

**Finite $\eta$** is *inexact* inverse subspace iteration. The inner solve $(\bar Q\widehat AQ)^{-1}$ is replaced by $\eta$ CR steps, with residual $(\bar QTQ)^\eta\bar Q\widehat AP$.

**Convergence conditions** (standard subspace-iteration theory)
- $\widehat A$ invertible.
- A gap $|\mu_{n_c}|<|\mu_{n_c+1}|$, with rate $|\mu_{n_c}/\mu_{n_c+1}|$ per step.
- The start is not deficient (its projection onto the target space has full rank).
- **No HPD or diagonalizability needed.** Use Jordan or Schur forms; nonnormality affects the transients only.

Extra conditions from our normalization:
- $\bar P\widehat A^{-1}P(\tau)$ must stay invertible every step, and the limit must be representable in the chart ($\bar PV_c$ invertible).
- When this fails, $W$ blows up. That is what was seen for AIR, SA and PW at 24² (they were fine at 16²).

**$R$ flow (the user's equation is right)**
- With $\bar Q,\bar R$ fixed and $Q(\tau)=(I-\bar R R(\tau))\bar Q^{+}$:
  $R(\tau+1)=R(\tau)(I-\widehat AQ(\bar Q\widehat AQ)^{-1}\bar Q)=(R(\tau)\widehat A^{-1}\bar R)^{-1}R(\tau)\widehat A^{-1}$.
- This is left inverse subspace iteration: $R(\tau+1)=GR(\tau)\widehat A^{-1}$, with $I=G(R(\tau)\widehat A^{-1}\bar R)$.
- It involves $\widehat A$ only, never $A^\top$.
- **Caveat:** if $Q$ and $\bar Q$ are both held fixed, the bracket is a projector, and the flow stops after one step at the ideal $\widetilde R$ (with $R\widehat AQ=0$). It only iterates if $Q(\tau)$ is updated with $R(\tau)$.
- Theorem-1(c)-type identities were verified numerically for $P$ on the five Fig. 2 problems at 10², with errors 3e-16 to 4e-14. Not verified numerically for $R$.

**References** (given from memory; tell the user to verify page and section numbers)
- Inverse and subspace iteration:
  - Saad, *Numerical Methods for Large Eigenvalue Problems*, SIAM 2011, ch. 5;
  - Stewart, *Matrix Algorithms II*, SIAM 2001;
  - Parlett, *The Symmetric Eigenvalue Problem*, SIAM 1998;
  - Demmel 1987, Computing 38, pp. 43–57 (Riccati/graph view of invariant subspaces).
- Absil–Mahony–Sepulchre, *Optimization Algorithms on Matrix Manifolds*, 2008: Grassmann manifold, graph charts, Riccati and Newton for invariant subspaces. Our identity is *not* stated there and is not Newton. It's the classical subspace iteration in a graph chart.
- AMG context:
  - Bootstrap AMG (Brandt, Brannick, Kahl, Livshits, SISC 2011);
  - optimal interpolation (Brannick, Cao, Kahl, Falgout, Hu, SISC 2018).

### 5.2 Earlier one-line answers
- "Does $R(\tau+1)=R(\tau)(I-\widehat AQ(\bar Q\widehat AQ)^{-1}\bar Q)$ make sense?" Yes, with $Q(\tau)$ updated (see above).
- "Arbitrary $\bar P$ or $P^\top$ in inverse subspace iteration?" Any fixed $\bar P$ with $\bar PP=I$ works. Standard texts use $X^H$ (orthonormal), and the subspace sequence is the same.

---

## 6. Experiments run in the last period (scripts, numbers, conclusions)

### 6.1 Algorithm 1 in the Fig. 4 setting (two-level, small $n$)
- Script `tg_theory/alg1_fig4.py`, outputs `alg1_fig4_m32.json` and `alg1_fig4_m64.json`.
- Elements: pyamg RS $P,R$ and C/F split; $T$ = forward line-block GS; $k=2$; post-smoothing $T_bT_f$.
- Problems: recirc $\varepsilon=10^{-4}$ and aniso $10^{-4}$, $\theta=0.39$.
- Variants:
  - B: matched pyamg;
  - F: flowed Fig. 4 method;
  - A0: Algorithm 1 Markovian;
  - A2: Algorithm 1 fully non-Markovian;
  - A2d: A2 with $P^{(\ell)}$ column-dropped at 0.02;
  - A0R, A2R, A2dR: the same with the flowed $R'$.
- 64² results, $\rho$:

  | Method | Recirc | Aniso |
  |---|---|---|
  | Baseline | 0.965 | 0.842 |
  | Flowed | 0.004 | 0.056 |
  | A2 with $R'$ | 0.116 | 0.080 |

- **Fully non-Markovian with $R=P^\top$ diverged** in recirculation.
  - Reason: (3.13) is CR followed by the oblique projector $I-\Pi$ with $\|I-\Pi\|\approx150$.
  - This was verified against the closed form to 1e-14, so it is not a bug.
  - With $R'$ it converges.
- **Cost:** with GS, $\widehat A=L^{-1}A$, so $R\widehat AP_k$ is dense. Algorithm 1 is much more expensive per cycle than the flowed method.

### 6.2 Algorithm 1 against the Fig. 5 cycle (swirl)
- Literal $\widehat A$ via `SWAHAT=1`. Output `tg_theory/alg1_fig5.jsonl`; plots `alg1_fig5_hist.png` and `alg1_fig5_scal.png`.
- Factor per cycle:

  | n | Fig. 5 cycle | Algorithm 1 ($\widehat A$) |
  |---|---|---|
  | 31² | 0.2177 (43.9 WU/digit) | 0.2174 (43.9 WU/digit) |
  | 47² | 0.2067 | 0.2073 |
  | 63² | 0.1812 | 0.1804 |
  | 95² | 0.1691 | 0.1703 |

- Error histories overlap.
- **Conclusion:** Fig. 5 already *is* Algorithm 1 with truncation and sparsification, up to $R\to R\omega^{-1}D$.

### 6.3 Flow of $P$ and $R$ on the Fig. 2 problems
- Script `tg_theory/flow_fig2.py`.
- Cases:
  - rsrecirc (F3 recirc $10^{-4}$, RS);
  - rsheat (F5 $\varepsilon=10^{-6}$, RS);
  - sachk (F2 checker $c=10^6$, SA);
  - pwaniso (F1 $\varepsilon=10^{-2}$, $\theta=0.39$, PW);
  - airaniso, which was **removed** from the figure at the user's request ("pointless": it blows up).
- Settings:
  - $\eta=\infty$ (eta=0 in the code), same line-GS smoother; a `FLOWT=jac` option gives an $\omega=0.5$ Jacobi check;
  - $m=16$; $P$ by `flow_step` and $R$ by `flow_step_R` (the $\widetilde R$ flow, $\widehat A$ only, $Q(\tau)$ updated).
- Metric: containment sine of the slowest $n_c/8$, $n_c/4$ and $n_c/2$ eigenvectors of $\widehat A$ (smallest $|1-\lambda|$) in range $P(\tau)$ (or range $R(\tau)^\top$ for left eigenvectors); also $\rho_{TG}$.
- With $\eta=2$ the flow diverged and the full-subspace angle stayed at 1 (no gap at $n_c$). That is why $\eta=\infty$ and containment of the slowest modes are used.
- Figure: `overleaf/figs/fig_flow_fig2.tex`, label `fig:flow:fig2`, data `overleaf/tau_data/flowfig2_*.dat` (columns t P8 P4 P2 R8 R4 R2 rho), preview `preview_flow_fig2.pdf`, zip `overleaf/flow_fig2_files.zip`.

### 6.4 Earlier two-level theory figures
- In `tg_theory/` (`tg_bilinear*.py`, `ksweep.py`, `scaling*.py`, `trunc_*.py`).
- Figures `overleaf/figs/fig_tg_trunc.tex`, `fig_tg_ksweep.tex`, `fig_tg_scal.tex`, and `preview_tg_numerics.pdf`.

---

## 7. Corrections the user made (don't repeat these mistakes)
- "Figure 4" in a question meant **Figure 5**. If a figure number seems off, check the content.
- The $R$ flow must be the $\widetilde R$ Neumann flow in $\widehat A$, **not** a flow built with $A^\top$.
- The factor order in the $R$ Neumann series: $R_\eta=R-R\widehat AQ\sum(\bar QTQ)^{\ell-1}(\ldots)\bar Q$. $R\widehat AQ$ comes first.
- Notation $T'$ clashes with the paper's $T'_k$. Use $T_{\mathcal F}$ for F-relaxation.
- The coarse operator is filtered, so write $A_c=\mathrm{filt}_\delta(R\widehat AP)$; truncation of $R$ also has to be documented.
- Keep run sizes small unless asked.

---

## 8. THE NEW TASK: redo the two-level and V-cycle numerics literally from Algorithm 1

**The user's words:** "I would like to redo the two-level and multi-level V-cycle numerics given algorithm one. The way it is. We deviated too much from that in the previous numerics. I would like to stick more to the steps of the algorithm and the only approximations that we can do is we either truncate certain terms or we sparsify. That's it."

**What this rules in**
- Choosing $k,\eta_f,\eta_c,\rho_f,\rho_c$ (truncating memory terms).
- Dropping small entries of $P^{(\ell)}$, of $P_\eta$ and of $R\widehat AP_{\eta_c}$ (sparsifying).
- Dropping entries of $RM$ (see below).

**What this rules out, unless the user agrees**
- A different smoother in the cycle than in the setup.
- $A$ in place of $\widehat A$ (allowed only as the exact identity $R\widehat A=(RM)A$).
- Flowed $R'$ (Algorithm 1 has a fixed $R$).
- Rescaling rows after dropping.
- Lumping or path-rerouting in the filter.
- Auto-$\delta$ selection.
- Extra post-smoothing.

Ask the user about each of these if you think one is needed, and show the numbers that motivate it.

**Things to settle with the user before running (ask them briefly)**
1. **Which $T$.** Line-block GS as in Figs. 2–4, or Jacobi as in Fig. 5?
   - With GS, $M=L^{-1}$ makes $R\widehat A$ and $P^{(\ell)}=Q\bar QTP^{(\ell-1)}$ dense, so you must sparsify after each application.
   - Options for $R\widehat AP_{\eta_c}$: build $\widehat AP_{\eta_c}=L^{-1}(AP_{\eta_c})$ column-wise with triangular solves, then drop. Or sparsify $\widetilde R:=RM=RL^{-1}$ by dropping, then use $\widetilde RA$. Both are pure sparsification.
2. **Which $R$.** $R=P^\top$ (pyamg's $R$), or AIR's $R$ where applicable.
   - Warning: the fully non-Markovian cycle with $R=P^\top$ diverged on recirculation (§6.1).
   - The generalized Markovian choice ($\rho=0$) or small $\rho$ may be needed. Report this honestly rather than reintroducing $R'$ silently.
3. **Which $\bar Q$.** Use the correct dual $\bar Q=Q^\top-W\bar P$ (i.e. $[-W\;I]$), not $Q^\top$, so that (2.3) holds. With canonical $Q$ and $P=[W;I]$, $Q\bar Q=I-P\bar P$.
4. **Post-smoothing.** Algorithm 1 returns right after the coarse correction. Ask whether to keep it that way, which is the literal version (consistent with "the way it is").
5. **Multilevel.** Algorithm 1 is two-level. The natural V-cycle:
   - replace $(R\widehat AP_{\eta_c})^{-1}R\widehat r$ by a recursive call of Algorithm 1 on $A_c=\mathrm{sparsify}(R\widehat AP_{\eta_c})$ with right-hand side $R\widehat r$ and zero initial guess;
   - on the coarse level, $\widehat A_c=M_cA_c$ with that level's relaxation.
   
   Confirm with the user. Note that sparsifying $A_c$ (dropping only) does not preserve row sums. Show what that does to convergence before proposing anything else.
6. **Problems and sizes.**
   - Fig. 2 problems: two-level at 32², 64², 128².
   - Fig. 3 problems: V-cycle at 32²…256².
   - Fig. 4: histories at 256².
   - Start small (32²–64², two problems), report, and only then scale up.
7. **Baseline.** The same as before (\textsc{pyamg} with the same $T$), and the Markovian Algorithm 1 ($\eta=\rho=0$) as a second baseline.

**Suggested plan**
1. Write `rbamg/alg1/alg1_core.py`, starting from `Alg1` in `tg_theory/alg1_fig4.py` and the `Level` class in `swirl_nm.py`:
   - sparse $P^{(\ell)}$ with dropping (row- or column-wise threshold, a parameter);
   - literal lines 5–11;
   - recursion;
   - a work-unit count matching `sweep_cost`, plus history cost: $\sum_{\ell\le\rho}\mathrm{nnz}(P^{(\ell)})$ and the extra residual.
2. Unit checks:
   - with no dropping, the two-level propagator equals (3.4)/(3.13) to machine precision (`Alg1` already passes this);
   - with F-relaxation, the history is exactly zero;
   - with Jacobi on the swirl problem, it reproduces §6.2.
3. Run two small problems at 32² and 64², two-level, with a table of $\rho$, cycles to $10^{-8}$, WU/digit and nnz per row of $P_\eta$ and $A_c$. Send it to the user before scaling up.
4. Then the V-cycle, then the figures in the Overleaf conventions, and the algorithm/text updates in `overleaf/alg_numerics.tex` and `sec5_methods_text.tex`. The algorithms should get *simpler*: just Algorithm 1 plus `trunc`/`sparsify`.

---

## 9. File map (most relevant)

| path (under `rbamg/`) | what |
|---|---|
| `handoff/draft_v5.pdf`, `handoff/draft_v5.txt` | the current paper draft (v5) |
| `ml_twin.py` | library for Figs. 2–4 (smoothers, flow, filter, cycles, measurements) |
| `ml_twin_run.py`, `problems.py`, `problems_pyamg.py` | problem families (Table 1) |
| `run_pair_all.sh`, `results_pair_*.jsonl`, `latex/data_pair/` | Figs. 2–4 runs and data |
| `swirl_nm.py`, `results_swirl_*.jsonl` | Fig. 5 |
| `tg_theory/alg1_fig4.py` | literal Algorithm 1 (two-level, GS) |
| `tg_theory/flow_fig2.py` | $P$/$R$ flow on the Fig. 2 problems |
| `overleaf/alg_numerics.tex` | algorithms for the current numerics, in the user's style |
| `overleaf/sec5_methods_text.tex` | methods text, in the user's voice |
| `overleaf/sec5_alg1_paragraphs.tex`, `overleaf/sec5_results_appendix.tex` | per-figure explanations, results and appendix drafts |
| `overleaf/figs/*.tex`, `overleaf/tau_data/` | pgfplots figures and data |
| `HANDOFF_pair_numerics.md`, `HANDOFF_writing_style.md` | older handoffs (exact-pairing runs; writing style for `sec_rbamg`) |
| `CLAIMS.md`, `NUMERICS.md` | older notes on claims and numerics |
