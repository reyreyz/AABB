# Non-trivial twins: Example 1 without injections

Scripts: `twin_nontriv.py` (general splitting, multilevel V-cycle), `twin_nontriv_search.py` (random search).
Data: `results_twin_nontriv_search*.jsonl`.

## 1. Objects

Example 1 uses $P=[W_0;I]$, $Q=Q_0$, $Q^\sharp=[I,-W_0]$, $P^\sharp=[0\;I]$, $\widehat R=[0\;I]$ and F-relaxation:
$Q$, $P^\sharp$ and $\widehat R$ are injections.

General sparse splitting on one level (F/C block order):

- $P=[W;I]$, $Q=Q_0+PZ$ with $Z$ sparse ($n_c\times n_f$).
- $B=[P\;Q]$ gives $Q^\sharp=[I,\,-W]$ and $P^\sharp=[-Z,\;I+ZW]$. Neither $Q$ nor $P^\sharp$ is an injection once $Z\ne0$.
- Smoother $M$ (F-Jacobi), complementary smoother $T_Q=I-QQ^\sharp MA$.
- Right twin $P'=T_Q^{d_P}P$; left twin $R'=R_0(I-AQQ^\sharp M)^{d_R}$, $R_0=[V\;I]$ (one-point of $A^{\mathsf T}$, AIR's local
  $R$, or $P'^{\mathsf T}$).
- Two-grid error $E=(I-P'(R'AP')^{-1}R'A)\,T_Q^{\nu}$. With $d_P=\nu$ this is $(I-\Pi')\,QK_Q^{\nu}Q^\sharp$ with the CR
  propagator
  $$K_Q=I-Q^\sharp MAQ=K-BZ,\qquad K=I-D_{ff}^{-1}A_{ff},\quad B=D_{ff}^{-1}(AP)_F .$$

## 2. Two mechanisms found

**(a) Anchored splitting.** Take the anchor $P_A=[W_A;I]$ with $W_A$ after $d_A$ F-Jacobi sweeps from one-point
interpolation. Then $(AP_A)_F\approx0$, so $K_Q\approx K$ for any $Z$: the near-nilpotency of $K$ on transport, which
drives Example 1, survives a non-trivial complement. Choosing $Z$ freely and arbitrary $R_0$ then gives convergence
equal to Example 1's. For $\varepsilon=0$, $(AP')_F\approx0$ also makes $R'AP'=R'_C(AP')_C$, so the restriction is
inert as well.

**(b) Coordinate cycle.** With $x=Pc+Qf$, $T_Q$ leaves $c=P^\sharp x$ fixed and acts as $f\leftarrow K_Qf+H_Qc+Q^\sharp Mb$.
A non-trivial $Q$ is paid once per cycle (conversion), not per sweep. With F-Jacobi the F-residual is free:
$r_F=D_{ff}(K_Qf+h-f)$, so a non-injection $R'$ does not need the F-rows of $A$ either. This requires exact
$K_Q$, $H_Q$; truncating them makes the sweeps converge to a perturbed system (factor 1.000).

## 3. Results: Example 1 problems, $b=Ax_{\mathrm{rand}}$, $x^{(0)}=0$, residual $10^{-10}$

Non-trivial twin: $d_A=3$, $Z=-\operatorname{diag}(R_0AP_A)^{-1}R_0AQ_0$ (one Jacobi step to $R_0AQ=0$, dropped
at 0.3 of the row maximum), $R_0$ = AIR local restriction (PyAMG `local_air`, θ 0.05, degree 1), $d_P=1$
(updates below $10^{-3}$ dropped), $\nu=3$, coordinate cycle. Work counts every nonzero including diagonal scalings,
injections and the coarsest LU (stricter than Example 1's rule; the trivial twin under this rule is given for reference).

| problem | m | non-trivial twin: cycles / WU / op.cx | trivial twin (same rule): cycles / WU | PyAMG default AIR (Example 1 count) |
|---|---|---|---|---|
| stagnation | 90 | 4 / 38.1 / 3.48 | 4 / 24.8 | 72.6 |
| | 180 | 4 / 43.3 / 3.71 | 4 / 26.1 | 79.4 |
| | 360 | 4 / 50.9 / 4.07 | 5 / 35.7 | 89.8 |
| | 720 | 5 / 71.6 / 4.27 | 5 / 36.8 | 94.8 |
| curved | 90 | 4 / 44.5 / 3.76 | 4 / 26.5 | 84.0 |
| | 180 | 4 / 51.3 / 4.12 | 4 / 28.6 | 90.7 |
| | 360 | 4 / 55.9 / 4.25 | 5 / 37.3 | 97.7 |
| | 720 | 5 / 77.1 / 4.42 | 5 / 39.1 | 115.5 |
| jump | 90 | 4 / 24.9 / 2.46 | 4 / 16.9 | 44.8 |
| | 180 | 4 / 25.6 / 2.60 | 4 / 17.3 | 47.3 |
| | 360 | 4 / 43.7 / 2.98 | 4 / 20.8 | 58.7 |
| | 720 | 4 / 50.2 / 3.24 | 4 / 21.0 | 59.0 |

The non-trivial twin keeps Example 1's 4–5 cycles at every size and is 1.2–1.9× cheaper than AIR; the trivial twin
is 1.6–2.4× cheaper than the non-trivial one.

## 4. Negative results (same problems unless stated)

| variant | outcome |
|---|---|
| $Q=Q_0+PZ$ with one-point $P$ (no anchor), $Z$ = PG Jacobi or L2 complement | op.cx 10–16 or 9–36 cycles: $(AP)_FZ$ destroys the nilpotency of $K$ |
| $Z$ minimizing $\lVert K-BZ\rVert_F$ column-wise (1, 2, 4 coarse columns per F-point) | no gain; diverges with 4 |
| Jacobi on all points / F-C Jacobi as $M$ | diverges / op.cx 10–15 |
| ε>0 (stagnation, boundary layer, recirculating, ε=1e-3/1e-2): any $R$ (P'^T, P^T, AIR, left twin) | same h-dependence as the trivial twin (e.g. 8→12→15 cycles) — the CR factor, not the projection, degrades |
| ε>0 with the anchored non-trivial twin | worse than the trivial twin (recirculating 1e-3: 54 cycles at m=360) |
| GS on the coordinate matrix with Jacobi-built $P'$ | inconsistent twin; diverges on recirculating at m≥180 |
| random search v1 (1405 configurations, 7 problems) | no fully non-trivial configuration within 3× of the trivial twin's work (assembled $G$; superseded by the coordinate cycle) |

## 5. Open

- An *active* non-trivial complement: in the dense two-grid runs (`results_twin_sgd_twogrid.jsonl`, m=15, Jacobi on all
  points), optimizing $Z$ jointly with $W,V$ lowers $\rho$ far below $W,V$ alone (recirculating 0.020 → 0.009, lognormal
  0.106 → 0.020). Extracting a closed-form rule from the optimized $Z$ is in progress.

## Update: fused coarse path, and the problems with diffusion (ε>0)

**Example 1 (ε=0), non-trivial twin with the fused coarse path** (`fuse=1`, zero initial guess, so r_C = b_C − (AQ)_C f).
WU at m = 90/180/360/720:

| problem | WU |
|---|---|
| stagnation | 30.4/33.5/39.5/58.3 |
| curved | 35.6/40.2/44.0/62.0 |
| jump | 21.3/21.5/31.8/35.1 |

This is about 7–10% below the earlier run and 1.7–2.1× below AIR.

**Least-squares complement Z_ls with a Petrov–Galerkin R (Jacobi on all points, R0 = directᵀ, dR=2): negative result.**

- Without regularization, the entries of Z_ls reach 4–11 and R'AP' gets negative diagonals on coarse levels.
- With ridge regularization (`zreg`) it converges and cuts cycles (recirculating 68→22, stag3 33→17 vs Z=0). But operator complexity rises to 7–12, so WU never improves, and lognormal still fails.
- Inside the trivial F-relaxation twin, Z_ls leaves the cycle counts unchanged.
- The trivial twin's growth with n (stag3 7→10→13→20) is the same with only two levels. So the cause is F-Jacobi on the finest A_ff as the problem becomes relatively more diffusive under refinement, not the complement.

**Non-trivial twins that work on ε>0** (W from direct interpolation, R0 = local AIR, coordinate cycle). Columns are m = 127/255/511 (trivial twin and AIR at 511 only), cycles/WU:

| variant | stag3 | blayer | recirc3 |
|---|---|---|---|
| F-relax, ν=3, drop 0.1 | 11/78, 13/110, 16/147 | 14/109, 14/123, 18/128 | 15/111, 37/325, fails |
| FC-relax (ω_C=0.5), ν=3, drop 0.1 | 11/147, 12/173, 14/218 | 11/161, 11/181, 15/213 | 14/202, 14/205, 13/200 |
| trivial twin, m=511 | 20/307 | 35/294 | 30/562 |
| PyAMG AIR, m=511 | 14/316 | 18/203 | 11/305 |

The FC variant is flat in n on all three problems and is at or below AIR at m=511. The F variant is 2.1× below AIR on stag3 and 1.6× on blayer, but breaks down on recirc3.
