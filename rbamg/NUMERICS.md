# Numerical examples

The three examples below each isolate one mechanism of the theory.

1. **The Markovian twin of N.** With injections for all operators and F-relaxation, the history terms of N vanish
   identically. N becomes a Markovian cycle M' whose interpolation is built by relaxation.
2. **Semi-Markovian S.** Memory enters only the interpolation of the coarse correction. Without the history shift,
   S reduces exactly to M', and M' diverges.
3. **True N.** The smoother moves the C-values, so the history is non-zero, and it enters both the coarse
   right-hand side and the interpolation. Two cases:
   - (3a) truncated interpolation, O(n) up to $10^6$ unknowns;
   - (3b) the robust-N recirculating problem, where every Markovian cycle built on the given smoother and every
     standard AMG diverges.

Each example is compared with Markovian cycles that use the same smoother and hierarchy, and with all five solver
families of PyAMG, whose cycles are Markovian as well (§3.5).

**Work and stopping rules.**

- One work unit (WU) is one product with the finest matrix. Every sparse product, including the coarsest LU solve,
  is charged with its number of nonzeros. Operator complexity (op.cx) is $\sum_\ell \mathrm{nnz}(A_\ell)/\mathrm{nnz}(A_0)$.
  PyAMG's solvers are charged by the same rule (§3.5).
- Example 1 follows the tutorial protocol: $b=Ax_{\mathrm{rand}}$, $x^{(0)}=0$, stop at relative residual $10^{-10}$, at most
  300 cycles.
- Examples 2 and 3 use a random right-hand side, $x^{(0)}=0$, stop at $10^{-8}$, at most 60–80 cycles.
- "Diverges" means the residual grows; the number in brackets is the asymptotic growth factor per cycle.

---

## 1. Mathematical forms

**Notation.**

- Splitting $B=[P\;Q]$ with $B^{-1}=[P^\sharp;Q^\sharp]$. Relaxation $T=I-MA$.
- CR propagator $K=Q^\sharp TQ$ and coupling $H=Q^\sharp TP$; memory sum $S_k=\sum_{\ell<k}K^\ell H$.
- Effective interpolation $P'=P+QS_k$. Coarse correction $\Pi(X)=X(\widehat RAX)^{-1}\widehat RA$.
- In C/F ordering, injection is $P_0=[I;0]$, $Q_0=[0;I]$, $[I\;0]$, $[0\;I]$.

### 1.1 Example 1: N with injections and F-relaxation is its own Markovian twin

**Operators.**

- $P=[I;W_0]$, $Q=Q_0$, $P^\sharp=[I\;0]$, $Q^\sharp=[-W_0\;I]$, $\widehat R=[I\;0]$. The choice $W_0=0$ makes every
  operator an injection.
- F-relaxation $M=Q_0D_{ff}^{-1}Q_0^T$, so $T_F=I-Q_0D_{ff}^{-1}Q_0^TA$.

**The history vanishes.** F-relaxation never changes the C-values, so $P^\sharp T_F=P^\sharp$ and
$d^{(\ell)}=P^\sharp(x^{(k)}-x^{(\ell)})=0$. The history $y$, the shift $A_cd^{(0)}$ and the correction shift all vanish,
and Algorithm 4.2 reduces to the Markovian update
$$x^{\mathrm{new}}=x^{(k)}+P'\big(\widehat RAP'\big)^{-1}\widehat R\,r(x^{(k)}),\qquad
E_N=(I-\Pi(P'))\,T_F^k=(I-\Pi(P'))\,Q_0K^kQ^\sharp .$$

**The interpolation is k relaxation sweeps on $W$.** With $K=I-D_{ff}^{-1}A_{ff}$ and $H_0=-D_{ff}^{-1}A_{fc}$,
$$P'=\begin{bmatrix}I\\ W_k\end{bmatrix},\qquad W_{j+1}=KW_j+H_0\ \Big(=W_j-D_{ff}^{-1}(A_{ff}W_j+A_{fc})\Big),\qquad
W_k=K^kW_0+\sum_{\ell<k}K^\ell H_0 .$$
As $k\to\infty$, $W_k\to-A_{ff}^{-1}A_{fc}$ (ideal interpolation), and $\widehat RAP'=A_{cc}+A_{cf}W_k$ approaches the
Schur complement.

**Markovian reference M.** The same cycle with $W=W_0$ (direct interpolation): $E^M=(I-\Pi(P))\,T_F^k$.

### 1.2 Example 2: semi-Markovian S, memory in the interpolation only

**Operators.**

- Jacobi on all points, $T=I-\omega D^{-1}A$.
- $P=P_0$ (injection).
- $\widehat R=[I\;\;-A_{cf}(I+G+G^2)D_{ff}^{-1}]$ with $G=I-D_{ff}^{-1}A_{ff}$, giving $\Pi_R=I-\Pi(P_0)$.

**S** (Alg. 4.1 / 7.2): coarse solve at step $k$, shift $\varepsilon_\ell=\varepsilon_k+P^\sharp(x^{(k)}-x^{(\ell)})$, and
Horner replay $z\leftarrow P_0\varepsilon_\ell+\Pi_RTz$. Its error operator is
$$E^S=QK^kQ^\sharp=(\Pi_RT\Pi_R)^k=(I-\Pi_RMA)^k\,\Pi_R .$$
The last form shows that the Markovian equivalent of S needs $k+1$ coarse solves per cycle.

**Markovian references** (same $T$ and $\widehat R$):
$$E^M=\Pi_R\,T^k\ (\text{injection}),\qquad E^{M'}=(I-\Pi(P'))\,T^k\ (\text{static memory interpolation}).$$

**Identity:** S without the shift ($\varepsilon_\ell=\varepsilon_k$) has error operator
$\big(I-\sum_{j=0}^{k}(\Pi_RT)^jP_0(\widehat RAP_0)^{-1}\widehat RA\big)T^k=E^{M'}$. M carries the full $T^k$; S carries only
the CR operator $\Pi_RT\Pi_R$, with $\rho(\Pi_RT\Pi_R)=1-\omega$.

### 1.3 Example 3: true N, history in the coarse right-hand side and the interpolation

**Operators.**

- Jacobi with weights $\omega_F$ on F-points and $\omega_C$ on C-points, so $P^\sharp T\neq P^\sharp$ and $d^{(\ell)}\neq0$.
- $P_0$, $Q_0$ injections; truncated interpolation $\tilde P=[I;\tilde S]$; $\widehat R=\tilde P^T$; $\tilde\Pi=\Pi(\tilde P)$.

**Error operators** (two-level, exact coarse solve):
$$E_N=(I-\tilde\Pi)\big[\tilde PP^\sharp+Q(S_k-\tilde S)P^\sharp T^k+QK^kQ^\sharp\big],$$
$$E_{\mathrm{twin}}=(I-\tilde\Pi)\big[\tilde PP^\sharp+Q(S_k-\tilde S)P^\sharp+QK^kQ^\sharp\big],\qquad E_{\mathrm{MJ}}=(I-\tilde\Pi)T^k .$$

- The twin (k F-sweeps) puts the truncation defect on the raw C-error $c_0=P^\sharp e_0$.
- N puts it on $c_k=P^\sharp T^ke_0$, which the C-relaxation damps.
- MJ carries $T^k$.

**Identity (simplest Markovian rewrite).** With MJF = k sweeps of $T$, k F-sweeps, then correction:
$E_N-E_{\mathrm{MJF}}=(I-\tilde\Pi)QK^kQ^\sharp(I-T^k)$. This is zero when $K=0$.

- With $K=0$ (red-black split, $\omega_F=1$, Example 3a), one F-sweep suffices and N ≡ MJF in two-level.
- With $K\neq0$ and a strongly amplifying $T$ (Example 3b), the term $K^kQ^\sharp T^k$ grows like
  $(\rho(K)\rho(T))^k$. In multilevel, MJF's coarse defect also acts on the amplified $c_k$, while N's acts on $c_0$
  (step-0 coarse unknown). MJF then fails.

**Example 3b, untruncated level 0.** With $\tilde S=S_k$ the truncation term vanishes, so $E_N=E_{\mathrm{twin}}$: N and its
twin coincide, but the twin replaces the given Jacobi smoother by F-relaxation. With the given smoother, the
Markovian cycles MJ and MJF carry $T^k$ with $\rho(T)\approx4.5$.

---

## 2. Multilevel algorithms

### Algorithm A (Example 1): relaxation-built interpolation with injection restriction

Setup, on each level until fewer than 20 unknowns remain:

1. (optional) filter $A$: drop $a_{ij}$ with $|a_{ij}|<\tau|a_{ii}|$, add the dropped part to the diagonal;
2. classical strength (θ) and Ruge–Stüben C/F splitting (PyAMG);
3. starting interpolation $W_0$ (one-point or direct);
4. $d_P$ sweeps $W\leftarrow W-D_{ff}^{-1}(A_{ff}W+A_{fc})$;
5. injection restriction, $A_c=A_{cc}+A_{cf}W$.

Cycle:

1. $\nu$ F-relaxation sweeps;
2. $r_C=b_C-A_{cf}x_F-A_{cc}x_C$;
3. $e=$ cycle$(r_C)$;
4. $x_C\mathrel{+}=e$, $x_F\mathrel{+}=We$;
5. at the coarsest level, sparse LU.

With $d_P=\nu=k$ this is exactly Algorithm 4.2 with all-injection operators (§1.1). M is the same cycle with $d_P=0$.

### Algorithm B (Example 2): semi-Markovian V-cycle (parametrized Alg. 7.2)

Setup per level:

1. greedy F-points with $\|I-D_{ff}^{-1}A_{ff}\|_\infty\le0.3$, computed on a strength-filtered copy of $A$ (filter 0.3)
   on coarse levels;
2. $K=I-\omega D_{ff}^{-1}A_{ff}$ and $H=-\omega D_{ff}^{-1}A_{fc}$;
3. $R_f=-A_{cf}(I+G+G^2)D_{ff}^{-1}$, with entries below $10^{-2}\times$ the row maximum dropped;
4. $A_c=A_{cc}+R_fA_{fc}$, filtered (row-max $10^{-2}$, lumped).

Parameters: ω=0.9, k=2 on level 0 and k=4 below, LU at 150 unknowns.

Cycle:

1. $x^{(0)},\dots,x^{(k)}$ by Jacobi;
2. $d^{(\ell)}=x^{(k)}_C-x^{(\ell)}_C$, and $y\leftarrow Ky+Hd^{(\ell)}$ for $\ell<k$;
3. $r_c=r_C+R_fr_F+A_cd^{(0)}$;
4. $e=$ cycle$(r_c)$, plus two refinement cycles $e\mathrel{+}=$ cycle$(r_c-A_ce)$ on level 0;
5. $z=e-d^{(0)}$; $x_C\mathrel{+}=z$; $x_F\mathrel{+}=y+\sum_{\ell<k}K^\ell Hz$.

M is the same hierarchy with $x_C\mathrel{+}=e$ only. M' uses $P'$ statically.

### Algorithm C (Example 3a): non-Markovian V-cycle with truncated interpolation

**Level 0:**

- red-black split (F = red), so $K=0$ and $S_k=H$;
- Jacobi with $\omega_F=1$, $\omega_C=0.2$, k=2;
- one-point $\tilde S$: the largest entry of each row of $S$, carrying the full row sum;
- $\widehat R=\tilde P^T$ and $A_c=\tilde P^TA\tilde P$.

**Coarse levels:** greedy split (δ=0.3), Jacobi ω=1, k=2, $S$ truncated at $10^{-2}$, $A_c$ filtered at $10^{-2}$; LU
below $16\sqrt n$.

**Cycle:**

1. $x^{(0)},\dots,x^{(k)}$;
2. $d^{(\ell)}=x^{(k)}_C-x^{(\ell)}_C$, and $y\leftarrow Ky+Hd^{(\ell)}$ for $\ell<k$; $h=Qy$;
3. $r_c=\widehat R\,r(x^{(k)}+h)+A_cd^{(0)}$;
4. $e=$ cycle$(r_c)$; $x\leftarrow x^{(k)}+h+\tilde P(e-d^{(0)})$.

The twin is the same hierarchy with k F-sweeps. MJ uses k Jacobi sweeps. MJF uses k Jacobi sweeps plus one F-sweep.

### Algorithm D (Example 3b): robust N (Alg. 7.3, `robust_n.py`)

Setup per level:

1. greedy F-points ($\|I-D_{ff}^{-1}A_{ff}\|_\infty\le0.3$);
2. Jacobi ω=1, k=4 on level 0 and k=8 below; $K=I-D_{ff}^{-1}A_{ff}$, $H=-D_{ff}^{-1}A_{fc}$;
3. $S=\sum_{\ell<k}K^\ell H$, exact on level 0 and truncated at $10^{-5}$ below; $P'=[I;S]$;
4. $\widehat R=P'^T$ and $A_c=P'^TAP'$, filtered (lumped, $10^{-3}$ on levels < 8, $3\cdot10^{-4}$ below);
5. one refinement step on levels 0–1; sparse LU below $16\sqrt n$.

The cycle is the same as Algorithm C, with $h=Q_0y$ and correction $P'(e-d^{(0)})$. On the same hierarchy:

- the twin uses k F-sweeps;
- MJ uses k Jacobi sweeps;
- MJF uses k Jacobi sweeps plus 1 F-sweep, and MJF$_k$ k Jacobi sweeps plus k F-sweeps.

---

## 3. Numerical results

### 3.1 Example 1: the Markovian twin (upwind transport, ε = 0 / 0 / 10⁻⁶)

Problems:

- stagnation, $b=(x,-y)$;
- curved, $b=(1+y/2,\ \tfrac12\sin\pi x)$;
- jump, $b=(\mathrm{sign}\,y,\ 0.3)$.

All are first-order upwind on $(-1,1)^2$, with $m^2$ unknowns.

Configurations:

- **Twin:** θ=0.25, one-point $W_0$, $d_P=\nu=3$, τ=$10^{-4}$ for all three problems. With $d_P=\nu$ this is exactly N (§1.1).
- **M:** the best $d_P=0$ configuration (direct $W_0$, ν=1).
- **PyAMG:** the cheapest of PyAMG's five solvers with their default settings and of 41 further configurations (§3.5).
  At every size this is PyAMG's default AIR.

| problem | m | n | twin (= N): WU / cycles / op.cx | M (direct): WU / cycles | PyAMG, default AIR: WU / cycles |
|---|---|---|---|---|---|
| stagnation | 90 | 8,100 | **18.4** / 4 / 3.48 | 51.6 / 24 | 72.6 / 7 |
| | 180 | 32,400 | **19.3** / 4 / 3.72 | 91.0 / 40 | 79.4 / 7 |
| | 360 | 129,600 | **27.0** / 5 / 4.07 | no conv. (300) | 89.8 / 7 |
| | 720 | 518,400 | **28.0** / 5 / 4.22 | diverges | 94.8 / 7 |
| curved | 90 | 8,100 | **19.9** / 4 / 3.75 | 57.3 / 27 | 84.0 / 7 |
| | 180 | 32,400 | **21.1** / 4 / 4.09 | 89.9 / 41 | 90.7 / 7 |
| | 360 | 129,600 | **28.2** / 5 / 4.22 | 169.0 / 75 | 97.7 / 7 |
| | 720 | 518,400 | **29.7** / 5 / 4.42 | diverges | 115.5 / 8 |
| jump | 90 | 8,100 | **13.0** / 4 / 2.44 | 35.6 / 20 | 44.8 / 5 |
| | 180 | 32,400 | **13.0** / 4 / 2.60 | 55.7 / 30 | 47.3 / 5 |
| | 360 | 129,600 | **16.2** / 4 / 2.98 | 83.4 / 43 | 58.7 / 6 |
| | 720 | 518,400 | **17.2** / 4 / 3.23 | 142.0 / 72 | 59.0 / 6 |

- The twin converges in 4–5 cycles at every size, and its total work grows slowly (13.0–29.7 WU from 8k to 518k
  unknowns; operator complexity 2.4–4.4).
- M with direct interpolation needs 20–75 cycles and 2.7–8.3× more work where it converges. It fails on the two
  largest stagnation grids and the largest curved grid. One-point
  M fails on curved and jump, and needs 133.7 WU on stagnation at m=180.
- Against the best PyAMG solver, default AIR (5–8 cycles at every size), the twin is 3.3–4.3× cheaper. The other four
  families need more work, or fail (§3.5).

### 3.2 Example 2: semi-Markovian S (centered convection, cell Pe 20)

Problems:

- shear flow, $b=(-y,0.3)$;
- constant flow, $b=(\cos0.4,\sin0.4)$.

Both are centered differences with $\varepsilon$ chosen so that the cell Péclet number is 20. Jacobi with ω=0.9 has
$\rho(T)\approx5$–$6$. Algorithm B.

| problem | m | n | S: factor / cycles | WU/cycle | WU total | op.cx | M (same hierarchy) |
|---|---|---|---|---|---|---|---|
| constant flow | 127 | 16,129 | 0.010 / 4 | 180 | 722 | 7.95 | |
| | 255 | 65,025 | 0.011 / 5 | 190 | 949 | 8.29 | diverges (316) |
| | 511 | 261,121 | 0.015 / 5 | 195 | 976 | 8.47 | |
| | 1023 | 1,046,529 | 0.036 / 6 | 198 | 1,188 | 8.57 | |
| shear flow | 127 | 16,129 | 0.010 / 5 | 147 | 736 | 6.44 | |
| | 255 | 65,025 | 0.011 / 5 | 154 | 771 | 6.71 | diverges (156) |
| | 511 | 261,121 | 0.017 / 5 | 160 | 799 | 6.87 | |
| | 1023 | 1,046,529 | 0.053 / 7 | 161 | 1,126 | 6.92 | |

**Markovian references.**

- **M' = S without shift.** Two-level (m=31): it diverges for every ω ∈ [0.02, 0.9] and k ∈ {2, 4, 16, 64}, e.g.
  161 (shear) and 295 (constant flow) at ω=0.7, k=4. S converges at $(1-\omega)^k$.
- **M' multilevel** (on the ω=0.7, k=4 hierarchy of Alg. 7.2): diverges (241–251 shear, 921–953 constant flow,
  m=127–511).
- **M with ideal interpolation (two-level):** diverges (165, 301).
- **PyAMG:** all five solvers fail on both problems (§3.5). RS, pairwise and AIR diverge; smoothed aggregation and
  root-node break down in the setup. AIR and RS also fail as GMRES preconditioners (m=127, 255).

S converges in 4–7 cycles with bounded work per cycle (147–198 WU) and operator complexity (6.4–8.6) up to $10^6$
unknowns.

### 3.3 Example 3a: true N with truncated interpolation (constant flow, cell Pe 6)

Problem: centered convection–diffusion, $b=(\cos0.4,\sin0.4)$, cell Pe 6. Jacobi with ω=1 has $\rho(T)=1.6$.
Algorithm C.

| m | n | levels | N: factor / cycles | WU/cycle | WU total | op.cx | twin | MJ | MJF: factor / cycles / WU |
|---|---|---|---|---|---|---|---|---|---|
| 127 | 16,129 | 6 | 0.365 / 19 | 44 | 840 | 4.16 | diverges (1.36) | diverges (2.06) | 0.365 / 19 / 584 |
| 255 | 65,025 | 7 | 0.364 / 19 | 49 | 925 | 4.48 | diverges (1.40) | diverges (2.07) | 0.364 / 19 / 617 |
| 511 | 261,121 | 9 | 0.363 / 19 | 53 | 1,013 | 4.82 | diverges (1.39) | diverges (2.07) | 0.363 / 19 / 655 |
| 1023 | 1,046,529 | 10 | 0.362 / 19 | 55 | 1,053 | 4.93 | diverges (1.38) | diverges (2.07) | 0.363 / 19 / 676 |

Two-level spectral radii ($\rho(E_N)$ / twin / MJ): 0.403 / 1.21 / 1.76 (m=63), 0.407 / 1.35 / 2.03 (m=127),
0.406 / 1.39 / 1.81 (m=255).

- N's factor is mesh-independent (0.36) and its cost O(n): 19 cycles, 44–55 WU per cycle, op.cx at most 4.9 up to
  $10^6$ unknowns.
- On the same hierarchy, the twin diverges (its truncation defect acts on the undamped $c_0$) and MJ diverges (it
  carries $T^k$).

**Remarks.**

- Because $K=0$ on level 0, MJF reproduces N (same factor and cycles) and costs 30–36% less (identity of §1.3).
  Here the history can be replaced by one extra F-sweep.
- PyAMG's default AIR solves this problem in 14 cycles and 187 WU at m=255, which is 3.3× less work than MJF and 4.9×
  less than N. The other four PyAMG families diverge (§3.5).

Example 3a therefore shows that N converges in O(n) where its own twin and the same-smoother Markovian cycle
diverge. It does not show N beating all Markovian methods.

### 3.4 Example 3b: robust N (recirculating flow, cell Pe 20)

Problem: centered convection–diffusion with $b=(2y(1-x^2),\,-2x(1-y^2))$, cell Pe 20. Undamped Jacobi has
$\rho(T)\approx4.5$; with the greedy split, $\rho(K)\approx0.23$. Algorithm D.

| m | n | levels | N: factor / cycles | WU/cycle | WU total | op.cx | twin: WU | MJF$_k$ | MJF | MJ |
|---|---|---|---|---|---|---|---|---|---|---|
| 63 | 3,969 | 4 | 2.6e-6 / 2 | 173 | 345 | 4.23 | 118 | 6.6e-5 / 3 / 337 WU | | diverges (3e9) |
| 127 | 16,129 | 6 | 2.2e-6 / 2 | 392 | 785 | 6.33 | 185 | 3.2e-3 / 4 / 889 WU | diverges (3.5e5) | diverges (8.4e9) |
| 255 | 65,025 | 8 | 3.2e-3 / 3 | 563 | 1,688 | 7.76 | 338 | diverges (33) | diverges (2.3e8) | diverges (1.1e12) |
| 511 | 261,121 | 11 | 3.2e-3 / 3 | 709 | 2,128 | 9.40 | 365 | diverges (1.9) | diverges (1.7e7) | diverges (2.5e12) |
| 1023 | 1,046,529 | | 3.7e-3 / 4 | | | | | | | |

The m=1023 row comes from the development code (`ml_z73.py`, same configuration); its work was not recorded. The twin
converges with the same factor and cycle count as N at every size.

- **N** converges in 2–4 cycles with a mesh-independent factor (≤ 3.7e-3) up to $10^6$ unknowns. Its cost per cycle
  grows with the operator complexity (4.2 → 9.4).
- **Markovian cycles built on the given smoother** all diverge: MJ (one cycle multiplies the error by
  $10^{9}$–$10^{12}$), MJF with one F-sweep, and MJF$_k$ from m=255 on.
- **PyAMG:** all five solvers fail (§3.5). AIR (growth factor 5.7–6.7 per cycle), RS and pairwise diverge, and
  smoothed aggregation and root-node break down in the setup. AIR and RS also fail as GMRES preconditioners
  (m=127–511, `results_compare_markov.md`).
- **The twin** converges with the same factor and is 4–6× cheaper, because it replaces the smoother by
  F-relaxation, which is the mechanism of Example 1.

Example 3b therefore shows N converging, mesh-independently, on iterates of a strongly divergent smoother where no
Markovian cycle using that smoother converges. Its cheapest equivalent is Example 1's Markovian twin.

### 3.5 All PyAMG solvers: error against work

PyAMG's five solver families build stationary V-cycles, so all of them are Markovian. We run each of them on the
problems of Examples 1–3 and record, after every cycle, the cumulative work and the relative error
$\|x^\ast-x^{(k)}\|_2/\|x^\ast\|_2$.

**Solvers.** For every family we run PyAMG's default solver and the 41 configurations used in Example 1.

- **Defaults:** `ruge_stuben_solver`, `smoothed_aggregation_solver`, `rootnode_solver`, `pairwise_solver` and
  `air_solver`, unchanged, cycled by PyAMG's own V-cycle. RS, smoothed aggregation, root-node and pairwise smooth with
  symmetric Gauss–Seidel before and after the coarse correction. AIR post-smooths with FC-Jacobi (two F-sweeps, one
  C-sweep).
- **41 configurations:**
  - RS: strength θ ∈ {0.25, 0.5};
  - smoothed aggregation and root-node: θ ∈ {0, 0.08, 0.25};
  - each of these with one or two forward Gauss–Seidel sweeps;
  - AIR: θ ∈ {0.25, 0.3, 0.5}, restriction threshold ∈ {0.01, 0.05}, degree 1 or 2, with one F- and one C-sweep after
    the coarse correction;
  - pairwise with its defaults.
- **Best per family:** the run with the least total work to the example's tolerance. If no run of a family converges,
  the figures show the run with the smallest final error, dashed.

**Work count.** The defaults are cycled by a re-implementation of PyAMG's V-cycle, which produces PyAMG's iterates
exactly. It charges every smoothing sweep, residual, restriction and interpolation with the nonzeros it touches, and
the dense coarse solve with $n_c^2$, which is the rule used for our methods. PyAMG's built-in cycle complexity charges
$2\,\mathrm{nnz}(A_\ell)$ per level. For stagnation at m=90 it is 2.8–3.0× below the exact count for the Gauss–Seidel
solvers and 1.5× below it for AIR.

**Protocol.** We use the right-hand sides, starting guesses and residual tolerances of each example:

- Example 1: m=180, $x^\ast=x_{\mathrm{rand}}$, at most 300 cycles;
- Examples 2 and 3: m=255, $x^\ast$ from a sparse direct solve, at most 100 cycles for PyAMG.

Total work in WU / cycles to the example's tolerance. Superscript d marks PyAMG's default solver; otherwise the run is
one of the 41 configurations. "div." means every run diverges. "setup" means every run breaks down in the setup
(singular coarse factor or non-finite entries).

| problem | ours | RS | smoothed aggr. | root-node | pairwise | AIR |
|---|---|---|---|---|---|---|
| Ex. 1 stagnation, m=180 | twin: **19.3** / 4 | 178.2 / 16 ᵈ | div. | 169.9 / 16 ᵈ | 100.7 / 13 ᵈ | 79.4 / 7 ᵈ |
| Ex. 1 curved, m=180 | twin: **21.1** / 4 | 159.1 / 14 | div. | 189.9 / 18 ᵈ | 116.1 / 15 ᵈ | 90.7 / 7 ᵈ |
| Ex. 1 jump, m=180 | twin: **13.0** / 4 | 252.9 / 23 ᵈ | div. | 205.5 / 26 ᵈ | 100.7 / 14 ᵈ | 47.3 / 5 ᵈ |
| Ex. 2 constant flow, m=255 | S: **949** / 5 | div. | setup | setup | div. | div. |
| Ex. 2 shear flow, m=255 | S: **771** / 5 | div. | setup | setup | div. | div. |
| Ex. 3a, m=255 | N: 925 / 19; MJF: 617 / 19 | div. | div. | div. | div. | **187.3** / 14 ᵈ |
| Ex. 3b, m=255 | N: **1,688** / 3; twin: 338 / 3 | div. | setup | setup | div. | div. |

![Example 1 (m=180): relative error against work for the twin (= N), M (direct) and the best run of each PyAMG family. Dashed: no run of that family converges.](figures/err_work_ex1.png)

![Examples 2 and 3 (m=255): relative error against work for S, N, MJF, the twin of N, and the best run of each PyAMG family. Dashed: no run of that family converges. Smoothed aggregation and root-node are missing where all their runs break down in the setup.](figures/err_work_ex23.png)

- **Example 1.** PyAMG's default AIR is the strongest PyAMG solver (47–91 WU, 5–7 cycles). The twin reaches the same
  error with 3.6–4.3× less work. Pairwise, root-node and RS converge with 100–253 WU, and smoothed aggregation
  diverges in every run. The error of M (direct) first grows, to about $3\cdot10^{2}$ on stagnation, before it
  decays.
- **Example 2.** No PyAMG solver converges. RS, pairwise and AIR diverge within a few cycles, and smoothed aggregation
  and root-node break down in the setup. S reduces the error by about $10^{-2}$ per cycle.
- **Example 3a.** PyAMG's default AIR converges in 14 cycles and 187 WU, 3.3× less work than MJF and 4.9× less than N.
  The other four families diverge. Example 3a is therefore not a case in which N beats PyAMG.
- **Example 3b.** No PyAMG solver converges. N converges in 3 cycles, and its twin in 3 cycles with 5× less work.

### 3.6 Summary

| example | memory used at solve time | Markovian cycles on the same smoother and hierarchy | equivalent Markovian cycle | PyAMG |
|---|---|---|---|---|
| 1. twin (N with injections) | none (history vanishes) | M (direct): 2.7–8.3× more work, fails at large m | is itself Markovian (M') | best (default AIR): 3.3–4.3× more work |
| 2. S | shift in the interpolation | M, M' (= S without shift), M(ideal) diverge | needs k+1 coarse solves per cycle | all five families fail |
| 3a. true N, truncated | history in coarse rhs and interpolation | twin, MJ diverge | MJF (one F-sweep, K = 0), 30–36% cheaper | default AIR converges, 4.9× less work than N |
| 3b. true N, robust N | history in coarse rhs and interpolation | MJ, MJF, MJF$_k$ diverge | twin (F-relaxation instead of the given smoother), 4–6× cheaper | all five families fail |
