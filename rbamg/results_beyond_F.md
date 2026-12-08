# Twins beyond F-relaxation

Twin: P' = Trunc(T_Q^k P0), T_Q = I - QQ# M A, with B = [P0 Q], B^{-1} = [P#; Q#]. The twin identity
T_Q^k = P_k P# + Q K^k Q#, K = I - Q# M A Q, holds for any M and Q. The robust family uses the C/F basis with
M = F-relaxation. Three ways of leaving that setting were tested.

## 1. Aggregation complement (non-pointwise dual): fails, for a structural reason (`twin_agg.py`)

P0 = SA tentative prolongator, Q = local orthogonal complement, QQ# = I - P0 P0^T, M = omega D^{-1}/rho.

| Poisson 2D, m = 127 | work units | op. cx | factor |
|---|---|---|---|
| PyAMG SA | 94.8 | 1.34 | 0.24 |
| SA, our pipeline (identical) | 94.8 | 1.34 | 0.24 |
| aggregation twin, k = 1 | 1500 | 2.21 | 0.89 |

- **Two-grid (m = 31): fine.** k = 1: 0.182 against SA 0.162. The limit (MA)^{-1}P0, normalised, gives 0.137.
- **Multilevel: breaks.** The level-1 operator has 32.6 nonzeros per row against 8.7, and 34 % of its off-diagonals are
  positive. The next two-grid then reaches 0.84 against 0.17. Filtering or a stronger threshold gets at best 0.46.
- **Reason (exact).** Take P >= 0, P# >= 0 and P#P = I. For J != a, (P#P)_{aJ} = 0 forces column J of P to vanish on
  the support of row a of P#.
  - With aggregate duals, a non-negative P is confined to its own aggregate, i.e. unsmoothed aggregation.
  - Every smoothed twin basis therefore changes sign.
  - Point duals (C-injection) avoid this. So the complement stays point-based.

## 2. Krylov (GMRES-polynomial) complement relaxation: no gain (`twin_robust.py`, relax = 'P')

Since p(T_Q) = P_p P# + Q p(K) Q# for any p with p(1) = 1, the twin of a polynomially accelerated scheme is still
Markovian. p is the GMRES residual polynomial of D_FF^{-1}A_FF, with harmonic Ritz roots in Leja order.

Work units at m = 127, Galerkin, pmax6 (same configuration as the SPD robust twin):

| | rotated | jump | lognormal | aniso | Poisson |
|---|---|---|---|---|---|
| F-GS k = 1 | 293 | 99 | 97 | 61 | 75 |
| F-Jacobi k = 3 | 274 | 84 | 100 | 61 | 92 |
| GMRES-polynomial k = 3 | 273 | 101 | 100 | 61 | fails |

The interpolation quality is limited by the truncation, not by how accurately W is solved for.

## 3. Smoother twins: the twin of the solver's own smoother (`twin_amg.py`, `twin_smoother_screen.py`)

M = PyAMG RS's symmetric Gauss-Seidel on **all** points (C and F); C/F basis; R = P'^T. The columns of P0 are
swept by the smoother itself, with in-sweep dropping (delta = 0.02, final drop 0.05).

**Fix.** Dropped entries must be lumped onto the row's largest entry. Discarding them, as the earlier
production-twin runs did, loses near-kernel mass. That alone made these twins look non-robust.

Theorem (verified dense, m = 31):
- if rho(K) < 1, then P_k -> (MA)^{-1}P0 (P#(MA)^{-1}P0)^{-1};
- the twin identity holds to 1e-16;
- one step halves the two-grid factor: lognormal 0.126 -> 0.067, jump 0.106 -> 0.071.

Work units, m = 127 -> 1023 (3D: m = 24 -> 80):

| | Poisson 2D | Poisson 3D | jump | lognormal | jump 3D | aniso | rotated | FE9 |
|---|---|---|---|---|---|---|---|---|
| PyAMG RS | 88 -> 88 | 105 -> 111 | 187 -> 568 | 213 -> 101 | 118 -> 169 | 115 -> 122 | 2511 -> 5797 | 51 -> 51 |
| smoother twin of RS | 89 -> 88 | 113 -> 120 | 111 -> 103 | 114 -> 89 | 133 -> 136 | 191 -> 215 | 743 -> 2480 | 51 -> 51 |

Non-normal operators: the PG version diverges or blows up the operator complexity, and the AIR smoother-twin
costs more than AIR. The non-normal family stays with the Petrov-Galerkin F-relaxation twin (Theorem 3).

## Bug found on the way

The F-Gauss-Seidel construction ran with droptol = 0. On coarse levels, where A_FF couples F-points, fill cascades
through the sweep (Poisson m = 255, level 1: 77M nonzeros). Every relax = 'G' twin above m = 127 hit MemoryError.

Fix: in-sweep dropping 0.01, lumped. The m = 127 results are unchanged, and all affected scaling runs were redone.
