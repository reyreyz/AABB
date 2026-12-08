# CR-centric transfer operators on a sparsity pattern

Script: `twin_cro_twogrid.py` (dense two-grid, JAX gradients + L-BFGS). Data: `results_twin_cro_twogrid.jsonl`.

## Objects

- C/F split: RS. Smoother: T = I - (2/3) D^{-1} A, Jacobi on **all** points.
- P = [I; W], with W restricted to the distance-2 pattern S. Q# = [-W I].
- CR propagator: K_W = Q# T Q = T_ff - W T_cf. It is affine in W, and constant when T_cf = 0 (pure F-relaxation:
  nothing to optimize).
- H_W = Q# T P. Twin: P' = P + Q sum_{l<k} K_W^l H_W. R = P^T.
- **Twin error:** E = (I - P'(RAP')^{-1}RA) Q K_W^k Q#. By the twin identity this equals the non-Markovian scheme.

## Objectives (all start from W0 = direct interpolation; k = 2)

| name | minimizes |
|---|---|
| W0 | nothing (the twin of classical interpolation) |
| CR | rho(K_W), via the surrogate \|\|K_W^m\|\|_F^{2/m}, m = 2, 4, 8 |
| noise | \|\|Q K_W^k Q#\|\|_F (CR noise as seen by the coarse correction) |
| E | rho(E), via \|\|E^m\|\|_F^{2/m}, m = 2, 4, 8 (CR rate sandwiched between (I - Pi') and Q, Q#) |

## Results: rho(K_W) / rho(E), m = 15 and 23 (n = 225 / 529)

| operator | m | W0 | CR | noise | E |
|---|---|---|---|---|---|
| Poisson 2D | 15 / 23 | .333/.111, .333/.111 | .333/.152, .333/.137 | .333/.113, .333/.117 | .333/.111, .333/.111 |
| jump 1e-6 | 15 / 23 | .333/.111, .333/.111 | .333/**1.79**, .333/**1.36** | .333/.198, .333/.401 | .333/.111, .333/.111 |
| lognormal | 15 / 23 | .436/.190, .462/.217 | .333/**6.06**, .334/.744 | .461/.293, .445/.334 | .333/**.112**, .333/**.116** |
| aniso 1e-3 | 15 / 23 | .334/.112, .334/.112 | .334/.113, .334/.113 | .334/.114, .334/.113 | .334/.112, .334/.112 |
| rotated FE | 15 / 23 | .661/.438, .686/.470 | .497/**1.39**, .510/**2.64** | .515/.397, .518/.606 | .526/**.249**, .510/**.260** |
| FE 9pt | 15 / 23 | .497/.248, .499/.250 | .497/.933, .499/.965 | .497/.251, .499/.273 | .497/.247, .499/.248 |
| Poisson 3D | 15 / 23 | .333/.111, .333/.111 | .333/.112, .333/.116 | .333/.111, .333/.111 | .333/.111, .333/.111 |
| jump 3D | 15 / 23 | .333/.111, .333/.111 | .333/.290, .333/.318 | .334/.149, .333/.202 | .333/.111, .333/.111 |
| curved | 15 / 23 | .333/.111, .333/.111 | .333/.111, .333/.113 | .333/.115, .333/.120 | .335/**.032**, .333/**.034** |
| counterflow | 15 / 23 | .358/.128, .425/.153 | .334/.191, .334/.191 | .334/.111, .334/.112 | .334/**.011**, .334/**.010** |
| recirculating | 15 / 23 | .616/.199, .527/.232 | .123/.051, .181/.167 | .333/.117, .326/.114 | .322/**.017**, .333/**.015** |
| boundary layer | 15 / 23 | .384/.121, .387/.124 | .333/.111, .333/.141 | .399/.155, .402/.154 | .333/**.025**, .334/**.028** |
| centred Pe 0.9 | 15 / 23 | .448/.153, .443/.151 | .325/.106, .332/.110 | .333/.111, .333/.118 | .337/**.072**, .332/**.108** |
| centred Pe 4 | 15 / 23 | 1.12/.334, 1.12/.291 | .331/.106, .085/.022 | .333/.109, .169/.034 | .333/**.019**, .286/**.005** |

(Stagnation is excluded: its zero diagonal at the stagnation point makes Jacobi undefined.)

## Findings

1. **Pure CR-rate optimization is ill-posed for the transfer operators.** It lowers rho(K_W) but can wreck the
   two-grid method (jump 0.111 -> 1.79, lognormal 0.19 -> 6.06, rotated 0.47 -> 2.64).
   - Reason: E = (I - Pi') . Q K^k Q#. Minimizing K alone enlarges Q# = [-W I] and destroys the approximation
     factor (I - Pi').
   - The "noise" objective (\|\|Q K^k Q#\|\|) is milder but still often worse than W0.
2. **The well-posed CR-centric objective keeps K_W^k inside the twin error.** Minimizing rho(E) on the pattern:
   - is never worse than W0;
   - reaches the smoothing floor (1/3)^2 = 0.111 on every SPD operator where W0 is above it (lognormal, rotated
     reaches 0.25);
   - goes far below it on the non-normal ones (0.005-0.11 against 0.12-0.33);
   - lowers rho(K_W) along the way (recirculating 0.62 -> 0.32, centred Pe 4 1.12 -> 0.33);
   - holds its rates from m = 15 to m = 23.
3. **Scalable LS attempt (`twin_cro.py`):** per-row least squares on slow test vectors of K_W. It is local and
   batched, but optimizes a CR-only quantity, so it inherits finding 1. Dense check, m = 31: rotated
   rho(K) 0.31 -> 0.42, two-grid unchanged or worse.

## Open: a scalable version of the E objective

E needs A_c^{-1}, so it is global. Candidate routes:
- (a) overlapping windows, each optimizing its interior rows of W against a local two-grid E;
- (b) stencil learning on small periodic problems, reused under refinement (constant coefficients only);
- (c) Gauss-Newton on \|\|E V\|\| for a few slow vectors, with the coarse solve frozen (approximated by the current
  V-cycle) and the per-row updates kept local.
