# C/F splitting built from the smoother: Ruge-Stueben on Ahat instead of A (Example 1, m = 180)

Ahat_nu = I - T^nu with T = I - D^{-1}A (Jacobi); nu = 1 is Ahat = D^{-1}A. Everything else is Algorithm 1 with the
configurations of the numbers section (b = A x_rand, residual 1e-10, <= 300 cycles).

Identity: classical strength (-a_ij >= theta max_k -a_ik, row by row) is invariant under positive row scaling, so
RS(D^{-1}A) = RS(A) for any Jacobi-type smoother M = omega D^{-1}.

```
Stagnation         split on A         ok      19.3 WU   4 cyc  op.cx 3.72  C-fraction 0.554  
Stagnation         split on D^-1 A    ok      19.3 WU   4 cyc  op.cx 3.72  C-fraction 0.554  level-0 split identical to RS(A)
Stagnation         split on I - T^2   ok      38.6 WU   7 cyc  op.cx 3.70  C-fraction 0.545  differs from RS(A) at 15914 points
Stagnation         split on I - T^3   ok      50.1 WU   9 cyc  op.cx 3.42  C-fraction 0.548  differs from RS(A) at 14379 points
Curved             split on A         ok      21.1 WU   4 cyc  op.cx 4.09  C-fraction 0.550  
Curved             split on D^-1 A    ok      21.1 WU   4 cyc  op.cx 4.09  C-fraction 0.550  level-0 split identical to RS(A)
Curved             split on I - T^2   ok      34.5 WU   6 cyc  op.cx 4.03  C-fraction 0.558  differs from RS(A) at 16285 points
Curved             split on I - T^3   ok      54.2 WU   9 cyc  op.cx 3.84  C-fraction 0.549  differs from RS(A) at 15662 points
Jump               split on A         ok      13.0 WU   4 cyc  op.cx 2.60  C-fraction 0.558  
Jump               split on D^-1 A    ok      13.0 WU   4 cyc  op.cx 2.60  C-fraction 0.558  level-0 split identical to RS(A)
Jump               split on I - T^2   ok      24.0 WU   6 cyc  op.cx 2.56  C-fraction 0.522  differs from RS(A) at 15495 points
Jump               split on I - T^3   ok      38.0 WU   9 cyc  op.cx 2.62  C-fraction 0.520  differs from RS(A) at 14581 points
Wind_neg e6        split on A         ok      20.7 WU   5 cyc  op.cx 3.08  C-fraction 0.556  
Wind_neg e6        split on D^-1 A    ok      20.7 WU   5 cyc  op.cx 3.08  C-fraction 0.556  level-0 split identical to RS(A)
Wind_neg e6        split on I - T^2   ok      43.9 WU  10 cyc  op.cx 3.03  C-fraction 0.556  differs from RS(A) at 15903 points
Wind_neg e6        split on I - T^3   ok      85.1 WU  21 cyc  op.cx 2.66  C-fraction 0.565  differs from RS(A) at 15683 points
Oscillating e6     split on A         ok      29.8 WU   9 cyc  op.cx 2.63  C-fraction 0.503  
Oscillating e6     split on D^-1 A    ok      29.8 WU   9 cyc  op.cx 2.63  C-fraction 0.503  level-0 split identical to RS(A)
Oscillating e6     split on I - T^2   ok      64.0 WU  21 cyc  op.cx 2.52  C-fraction 0.520  differs from RS(A) at 15681 points
Oscillating e6     split on I - T^3   ok     230.4 WU  84 cyc  op.cx 2.15  C-fraction 0.511  differs from RS(A) at 12587 points
Rotated diffusion  split on A         ok     109.5 WU  15 cyc  op.cx 3.70  C-fraction 0.500  
Rotated diffusion  split on D^-1 A    ok     109.5 WU  15 cyc  op.cx 3.70  C-fraction 0.500  level-0 split identical to RS(A)
Rotated diffusion  split on I - T^2   FAIL  1727.4 WU 300 cyc  op.cx 2.83  C-fraction 0.500  differs from RS(A) at 16200 points
Rotated diffusion  split on I - T^3   ok     115.7 WU  19 cyc  op.cx 3.31  C-fraction 0.500  level-0 split identical to RS(A)
```

## All levels (m = 180 and 720): RS(A) vs RS(D^{-1}A), level by level
```
m= 180 Stagnation         levels 11 / 11   differing points per level: none   min diagonal over levels 9.16e-05   coarsest operator identical: True
m= 180 Curved             levels 12 / 12   differing points per level: none   min diagonal over levels 5.68e-03   coarsest operator identical: True
m= 180 Jump               levels 13 / 13   differing points per level: none   min diagonal over levels 1.43e-02   coarsest operator identical: True
m= 180 Wind_neg e6        levels 12 / 12   differing points per level: none   min diagonal over levels 1.25e-04   coarsest operator identical: True
m= 180 Oscillating e6     levels 13 / 13   differing points per level: none   min diagonal over levels 1.20e-03   coarsest operator identical: True
m= 180 Rotated diffusion  levels 11 / 11   differing points per level: none   min diagonal over levels 1.06e-01   coarsest operator identical: True
m= 720 Stagnation         levels 15 / 15   differing points per level: none   min diagonal over levels 5.77e-06   coarsest operator identical: True
m= 720 Curved             levels 16 / 16   differing points per level: none   min diagonal over levels 1.40e-03   coarsest operator identical: True
m= 720 Jump               levels 15 / 15   differing points per level: none   min diagonal over levels 3.58e-03   coarsest operator identical: True
m= 720 Wind_neg e6        levels 16 / 16   differing points per level: none   min diagonal over levels 1.04e-05   coarsest operator identical: True
m= 720 Oscillating e6     levels 18 / 18   differing points per level: none   min diagonal over levels 2.85e-04   coarsest operator identical: True
m= 720 Rotated diffusion  levels 15 / 15   differing points per level: none   min diagonal over levels 4.95e-02   coarsest operator identical: True
```
Identical splittings on every level of every hierarchy; every diagonal entry is positive (smallest 5.8e-6, stagnation
m = 720), which is the condition for the row-scaling argument on coarse levels.
