# Partial-memory variants of N vs the cheap twin (dense two-grid, m=31; memory_variants.py)

| problem | interpolation memory S~ | history y | shift | rho(variant) | rho(twin, same P~) | ||E_var - E_twin|| | rho(T) |
|---|---|---|---|---|---|---|---|
| recirculating Pe 20, k=4 | full | yes | yes | 7.61e-14 | 1.05e-14 | 1.1e-13 | 4.52 |
| recirculating Pe 20, k=4 | full | no | yes | 416 | 1.05e-14 | 2.6e+03 | 4.52 |
| recirculating Pe 20, k=4 | full | yes | no | 2.82e-13 | 1.05e-14 | 2.3e-11 | 4.52 |
| recirculating Pe 20, k=4 | full | no | no | 416 | 1.05e-14 | 2.6e+03 | 4.52 |
| recirculating Pe 20, k=4 | onepoint | yes | yes | 3.67e+03 | 5.6 | 6.9e+03 | 4.52 |
| recirculating Pe 20, k=4 | onepoint | no | yes | 433 | 5.6 | 2.4e+03 | 4.52 |
| recirculating Pe 20, k=4 | onepoint | yes | no | 3.67e+03 | 5.6 | 6.9e+03 | 4.52 |
| recirculating Pe 20, k=4 | onepoint | no | no | 433 | 5.6 | 2.4e+03 | 4.52 |
| recirculating Pe 20, k=4 | none | yes | yes | 8.48e+03 | 20.4 | 1.2e+04 | 4.52 |
| recirculating Pe 20, k=4 | none | no | yes | 416 | 20.4 | 2.6e+03 | 4.52 |
| recirculating Pe 20, k=4 | none | yes | no | 8.48e+03 | 20.4 | 1.2e+04 | 4.52 |
| recirculating Pe 20, k=4 | none | no | no | 416 | 20.4 | 2.6e+03 | 4.52 |
| constant Pe 6, k=2 | full | yes | yes | 9.37e-16 | 5.37e-16 | 6.8e-16 | 1.59 |
| constant Pe 6, k=2 | full | no | yes | 2.54 | 5.37e-16 | 8.4e+00 | 1.59 |
| constant Pe 6, k=2 | full | yes | no | 1.16e-15 | 5.37e-16 | 1.1e-14 | 1.59 |
| constant Pe 6, k=2 | full | no | no | 2.54 | 5.37e-16 | 8.4e+00 | 1.59 |
| constant Pe 6, k=2 | onepoint | yes | yes | 3.07 | 1.07 | 7.4e+00 | 1.59 |
| constant Pe 6, k=2 | onepoint | no | yes | 2.52 | 1.07 | 7.4e+00 | 1.59 |
| constant Pe 6, k=2 | onepoint | yes | no | 3.07 | 1.07 | 7.4e+00 | 1.59 |
| constant Pe 6, k=2 | onepoint | no | no | 2.53 | 1.07 | 7.4e+00 | 1.59 |
| constant Pe 6, k=2 | none | yes | yes | 6.38 | 2.55 | 2.1e+01 | 1.59 |
| constant Pe 6, k=2 | none | no | yes | 2.54 | 2.55 | 9.5e+00 | 1.59 |
| constant Pe 6, k=2 | none | yes | no | 6.38 | 2.55 | 2.1e+01 | 1.59 |
| constant Pe 6, k=2 | none | no | no | 2.54 | 2.55 | 9.5e+00 | 1.59 |
