# Twin (= N) vs the best Markovian two-grid cycle on the same smoother (dense, m=31; twin_vs_best_twogrid.py)

| problem | n | n_c | rho(T) | twin (= N) | Markovian, P' | Markovian, ideal P | best Markovian (spectral P, R) | #|lambda(T)|>1 |
|---|---|---|---|---|---|---|---|---|
| Poisson, Jacobi 0.8, k=2 | 961 | 475 | 0.996 | 0.643 | 0.669 | 0.376 | 0.0987 (pred. 0.0987) | 0 |
| Poisson, Jacobi 0.8, k=4 | 961 | 475 | 0.996 | 0.0573 | 0.153 | 0.153 | 0.00974 (pred. 0.00974) | 0 |
| recirculating Pe 20, Jacobi 1, k=4 | 961 | 480 | 4.52 | 1.05e-14 | 416 | 416 | 9.74 (pred. 9.74) | 718 |
| constant Pe 6, Jacobi 1, k=2 | 961 | 480 | 1.59 | 5.37e-16 | 2.54 | 2.54 | 0.736 (pred. 0.75) | 358 |
| constant Pe 20, Jacobi 0.9, k=2 | 961 | 480 | 5.79 | 0.01 | 41.3 | 41.3 | 6.5 (pred. 6.5) | 798 |
