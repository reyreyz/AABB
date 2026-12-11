"""Add to the subset search the twin baseline at equal cost: B projected sweeps (I - QQbar Ah)^B with P'_B, i.e. the
non-Markovian propagator with B sweeps, E = (I - Pi(P'_B)) Q K^B Qbar.  Cost: B applications of K (no full sweeps),
against B applications of K plus k full sweeps for the truncations.  Same problems and setup as subset_search.py."""
import json, numpy as np
import subset_search as SS, emap_problems as EP
m, k = 16, 2
probs = {'aniso eps=1e-2 th=pi/8': EP.aniso(m, 1e-2, np.pi / 8), 'aniso eps=1e-2 th=0': EP.aniso(m, 1e-2, 0.0),
         'jump checker 1e4': EP.jump(m, 1e4, 'checker'), 'convdiff recirc 1e-2': EP.convdiff(m, 1e-2, 'recirc'),
         'convdiff const 1e-2': EP.convdiff(m, 1e-2, 'const')}
res = json.load(open('subset_search_m16.json'))
for name, A in probs.items():
    d = SS.setup(A, k); P, Q, Qb, R, Ah, T = (d[x] for x in ('P', 'Q', 'Qb', 'R', 'Ah', 'T')); n = d['n']
    K = Qb @ T @ Q; W = Qb @ T @ P; I = np.eye(n)
    out = []
    for B in range(1, 7):
        Pp = P + Q @ sum(np.linalg.matrix_power(K, j) for j in range(B)) @ W
        E = (I - Pp @ np.linalg.solve(R @ Ah @ Pp, R @ Ah)) @ Q @ np.linalg.matrix_power(K, B) @ Qb
        out.append(float(max(abs(np.linalg.eigvals(E)))))
    for r, t in zip(res[name]['rows'], out): r['twin'] = t
    print(f"{name:24s} twin(B): " + " ".join(f"{x:.2e}" for x in out))
    print(f"{'':24s} best(B): " + " ".join(f"{r['best']:.2e}" for r in res[name]['rows']))
json.dump(res, open('subset_search_m16.json', 'w'), indent=1)
