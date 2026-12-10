"""Derivation ladder of the flowed two-level method: from the baseline E to the final rule, one change per rung.
All rungs after E keep E's coarse space (P-bar, Q, P0) and use the ideal transfers (exact, Q^T A P~ = 0 and R A Q = 0), so that the
propagator is semi-Markovian, E_TG = Q (Q^T T Q)^k Q^T, and the rung only changes the compatible relaxation (2 sweeps before, 2 after):
  jac  point Jacobi on Q^T A Q (the paper's F-relaxation, A-hat = Q0 D_ff^-1 Q0^T A, for Q = Q0)
  pgs  forward point Gauss-Seidel on Q^T A Q
  lgs  forward line-block Gauss-Seidel on Q^T A Q (chains of mutually strong couplings)
The baseline E and the final rule are in results_twogrid_cycles_*.jsonl (same problems, same exact solution).
Factor by power iteration; cycles measured (random exact solution seed 0, zero initial guess, residual 1e-8, cap 1000).
usage: python twogrid_ladder_run.py out.jsonl m part nparts [families]"""
import sys, os, json, time, numpy as np, scipy.sparse as sp, twogrid as TG, twogrid_blk as TB, emap_problems as PP
out, m, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
fams = sys.argv[5].split('|') if len(sys.argv) > 5 and sys.argv[5] else None
RUNGS = {'jac': ([('j', 'f')] * 2, [('j', 'f')] * 2, 128), 'pgs': ([('q', 'f')] * 2, [('q', 'f')] * 2, 1), 'lgs': ([('q', 'f')] * 2, [('q', 'f')] * 2, 128)}
done = {(d['fam'], d['prob'], d['method']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
jobs = [(fam, name, g, kw) for fam, P in PP.FAMILIES.items() if (fam in fams if fams else fam[:2] not in ('F8', 'F9')) for name, g, kw in P]
for fam, name, g, kw in jobs[part::nparts]:
    A = sp.csr_matrix(g(m, **kw)); xs = np.random.default_rng(0).standard_normal(A.shape[0])
    for meth in TG.METHODS:
        if (fam, name, meth) in done: continue
        t0 = time.time(); o = dict(fam=fam, prob=name, m=m, method=meth)
        try:
            ml = TG.ml_E(A, meth); Q, P0, R0, qa = TG.complement(A, meth, ml, 'cf' if meth in ('RS', 'RSd', 'AIR') else 'r0')
            for r, (pre, post, cap) in RUNGS.items():
                o['rho_' + r], o['cyc_' + r] = TB.twin_mixed(A, Q, P0, R0, pre, post, cap=cap, count=xs)
        except Exception as ex: o['err'] = repr(ex)[:160]
        o['t'] = time.time() - t0; open(out, 'a').write(json.dumps(o) + '\n'); print(json.dumps(o), flush=True)
