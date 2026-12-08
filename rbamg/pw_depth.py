"""PW twin on heat flux: is the m-growth from depth (V-cycle) or from the two-grid?  two-grid / 2-level-then-V / full V"""
import numpy as np, warnings, emap as E, emap_problems as PP, emap_pwr_scaling as S
warnings.filterwarnings('ignore')
for m in (64, 128, 256):
    A = PP.heatflux(m, eps=1e-6); b = A @ np.random.default_rng(0).standard_normal(A.shape[0])
    for ml in (1, 2, 3, 12):
        for k in (2, 4):
            levs, lu, Ac = E.build(A, 'PWr', dict(S.TW, k=k), maxlev=ml)
            x, res, wus = E.Solver(levs, lu, Ac).solve(b, 1e-8, 300)
            print('m=%d levels=%d k=%d: %s cyc %d WU %.0f' % (m, len(levs) + 1, k, 'OK ' if res[-1] < 1e-8 else 'BAD', len(res) - 1, wus[-1]), flush=True)
