"""setup cost of E vs twin, expressed in solve work units (setup time / solve time per WU of the same hierarchy),
and setup flop proxy: sum over levels of nnz of the sparse products formed (flow / Galerkin) relative to nnz(A)."""
import time, json, sys, numpy as np, scipy.sparse as sp, warnings, emap as E, emap_problems as PP, emap_pwr_scaling as S
warnings.filterwarnings('ignore')
L = E.LADDER
cases = [('rot3d m32', lambda: PP.aniso3d_rot(32, eps=1e-3), [('SA', 'E', {}), ('RS', 'E', {}), ('RS', 'tw JG', L['tw JG']), ('RS', 'tw FGS', L['tw FGS'])]),
         ('heat flux m256', lambda: PP.heatflux(256, eps=1e-6), [('AIR', 'E', {}), ('AIR', 'tw JG', L['tw JG']), ('PW', 'E', {}), ('SA', 'E', {}), ('PWr', 'PW tw k4 PT', dict(S.TW, k=4, R='PT'))]),
         ('rot aniso m256', lambda: PP.aniso(256, eps=1e-2, theta=np.pi / 8), [('RS', 'E', {}), ('RS', 'tw JG', L['tw JG']), ('SA', 'E', {}), ('PWr', 'PW tw k4 PT', dict(S.TW, k=4, R='PT'))])]
for name, g, V in cases:
    A = g(); b = A @ np.random.default_rng(0).standard_normal(A.shape[0])
    for meth, lab, r in V:
        t0 = time.time(); levs, lu, Ac = E.build(A, meth, r); ts = time.time() - t0
        Sv = E.Solver(levs, lu, Ac); t0 = time.time(); x, res, wus = Sv.solve(b, 1e-8, 300); tsol = time.time() - t0
        wu = wus[-1]; ok = res[-1] < 1e-8; setup_wu = ts / (tsol / wu)
        o = dict(case=name, method=meth, rung=lab, ok=bool(ok), cyc=len(res) - 1, wu=float(wu), t_setup=ts, t_solve=tsol, setup_wu=float(setup_wu), total_wu=float(wu + setup_wu))
        open('results_setup_cost.jsonl', 'a').write(json.dumps(o) + '\n')
        print('%-15s %-4s %-12s %s cyc %3d solveWU %5.0f | setup %6.1fs solve %6.1fs -> setup = %5.0f WU, total %5.0f WU' % (name, meth, lab, 'OK ' if ok else 'BAD', len(res) - 1, wu, ts, tsol, setup_wu, wu + setup_wu), flush=True)
