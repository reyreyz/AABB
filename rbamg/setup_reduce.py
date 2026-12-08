import sys, json, numpy as np, scipy.sparse as sp, warnings, emap as E, emap_problems as PP
import setup_flops as SF   # installs the flop counter (module body runs cases; guarded below)
warnings.filterwarnings('ignore')
JG = E.LADDER['tw JG']; m = int(sys.argv[1]) if len(sys.argv) > 1 else 32
A = PP.aniso3d_rot(m, eps=1e-3); b = A @ np.random.default_rng(0).standard_normal(A.shape[0])
V = [('SA E', 'SA', {}), ('JG drop.1', 'RS', dict(JG, drop=0.1)), ('JG drop.15', 'RS', dict(JG, drop=0.15)), ('JG drop.2', 'RS', dict(JG, drop=0.2)), ('JG k1 PT', 'RS', dict(JG, k=1, R='PT'))]
for lab, meth, r in V:
    SF.FL[0] = 0; levs, lu, Ac = E.build(A, meth, r); swu = SF.FL[0] / A.nnz
    x, res, wus = E.Solver(levs, lu, Ac).solve(b, 1e-8, 300); ok = res[-1] < 1e-8
    o = dict(m=m, v=lab, ok=bool(ok), cyc=len(res) - 1, solve_wu=float(wus[-1]), setup_wu=float(swu), oc=float(E.opcx(levs, Ac)))
    open('results_setup_reduce.jsonl', 'a').write(json.dumps(o) + '\n')
    print('m=%d %-18s %s cyc %3d solve %5.0f setup %6.0f total %6.0f oc %.2f' % (m, lab, 'OK ' if ok else 'BAD', len(res) - 1, wus[-1], swu, wus[-1] + swu, o['oc']), flush=True)
