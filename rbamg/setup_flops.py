"""setup cost in flops (multiply-adds of every sparse mat-mat product, scipy-level, incl. pyamg's own Galerkin/
smoothing products) divided by nnz(A): the same unit as a solve work unit.  pyamg's internal C++ kernels that are not
scipy products (strength, splitting, AIR's local solves) are NOT counted, so E's setup is under-counted."""
import json, numpy as np, scipy.sparse as sp, warnings, emap as E, emap_problems as PP, emap_pwr_scaling as S
from scipy.sparse import _compressed
warnings.filterwarnings('ignore')
FL = [0]
_orig = _compressed._cs_matrix._matmul_sparse
def counted(self, other):
    a = self.tocsr(); b = sp.csr_matrix(other)
    rownnz_b = np.diff(b.indptr); FL[0] += int(rownnz_b[a.indices].sum()) if a.nnz else 0
    return _orig(self, other)
_compressed._cs_matrix._matmul_sparse = counted
L = E.LADDER
if __name__ != '__main__': cases = []
else: cases = [('rot3d m32', lambda: PP.aniso3d_rot(32, eps=1e-3), [('SA', 'E', {}), ('RS', 'E', {}), ('RS', 'tw JG', L['tw JG']), ('RS', 'tw FGS', L['tw FGS'])]),
         ('heat flux m256', lambda: PP.heatflux(256, eps=1e-6), [('AIR', 'E', {}), ('AIR', 'tw JG', L['tw JG']), ('SA', 'E', {}), ('PWr', 'PW tw k4 PT', dict(S.TW, k=4, R='PT'))]),
         ('rot aniso m256', lambda: PP.aniso(256, eps=1e-2, theta=np.pi / 8), [('RS', 'E', {}), ('RS', 'tw JG', L['tw JG']), ('SA', 'E', {}), ('PWr', 'PW tw k4 PT', dict(S.TW, k=4, R='PT'))])]
sol = {} if __name__ != '__main__' else {(r['case'], r['method'], r['rung']): r for r in map(json.loads, open('results_setup_cost.jsonl'))}
for name, g, V in cases:
    A = g()
    for meth, lab, r in V:
        FL[0] = 0; E.build(A, meth, r); swu = FL[0] / A.nnz; s = sol.get((name, meth, lab), {})
        o = dict(case=name, method=meth, rung=lab, setup_wu_flops=swu, solve_wu=s.get('wu'), ok=s.get('ok'))
        open('results_setup_flops.jsonl', 'a').write(json.dumps(o) + '\n')
        print('%-15s %-4s %-12s setup %6.0f WU (flops)   solve %5.0f WU   total %6.0f' % (name, meth, lab, swu, s.get('wu', np.nan), swu + s.get('wu', np.nan)), flush=True)
