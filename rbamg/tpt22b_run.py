"""Theory-consistent 2+2 cycle with backward complement sweeps before: T_b^2 C T'_b^2, on the three recirculation pairs where
T_b^2 C T'_f^2 (tpt22_run.py) is worse than the Dec 10 hybrid cycle (whose nonsymmetric pre-sweep was a backward complement sweep).
usage: RBCYCLE=tpt RBFMODE=path python tpt22b_run.py out.jsonl part nparts"""
import sys, os, json, time, scipy.sparse as sp
assert os.environ.get('RBCYCLE') == 'tpt'
import ml_twin as MT, ml_twin_run as R
M = 128; _T0 = MT.TwinML
CASES = [('F3 convdiff', 'recirc eps1e-04', 'RS'), ('F3 convdiff', 'recirc eps1e+00', 'PW'), ('F3 convdiff', 'recirc eps1e-04', 'SA')]
class TwinML22b(_T0):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        for lv in self.L: lv['pre'], lv['post'] = [('q', 'b')] * 2, [('a', 'b')] * 2      # T'_b twice before, T_b twice after
if __name__ == '__main__':
    out, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    for fam, name, meth in CASES[part::nparts]:
        g, kw = R.G[fam][name]; A = sp.csr_matrix(g(M, **kw)); o = dict(fam=fam, prob=name, method=meth, m=M)
        MT.TwinML = TwinML22b; t = time.time(); T, info = MT.twin_auto(A, meth); st = T.stats()
        o['ours22b'] = dict(W=st['W'], oc=st['oc'], tol=info['tol'], setup=time.time() - t)
        o['ours22b']['rho'], o['ours22b']['its'] = MT.measure(T.cycle, A, it=80)
        open(out, 'a').write(json.dumps(o) + '\n'); print(name, meth, o['ours22b'], flush=True)
