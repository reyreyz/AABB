"""AIR in the theory-consistent 2+2 sample, as in the talk's build_ours.py (pre 'FF', post ''): C T'_f^2 -- two forward
complement (F) sweeps before the coarse correction, none after.  The two AIR pairs of tpt22_run.py, n = 128^2.
usage: RBCYCLE=tpt RBFMODE=path python tpt22air_run.py out.jsonl part nparts"""
import sys, os, json, time, scipy.sparse as sp
assert os.environ.get('RBCYCLE') == 'tpt'
import ml_twin as MT, ml_twin_run as R
M = 128; _T0 = MT.TwinML
CASES = [('F2 jump', 'checker c1e+02', 'AIR'), ('F1 aniso', 'eps1e-04 th0.39', 'AIR')]
class TwinMLair(_T0):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        for lv in self.L: lv['pre'], lv['post'] = [('q', 'f')] * 2, []
if __name__ == '__main__':
    out, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    for fam, name, meth in CASES[part::nparts]:
        g, kw = R.G[fam][name]; A = sp.csr_matrix(g(M, **kw)); o = dict(fam=fam, prob=name, method=meth, m=M)
        MT.TwinML = TwinMLair; t = time.time(); T, info = MT.twin_auto(A, meth); st = T.stats()
        o['oursair'] = dict(W=st['W'], oc=st['oc'], tol=info['tol'], setup=time.time() - t)
        o['oursair']['rho'], o['oursair']['its'] = MT.measure(T.cycle, A, it=80)
        open(out, 'a').write(json.dumps(o) + '\n'); print(name, meth, o['oursair'], flush=True)
