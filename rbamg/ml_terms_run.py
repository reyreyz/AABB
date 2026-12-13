"""Multilevel work as terms of the complete expansion are added (flowed method, automatic coarse filter, local flow).

Keeping the first a blocks of the expansion in both places is realized without history by the Markovian twin with a times the
memory powers in the transfers and a times the complement sweeps.  Variants per problem:
  rule      : the fixed rule of the section (a = 1)
  both<a>   : a x the rule's flow steps (P and R) and a complement sweeps before and after the coarse correction
  sweeps<a> : the rule's flow steps, a complement sweeps before and after
The sweeps on A of the rule are kept in every variant.  WU = work per cycle (efficient in-place count, ml_twin.sweep_cost)
times cycles to 1e-8.
usage: python ml_terms_run.py out.jsonl m part nparts
"""
import sys, os, json, time, functools, numpy as np, scipy.sparse as sp
import ml_twin as MT, ml_twin_run as R
from ml_scaling_run import CASES

_twin_level0 = MT.twin_level
_TwinML0 = MT.TwinML


def twin_level_s(A, meth, B, local=False, pcap=False, capf=1.0, capfix=None, mult=1):
    """MT.twin_level with mult x the flow steps of the rule (RS/RSd 2, aggregation 4, AIR 1)"""
    if mult == 1: return _twin_level0(A, meth, B, local, pcap, capf, capfix)
    orig = MT.flow_local, MT.flow_sparse
    def scaled(f):
        @functools.wraps(f)
        def g(A_, Q_, X0, M_, Bm, k, *a, **kw): return f(A_, Q_, X0, M_, Bm, k * mult, *a, **kw)
        return g
    MT.flow_local, MT.flow_sparse = scaled(orig[0]), scaled(orig[1])
    try: return _twin_level0(A, meth, B, local, pcap, capf, capfix)
    finally: MT.flow_local, MT.flow_sparse = orig


def make_class(q):
    class TwinMLq(_TwinML0):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            for lv in self.L:
                if MT.CYCLE == 'tpt':                   # T'^q C T  (AIR: T'^q C fc_jacobi): the first q blocks before the correction
                    lv['pre'] = [('q', 'f')] * q; continue
                if self.meth == 'AIR': lv['post'] = [('q', 'f')] * (2 * q) + [('C', 'f')]
                elif lv['sym']: lv['pre'], lv['post'] = [('a', 'f')] + [('q', 'f')] * q, [('q', 'b')] * q + [('a', 'b')]
                else: lv['pre'], lv['post'] = [('a', 'f')] + [('q', 'b')] * q, [('q', 'f')] * q + [('a', 'b')]
    return TwinMLq


VARIANTS = [('rule', 1, 1), ('sweeps2', 1, 2), ('sweeps3', 1, 3), ('both2', 2, 2), ('both3', 3, 3)]

if __name__ == '__main__':
    out, m, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    done = {(d['prob'], d['method'], d['variant']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
    jobs = [(c, v) for c in CASES for v in VARIANTS]
    for (fam, name, meth), (vname, mult, q) in jobs[part::nparts]:
        if (name, meth, vname) in done: continue
        g, kw = R.G[fam][name]; A = sp.csr_matrix(g(m, **kw)); o = dict(fam=fam, prob=name, method=meth, m=m, n=A.shape[0], variant=vname, mult=mult, q=q)
        MT.twin_level = functools.partial(twin_level_s, mult=mult); MT.TwinML = make_class(q)
        try:
            t = time.time(); T, info = MT.twin_auto(A, meth, max_coarse=50); o['setup'] = time.time() - t
            st = T.stats(); o.update(W=st['W'], oc=st['oc'], levels=st['levels'], nnzP=st['nnzP'], tol=info['tol'])
            o['rho'], o['its'] = MT.measure(T.cycle, A, it=80)
            o['WU'] = o['W'] * o['its'] if o['its'] else None
        except Exception as ex: o['err'] = repr(ex)[:160]
        finally: MT.twin_level, MT.TwinML = _twin_level0, _TwinML0
        open(out, 'a').write(json.dumps(o) + '\n')
        print(name, meth, vname, {k: o.get(k) for k in ('rho', 'its', 'W', 'WU', 'oc', 'setup', 'err')}, flush=True)
