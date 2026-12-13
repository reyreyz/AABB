"""Two-grid test: what does dropping the post-smoothing do?  All 240 problem--method pairs (2D m = 32, 3D m = 10).

E = T_post C T_pre,  C = I - P (R A P)^{-1} R A   (exact coarse solve, no coarse filter).
Variants of the smoothing (same transfers P, R in each):
  full     T_post C T_pre          (the method as used)
  nopost   C T_pre                 (post-smoothing removed)
  nopre    T_post C                (pre-smoothing removed)
  allpre   C T_pre T_post          (every sweep moved in front of C, post sweeps first: a cyclic permutation of full)
rho(T_post C T_pre) = rho(C T_pre T_post), so 'allpre' must reproduce 'full' (a check of the code), and 'nopost' differs
from 'full' only by the sweeps it removes.  Flowed method: rho of the dense error map; pyamg (two levels, as shipped):
power iteration.  Work per cycle W in work units (one = nnz(A) multiply-adds).
usage: python tg_nopost.py out.jsonl m dim part nparts
"""
import sys, os, json, time, warnings
import numpy as np, scipy.sparse as sp
warnings.filterwarnings('ignore')
import twogrid as TG, ml_twin as MT, emap_problems as PP, ablation_tg as AB

csr = sp.csr_matrix
VARS = ('full', 'nopost', 'nopre', 'allpre')


def smoothing(pre, post, v):
    """(pre, post) operation lists of a variant"""
    return {'full': (pre, post), 'nopost': (pre, []), 'nopre': ([], post), 'allpre': (post + pre, [])}[v]


def ours(A, meth):
    st = AB.setup(A, meth); P, R = AB.flow_pair(A, meth, st, st['s'], st['dp'], 0.01, st['cv'])
    T = MT.TwinML(A, meth, max_levels=2, afilt=0.0, lv0=AB.lv_of(st, P, R)); lv = T.L[0]
    pre0, post0 = list(lv['pre']), list(lv['post']); o = {}
    for v in VARS:
        lv['pre'], lv['post'] = smoothing(pre0, post0, v)
        o['tw_' + v] = AB.rho(AB.emap(T.cycle, A.shape[0])); o['Wtw_' + v] = T.stats()['W']
    return o


def baseline(A, meth):
    ml = TG.ml_E(A, meth); lev = ml.levels[0]; o = {}
    pre0 = getattr(lev, 'presmoother', None); post0 = getattr(lev, 'postsmoother', None)
    noop = lambda A_, x, b: None
    def chain(*fs):
        fs = [f for f in fs if f is not None]
        def g(A_, x, b):
            for f in fs: f(A_, x, b)
        return g
    # nominal work: residual + P + R + coarse solve + smoothing (symmetric GS = 2 sweeps; AIR fc_jacobi f2 c1 = 2|F| + |C| rows)
    n0 = A.nnz; Pn, Rn, Acn = lev.P.nnz, lev.R.nnz, ml.levels[1].A.nnz
    if meth == 'AIR':
        C = lev.splitting.astype(bool); rows = np.diff(A.indptr); sm = {'pre': 0.0, 'post': (2 * rows[~C].sum() + rows[C].sum()) / n0}
    else: sm = {'pre': 2.0, 'post': 2.0}
    for v in VARS:
        pr, po = {'full': (pre0, post0), 'nopost': (pre0, None), 'nopre': (None, post0), 'allpre': (chain(post0, pre0), None)}[v]
        lev.presmoother = pr if pr is not None else noop; lev.postsmoother = po if po is not None else noop
        o['pa_' + v] = TG.rho_E(A, ml)
        w = {'full': sm['pre'] + sm['post'], 'nopost': sm['pre'], 'nopre': sm['post'], 'allpre': sm['pre'] + sm['post']}[v]
        o['Wpa_' + v] = 1 + (Pn + Rn + Acn) / n0 + w
    return o


if __name__ == '__main__':
    out, m, dim, part, nparts = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    fams = [f for f in PP.FAMILIES if (f.startswith('F8') or f.startswith('F9')) == (dim == '3d')]
    jobs = [(f, l, g, kw, meth) for f in fams for l, g, kw in PP.FAMILIES[f] for meth in TG.METHODS]
    done = {(d['prob'], d['method']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
    for fam, lab, g, kw, meth in jobs[part::nparts]:
        if (lab, meth) in done: continue
        t0 = time.time(); o = dict(fam=fam, prob=lab, method=meth, m=m, dim=dim)
        try:
            A = csr(g(m, **kw)); o['n'] = A.shape[0]; o['sym'] = bool(MT.is_sym(A))
            o.update(baseline(A, meth)); o.update(ours(A, meth))
        except Exception as ex: o['err'] = repr(ex)[:200]
        o['t'] = time.time() - t0
        with open(out, 'a') as fh: fh.write(json.dumps(o) + '\n')
        print(lab, meth, {k: round(v, 4) for k, v in o.items() if k.startswith(('tw_', 'pa_'))}, o.get('err', ''),
              '%.0fs' % o['t'], flush=True)
