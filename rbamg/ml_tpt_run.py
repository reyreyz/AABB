"""Multilevel runs for sec_rbamg with the T' C T cycle (env RBCYCLE=tpt, RBFMODE=path (the paper's filter) set by the caller).
  ours    : twin_auto (local flow, automatic coarse filter, the paper's 'path' filter), cycle T' C T
  M       : matched pyamg baseline, its own hierarchy with T C T (ml_twin.ml_matched)
  E       : pyamg as shipped (reference)
jobs: 'scal'  10 scaling pairs x m = 32, 64, 128, 256  -> results_tpt_scaling.jsonl
      'rates' 24 promoted pairs at m = 128               -> results_tpt_m128.jsonl
      'stg'   space-time (F6) and graph (F7) families x 6 methods at m = 128 -> results_tpt_stg_m128.jsonl (separate section)
      'hist'  6 histories at m = 256                     -> latex/data/hist_<tag>.dat (columns wtw etw wE eE wB eB; B = matched)
usage: python ml_tpt_run.py job part nparts"""
import sys, os, json, time, numpy as np, scipy.sparse as sp
assert os.environ.get('RBCYCLE') == 'tpt', 'set RBCYCLE=tpt'
import ml_twin as MT, ml_twin_run as R
import rbamg_section_data_tags as TG_
import os as _os; DATA = _os.environ.get('RBDATA') or ('latex/data_pair' if _os.environ.get('RBPFX') == 'pair' else 'latex/data')   # exact-pairing data kept apart

key = lambda o: (o['fam'], o['prob'], o['method'])

def stats_ml(ml):
    As = [l.A for l in ml.levels]; return dict(oc=sum(a.nnz for a in As) / As[0].nnz, levels=len(As))

def run_pair(fam, name, meth, m, it=80):
    g, kw = R.G[fam][name]; A = sp.csr_matrix(g(m, **kw)); o = dict(fam=fam, prob=name, method=meth, m=m, n=A.shape[0], nnzA=A.nnz)
    try:
        t = time.time(); T, info = MT.twin_auto(A, meth); ts = time.time() - t; st = T.stats(); st['setup'] = ts; st['auto'] = info
        st['rho'], st['its'] = MT.measure(T.cycle, A, it=it); o['tw'] = st
    except Exception as ex: o['tw'] = dict(err=repr(ex)[:200])
    for kind in ('M', 'E'):
        try:
            t = time.time()
            if kind == 'M': ml, W = MT.ml_matched(A, meth)
            else: ml = MT.ml_full(A, meth, 50); W = MT.ml_work(ml, meth, 'E')['W']
            st = stats_ml(ml); st['W'] = W; st['setup'] = time.time() - t
            st['rho'], st['its'] = MT.measure(MT.pyamg_cycle(ml), A, it=it); o[kind] = st
        except Exception as ex: o[kind] = dict(err=repr(ex)[:200])
    return o

def hist(cyc, A, W, xs, maxit=200, tol=1e-10):
    b = A @ xs; x = np.zeros_like(b); e = [1.0]; nx = np.linalg.norm(xs)
    for k in range(maxit):
        x = cyc(x, b); r = np.linalg.norm(xs - x) / nx; e.append(r)
        if not np.isfinite(r) or r > 1e6 or r < tol: break
    return np.arange(len(e)) * W, np.array(e)

if __name__ == '__main__':
    job, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    if job in ('scal', 'rates', 'stg'):
        PFX = os.environ.get('RBPFX', 'tpt')     # 'thy' for the theory-consistent rerun (RBTPT=theory)
        out = os.environ.get('RBOUT') or {'scal': 'results_%s_scaling.jsonl', 'rates': 'results_%s_m128.jsonl', 'stg': 'results_%s_stg_m128.jsonl'}[job] % PFX
        if job == 'scal': jobs = [(k, m) for m in (32, 64, 128, 256) for k in TG_.TAG if TG_.TAG[k] in os.environ.get('RBTAGS', TG_.TAG[k]).split(',')]
        elif job == 'rates': jobs = [(key(o), 128) for o in map(json.loads, open('results_ml_twin_m128.jsonl'))]
        else: jobs = [((f, nm, meth), 128) for f in ('F6 spacetime', 'F7 graph') for nm in R.G[f] for meth in ('RS', 'RSd', 'AIR', 'SA', 'UA', 'PW')]
        done = {(key(o), o['m']) for o in map(json.loads, open(out))} if os.path.exists(out) else set()
        for k, m in jobs[part::nparts]:
            if (k, m) in done: continue
            o = run_pair(*k, m); open(out, 'a').write(json.dumps(o) + '\n')
            print(job, k, m, {q: (round(o[q].get('rho', -1), 4), o[q].get('its')) for q in ('tw', 'M', 'E')}, flush=True)
    else:
        CASES = [('rsrecirc', 'F3 convdiff', 'recirc eps1e-04', 'RS'), ('rsaniso', 'F1 aniso', 'eps1e-04 th0.39', 'RS'),
                 ('airchk', 'F2 jump', 'checker c1e+02', 'AIR'), ('saaniso', 'F1 aniso', 'eps1e-02 th0.39', 'SA'),
                 ('ualogn', 'F2 jump', 'lognormal c1e+02', 'UA'), ('pwrecirc', 'F3 convdiff', 'recirc eps1e+00', 'PW')]
        m = 256
        for tag, fam, name, meth in CASES[part::nparts]:
            g, kw = R.G[fam][name]; A = sp.csr_matrix(g(m, **kw)); xs = np.random.default_rng(11).standard_normal(A.shape[0])
            T, info = MT.twin_auto(A, meth); out = {'tw': hist(T.cycle, A, T.stats()['W'], xs)}
            ml = MT.ml_full(A, meth, 50); out['E'] = hist(MT.pyamg_cycle(ml), A, MT.ml_work(ml, meth, 'E')['W'], xs)
            ml, W = MT.ml_matched(A, meth); out['M'] = hist(MT.pyamg_cycle(ml), A, W, xs)
            L = max(len(v[0]) for v in out.values()); cols = []
            for q in ('tw', 'E', 'M'):
                w, e = out[q]; cols += [np.r_[w, [np.nan] * (L - len(w))], np.r_[e, [np.nan] * (L - len(e))]]
            with open(DATA + '/hist_%s.dat' % tag, 'w') as f:
                cyc = "C T'_f^2 (AIR: C T'_f), no post; B = matched pyamg with the same pre-smoothing, no post" if MT.TPT == 'fonly' else "T_b T_f C T'_f^2 (AIR: T_b T_f C T'_f); B = matched pyamg with the same pre and post" if MT.TPT == 'fpost' else "T_f C T'_f^2 (AIR too); B = matched pyamg with the same pre and post" if MT.TPT == 'fpost1' else "T_b T_f C T'_f^2 (AIR: C T'_f); B = matched pyamg T_b T_f C T_f^2 (AIR: default)" if MT.TPT == 'theory' else "T' C T; B = matched pyamg (T C T)"
                f.write("# %s %s %s n=%d; cycle %s; auto tol=%g\nwtw etw wE eE wB eB\n" % (meth, fam, name, A.shape[0], cyc, info['tol']))
                for row in zip(*cols): f.write(' '.join('nan' if not np.isfinite(v) else '%.6g' % v for v in row) + '\n')
            print('hist', tag, 'tol', info['tol'], 'lens', [len(v[0]) for v in out.values()], flush=True)
