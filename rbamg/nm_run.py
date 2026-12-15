"""Non-Markovian study on the six hard problems of the hist figure (Fig. rb:hist).
jobs: 'tg' two-level, exact and dense, m = 32, 64, 128, k = 1..4:
          NM (A form), NMh (Ahat form), Ms (static P', no history), Mp (pyamg's P, R, k sweeps): spectral radius (ARPACK),
          cycles to 1e-8 (x0 = 0, random b seed 8, cap 1000), work per cycle;
          per (problem, m) also: pyamg shipped (E), matched pyamg T_b T_f C T_f^2 (M), our method's two-level (sp, id)
          -> results_nm_tg.jsonl
      'ml' multilevel, sparsified, m = 32, 64, 128, 256, k = 2:
          NM (nm_auto), Ms (same hierarchy, static P'), ours (twin_auto), matched pyamg (M):
          factor (power iteration), cycles to 1e-8 (cap 200), W per cycle, work to 1e-8, operator complexity
          -> results_nm_ml.jsonl
usage: python nm_run.py job part nparts"""
import sys, os, json, time, numpy as np, scipy.sparse as sp
import nm, ml_twin as MT, twogrid as TG, tg_tpt, ml_twin_run as R
CASES = [('rsrecirc', 'F3 convdiff', 'recirc eps1e-04', 'RS'), ('rsaniso', 'F1 aniso', 'eps1e-04 th0.39', 'RS'),
         ('airchk', 'F2 jump', 'checker c1e+02', 'AIR'), ('saaniso', 'F1 aniso', 'eps1e-02 th0.39', 'SA'),
         ('ualogn', 'F2 jump', 'lognormal c1e+02', 'UA'), ('pwrecirc', 'F3 convdiff', 'recirc eps1e+00', 'PW')]


def cycles(cyc, A, maxit, tol=1e-8, seed=1):
    n = A.shape[0]; b = np.random.default_rng(seed + 7).standard_normal(n); x = np.zeros(n); nb = np.linalg.norm(b)
    for i in range(1, maxit + 1):
        x = cyc(x, b); rr = np.linalg.norm(b - A @ x)
        if not np.isfinite(rr) or rr > 1e10 * nb: return None
        if rr <= tol * nb: return i
    return None


def run_tg(tag, fam, name, meth, m):
    g, kw = R.G[fam][name]; A = sp.csr_matrix(g(m, **kw)); n = A.shape[0]
    o = dict(tag=tag, fam=fam, prob=name, method=meth, m=m, n=n, nnzA=A.nnz); t0 = time.time()
    # references: shipped, matched pyamg, our method (two-level, truncated and ideal transfers)
    ml = TG.ml_E(A, meth); c = MT.pyamg_cycle(ml); o['E'] = dict(rho=nm.spectral_radius(c, n)[0], its=cycles(c, A, 1000))
    ml, W = MT.ml_matched(A, meth, ml=TG.ml_E(A, meth)); c = MT.pyamg_cycle(ml)
    o['M'] = dict(rho=nm.spectral_radius(c, n)[0], its=cycles(c, A, 1000), W=W - ml.levels[-1].A.nnz / A.nnz)   # fine level only
    lv = MT.twin_level(A, meth, np.ones(n), local=True)
    T = MT.TwinML(A, meth, max_levels=2, afilt=0.0, lv0=dict(lv))
    o['sp'] = dict(rho=nm.spectral_radius(T.cycle, n)[0], its=cycles(T.cycle, A, 1000), W=T.stats()['W'] - T.Acoarse.nnz / A.nnz)
    P, Rr = tg_tpt.ideal(A, lv); lvi = dict(lv); lvi['P'], lvi['R'] = P, Rr
    T = MT.TwinML(A, meth, max_levels=2, afilt=0.0, lv0=lvi)
    o['id'] = dict(rho=nm.spectral_radius(T.cycle, n)[0], its=cycles(T.cycle, A, 1000), W=T.stats()['W'] - T.Acoarse.nnz / A.nnz)
    for k in (1, 2, 3, 4):
        for form in ('A', 'Ahat'):
            tl = nm.TwoLevel(A, meth, k, form)
            for kind in (('NM', 'Ms', 'Mp') if form == 'A' else ('NM',)):
                c = tl.cycle(kind); rho, how = nm.spectral_radius(c, n)
                o['%s%s_k%d' % (kind, 'h' if form == 'Ahat' else '', k)] = dict(rho=rho, how=how, its=cycles(c, A, 1000), W=tl.W(kind))
            del tl
    o['t'] = time.time() - t0; return o


def run_ml(tag, fam, name, meth, m, k=2):
    g, kw = R.G[fam][name]; A = sp.csr_matrix(g(m, **kw)); n = A.shape[0]
    o = dict(tag=tag, fam=fam, prob=name, method=meth, m=m, n=n, nnzA=A.nnz, k=k)
    def meas(cyc, W, st):
        rho = TG.rho_power(lambda e: cyc(e, np.zeros(n)), n, it=120); its = cycles(cyc, A, 200)
        st.update(rho=rho, its=its, W=W, work=(W * its if its else None)); return st
    try:
        t = time.time(); H, info = nm.nm_auto(A, meth, k); ts = time.time() - t
        for kind in ('NM', 'Ms'):
            st = H.stats(kind); st.update(setup=ts, tol=info['tol']); o[kind] = meas(H.cycle_fn(kind), st['W'], st)
    except Exception as ex: o['NM'] = dict(err=repr(ex)[:200])
    try:
        t = time.time(); T, info = MT.twin_auto(A, meth); st = T.stats(); st = dict(W=st['W'], oc=st['oc'], levels=st['levels'], setup=time.time() - t, tol=info['tol'])
        o['ours'] = meas(T.cycle, st['W'], st)
    except Exception as ex: o['ours'] = dict(err=repr(ex)[:200])
    try:
        t = time.time(); ml, W = MT.ml_matched(A, meth); st = dict(oc=sum(l.A.nnz for l in ml.levels) / ml.levels[0].A.nnz, levels=len(ml.levels), setup=time.time() - t)
        o['M'] = meas(MT.pyamg_cycle(ml), W, st)
    except Exception as ex: o['M'] = dict(err=repr(ex)[:200])
    return o


if __name__ == '__main__':
    job, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    out = 'results_nm_%s.jsonl' % job
    jobs = [(c, m) for m in ((32, 64, 128) if job == 'tg' else (32, 64, 128, 256)) for c in CASES]
    done = {(o['tag'], o['m']) for o in map(json.loads, open(out))} if os.path.exists(out) else set()
    for c, m in jobs[part::nparts]:
        if (c[0], m) in done: continue
        o = (run_tg if job == 'tg' else run_ml)(*c, m); open(out, 'a').write(json.dumps(o) + '\n')
        print(job, c[0], m, {q: (round(v['rho'], 4), v.get('its')) for q, v in o.items() if isinstance(v, dict) and 'rho' in v}, flush=True)
