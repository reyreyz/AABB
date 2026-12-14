"""Two-level runs for sec_rbamg with the T' C T cycle (env RBCYCLE=tpt): exact coarse solve, no coarse filter.
Per pair:
  E   pyamg as shipped (two levels)                       rhoE, cycE
  M   matched pyamg: its two-level hierarchy, T C T        rhoM, cycM, WM   (ml_twin.ml_matched)
  id  ideal transfers P~ = (I - Q A_Q^{-1} Q^T A) P (and R~ likewise), cycle T' C T     rho_id, cyc_id, W_id
  sp  the method's truncated transfers (twin_level, local flow), cycle T' C T            rho_sp, cyc_sp, W_sp
rho by power iteration, cycles to a 1e-8 residual reduction from x0 = 0 with random b (cap 1000).
jobs: 'ladder' all pairs, 2D m = 64 and 3D m = 16   -> results_tpt_tg_m64.jsonl / results_tpt_tg_m16_3d.jsonl
      'scal'   the five pairs of the two-level size study, m = 32, 64, 128  -> results_tpt_tg_scaling.jsonl
usage: python tg_tpt.py job part nparts"""
import sys, os, json, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
assert os.environ.get('RBCYCLE') == 'tpt', 'set RBCYCLE=tpt'
import ml_twin as MT, twogrid as TG, emap_problems as PP
csr = sp.csr_matrix
SCAL = [('F3 convdiff', 'recirc eps1e-04', 'RS'), ('F5 heatflux', 'eps1e-06', 'RS'), ('F1 aniso', 'eps1e-02 th0.39', 'AIR'),
        ('F2 jump', 'checker c1e+06', 'SA'), ('F1 aniso', 'eps1e-02 th0.39', 'PW')]

def ideal(A, lv):
    Q, AQ = lv['Q'], lv['AQ']; lu = spla.splu(sp.csc_matrix(AQ)); P = csr(lv['P'])
    Pt = P.toarray() - Q @ lu.solve((Q.T @ (A @ P)).toarray())
    if lv['sym'] and abs(lv['R'] - P.T).max() == 0: return csr(Pt), csr(Pt.T)
    RT = csr(lv['R']).T.tocsr(); Rt = RT.toarray() - Q @ lu.solve((Q.T @ (A.T @ RT)).toarray(), trans='T')
    return csr(Pt), csr(Rt.T)

def run(fam, name, meth, m, g, kw):
    A = csr(g(m, **kw)); o = dict(fam=fam, prob=name, method=meth, m=m, n=A.shape[0]); t0 = time.time()
    try:
        ml = TG.ml_E(A, meth); o['rhoE'], o['cycE'] = MT.measure(MT.pyamg_cycle(ml), A, maxit=1000)
        ml = TG.ml_E(A, meth); ml, o['WM'] = MT.ml_matched(A, meth, ml=ml); o['rhoM'], o['cycM'] = MT.measure(MT.pyamg_cycle(ml), A, maxit=1000)
    except Exception as ex: o['errE'] = repr(ex)[:200]
    try:
        lv = MT.twin_level(A, meth, np.ones(A.shape[0]), local=True)
        T = MT.TwinML(A, meth, max_levels=2, afilt=0.0, lv0=dict(lv)); o['W_sp'] = T.stats()['W']
        o['rho_sp'], o['cyc_sp'] = MT.measure(T.cycle, A, maxit=1000); o['nnzP_sp'] = lv['P'].nnz / lv['P'].shape[1]
        P, R = ideal(A, lv); lvi = dict(lv); lvi['P'], lvi['R'] = P, R
        T = MT.TwinML(A, meth, max_levels=2, afilt=0.0, lv0=lvi); o['W_id'] = T.stats()['W']
        o['rho_id'], o['cyc_id'] = MT.measure(T.cycle, A, maxit=1000)
    except Exception as ex: o['err'] = repr(ex)[:200]
    o['t'] = time.time() - t0; return o

if __name__ == '__main__':
    job, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    gen = lambda fam, name: [(g, kw) for n, g, kw in PP.FAMILIES[fam] if n == name][0]
    if job == 'ladder':
        jobs = [(f, l, me, 16 if f.startswith(('F8', 'F9')) else 64) for f in PP.FAMILIES for l, g, kw in PP.FAMILIES[f] for me in TG.METHODS]
    else: jobs = [(f, l, me, m) for m in (32, 64, 128) for f, l, me in SCAL]
    PFX = os.environ.get('RBPFX', 'tpt')     # 'thy' for the theory-consistent rerun (RBTPT=theory)
    outf = lambda m: 'results_%s_tg_scaling.jsonl' % PFX if job == 'scal' else ('results_%s_tg_m16_3d.jsonl' % PFX if m == 16 else 'results_%s_tg_m64.jsonl' % PFX)
    done = set()
    for f_ in {outf(j[3]) for j in jobs}:
        if os.path.exists(f_): done |= {(d['fam'], d['prob'], d['method'], d['m']) for d in map(json.loads, open(f_))}
    for fam, name, meth, m in jobs[part::nparts]:
        if (fam, name, meth, m) in done: continue
        o = run(fam, name, meth, m, *gen(fam, name)); open(outf(m), 'a').write(json.dumps(o) + '\n')
        print(job, name, meth, m, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items() if k.startswith(('rho', 'cyc', 'err'))}, '%.0fs' % o['t'], flush=True)
