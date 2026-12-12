"""Multilevel ablation of the flowed method on all 240 problem--method pairs (2D m = 32, 3D m = 10).

The V-cycle of the method as used: ml_twin.TwinML with max_coarse = 50, coarse filter tau = 0.005 ('path' rerouting on symmetric
levels, 'strong' redistribution on nonsymmetric ones), LU on the coarsest level.  Each variant changes ONE ingredient on EVERY
level (the transfers of level l are built from A_l and the near-kernel vector B_l, as in twin_level); the factor is the spectral
radius of the dense error map of one V-cycle.  Variants as in ablation_tg.py, plus
  nofilter    rule without the coarse filter (Galerkin A_c on every level)
and the baseline as shipped (pyamg V-cycle, max_coarse 50).  Per variant also: levels, operator complexity oc, work per cycle W
(TwinML.stats), mean nnz per column of P.
usage: python ablation_ml.py out.jsonl m dim part nparts"""
import sys, os, json, time, warnings
import numpy as np, scipy.sparse as sp
warnings.filterwarnings('ignore')
import twogrid as TG, ml_twin as MT, emap_problems as PP, ablation_tg as AT

csr = sp.csr_matrix
AFILT, MC = 0.005, 50
VARS = ('rule', 'nofilter', 'R0', 'norescale', 'notrunc', 'once_1', 'once_2', 'once_4', 'once_inf', 'ideal', 'ideal_R0',
        'q_only', 'a_only')


def emap(cyc, n):
    I = np.eye(n); z = np.zeros(n); return np.column_stack([cyc(I[:, j].copy(), z) for j in range(n)])


def level(A, meth, B, var):
    """transfers of one level for variant `var` (same constructions as ablation_tg.run_pair, on A_l with B_l)"""
    A = csr(A); st = AT.setup(A, meth, B)
    if var in ('rule', 'nofilter', 'q_only', 'a_only', 'R0'):
        P, R = AT.flow_pair(A, meth, st, st['s'], st['dp'], 0.01, st['cv'])
        if var == 'R0': R = st['T0']
    elif var == 'norescale': P, R = AT.flow_pair(A, meth, st, st['s'], st['dp'], 0.01, None)
    elif var == 'notrunc': P, R = AT.flow_pair(A, meth, st, st['s'], 0.0, 0.0, st['cv'])
    else:                                                        # dense: tau = 1 with d memory terms, ideal
        Ad = A.toarray(); Qd = st['Q'].toarray(); AQd = st['AQ'].toarray(); S0 = st['S0'].toarray(); T0 = st['T0'].toarray()
        nsym = not (st['sym'] and meth != 'AIR')
        if var.startswith('once_') and var != 'once_inf':
            d = int(var[5:])
            def msum(M, X0):                                     # sum_{m<d} K^m N_B M_qx X0  (memory terms)
                N = AT.dense_sym_lbgs(csr(M)); K = np.eye(M.shape[0]) - N @ M; Z = N @ X0; Y = np.zeros_like(Z)
                for _ in range(d): Y += Z; Z = K @ Z
                return Y
            Pd = S0 - Qd @ msum(AQd, Qd.T @ Ad @ S0)
            Rd = (T0.T - Qd @ msum(AQd.T, Qd.T @ Ad.T @ T0.T)).T if nsym else Pd.T
        else:
            Pd = S0 - Qd @ np.linalg.solve(AQd, Qd.T @ Ad @ S0)
            Rd = (T0.T - Qd @ np.linalg.solve(AQd.T, Qd.T @ Ad.T @ T0.T)).T if nsym else Pd.T
        if var in ('ideal', 'ideal_R0'):
            P = csr(Pd); R = st['T0'] if var == 'ideal_R0' else csr(Rd)
        else:                                                    # once_d, once_inf: ONE drop + rescale, rule tolerances
            P = AT.truncate(Pd, st['dp'], st['keep'], st['cv'])
            R = csr(P.T) if not nsym else csr(AT.truncate(Rd.T, 0.01, st['keep'], None, st['bud']).T)
    return AT.lv_of(st, P, R)


def hierarchy(A, meth, var):
    orig = MT.twin_level
    MT.twin_level = lambda A_, meth_, B_, *a, **k: level(A_, meth_, B_, var)
    try: T = MT.TwinML(A, meth, max_coarse=MC, afilt=0.0 if var == 'nofilter' else AFILT, fmode='path')
    finally: MT.twin_level = orig
    for lv in T.L:
        if var == 'q_only':
            lv['pre'] = [op for op in lv['pre'] if op[0] != 'a']; lv['post'] = [op for op in lv['post'] if op[0] != 'a']
            if meth == 'AIR': lv['post'] = [('q', 'f'), ('q', 'f')]
        elif var == 'a_only':
            lv['pre'] = [op for op in lv['pre'] if op[0] != 'q']; lv['post'] = [op for op in lv['post'] if op[0] != 'q']
            if meth == 'AIR': lv['post'] = [('a', 'f'), ('a', 'f')]
    return T


def run_pair(A, meth, only=None):
    A = csr(A); n = A.shape[0]; o = {}
    for var in (only or VARS):
        try:
            T = hierarchy(A, meth, var); X = emap(T.cycle, n); o[var] = AT.rho(X); s = T.stats()
            o['lev_' + var], o['oc_' + var], o['W_' + var], o['nnzP_' + var] = s['levels'], s['oc'], s['W'], s['nnzP']
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as ex:
            o[var] = float('inf'); o['err_' + var] = repr(ex)[:120]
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
            A = csr(g(m, **kw)); o['n'] = A.shape[0]
            try:
                ml = MT.ml_full(A, meth, MC); o['shipped'] = AT.rho(emap(MT.pyamg_cycle(ml), A.shape[0]))
                o['lev_shipped'] = len(ml.levels); o['oc_shipped'] = sum(l.A.nnz for l in ml.levels) / A.nnz
            except Exception as ex: o['shipped'] = float('inf'); o['err_shipped'] = repr(ex)[:120]
            o.update(run_pair(A, meth))
        except Exception as ex: o['err'] = repr(ex)[:200]
        o['t'] = time.time() - t0
        with open(out, 'a') as fh: fh.write(json.dumps(o) + '\n')
        print(lab, meth, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()
                          if k in ('shipped', 'rule', 'nofilter', 'R0', 'once_1', 'once_4', 'lev_rule', 'err')}, '%.0fs' % o['t'], flush=True)
