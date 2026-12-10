"""Measured two-grid cycle counts for every configuration of the two-grid report, together with its factor (recomputed as a check).
Cycles: random exact solution x (seed 0), b = A x, zero initial guess, count until ||r_k|| <= 1e-8 ||r_0||; None if not reached in 1000.
Configurations (identical to the runs behind the report):
  E      pyamg as shipped                                   (twogrid_final_run.py: rhoE)
  E_ff   pyamg, two forward point GS sweeps                 (rhoE_ff)
  E_blk  pyamg, line-block GS (F-lines for AIR)             (rhoE_blk)
  E_bf   AIR only: pyamg, line-block GS on full A           (rhoE_blkfull)
  tw     ideal transfers, final rule                        (rho_tw)
  sp     approximate ideal transfers, recommended rule      (rho_sp: RS/RSd v3, SA/UA/PW v5, AIR v9)
usage: python twogrid_cycles_run.py out.jsonl m part nparts [families]"""
import sys, os, json, time, numpy as np, scipy.sparse as sp, twogrid as TG, twogrid_blk as TB, twogrid_ff as TF, emap_problems as PP, twogrid_wcomp as WC
out, m, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
fams = sys.argv[5].split('|') if len(sys.argv) > 5 and sys.argv[5] else None
TOL, MAXIT = 1e-8, 1000
PB = ([('p', 'f')] * 2, [('p', 'f')] * 2); QB = ([('q', 'f')] * 2, [('q', 'f')] * 2); CR = ([('p', 'f'), ('q', 'b')], [('q', 'b'), ('p', 'f')])
SY = ([('a', 'f'), ('q', 'f')], [('q', 'b'), ('a', 'b')]); AL = ([('a', 'f'), ('q', 'b')], [('q', 'f'), ('a', 'b')])
done = {(d['fam'], d['prob'], d['method']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
jobs = [(fam, name, g, kw) for fam, P in PP.FAMILIES.items() if (fam in fams if fams else fam[:2] not in ('F8', 'F9')) for name, g, kw in P]

def cyc_ml(ml, A, xs):                                   # measured cycles of a pyamg two-level hierarchy (stationary, no acceleration)
    res = []; ml.solve(A @ xs, x0=np.zeros(A.shape[0]), tol=TOL, maxiter=MAXIT, cycle='V', accel=None, residuals=res)
    return len(res) - 1 if res[-1] <= TOL * res[0] else None

for fam, name, g, kw in jobs[part::nparts]:
    A = sp.csr_matrix(g(m, **kw)); sym = bool(abs(A - A.T).max() <= 1e-12 * abs(A).max())
    xs = np.random.default_rng(0).standard_normal(A.shape[0])
    for meth in TG.METHODS:
        if (fam, name, meth) in done: continue
        t0 = time.time(); o = dict(fam=fam, prob=name, m=m, n=A.shape[0], method=meth, sym=sym)
        try:
            # --- baselines: factor and measured cycles of the same hierarchy
            ml = TG.ml_E(A, meth); o['rhoE'] = TG.rho_E(A, ml); o['cycE'] = cyc_ml(ml, A, xs)
            ml = TG.ml_E(A, meth); o['rhoE_ff'] = TF.E_ff(A, meth, ml); o['cycE_ff'] = cyc_ml(ml, A, xs)
            if meth == 'AIR':
                Fo = np.flatnonzero(TG.ml_E(A, meth).levels[0].splitting == 0); sw = ((), ('f', 'f'))
            else: Fo = None; sw = (('f', 'f'), ('f', 'f'))
            ml = TG.ml_E(A, meth); o['rhoE_blk'] = TB.E_blk(A, ml, sw, Fonly=Fo); o['cycE_blk'] = cyc_ml(ml, A, xs)
            if meth == 'AIR': ml = TG.ml_E(A, meth); o['rhoE_blkfull'] = TB.E_blk(A, ml, sw); o['cycE_blkfull'] = cyc_ml(ml, A, xs)
            # --- ideal transfers, final rule (as twogrid_final_run.py)
            ml = TG.ml_E(A, meth)
            if meth in ('RS', 'RSd', 'AIR'):
                Q, P0, R0, qa = TG.complement(A, meth, ml, 'cf')
                if meth == 'AIR':
                    C = np.flatnonzero(ml.levels[0].splitting)
                    o['rho_tw'], o['cyc_tw'] = TB.twin_mixed(A, Q, P0, R0, [], [('q', 'f'), ('q', 'f'), ('c', 'f')], Conly=C, count=xs)
                else: o['rho_tw'], o['cyc_tw'] = TB.twin_mixed(A, Q, P0, R0, *(PB if sym else QB), count=xs)
            elif sym:
                if meth == 'PW': Agg = sp.csr_matrix(ml.levels[0].P); Agg.data[:] = 1
                else: Agg = sp.csr_matrix(ml.levels[0].AggOp)
                Q, P0, R0, qa = WC.complement_w(A, Agg, np.sqrt(np.abs(A.diagonal()))); o['rho_tw'], o['cyc_tw'] = TB.twin_mixed(A, Q, P0, R0, *PB, count=xs)
            else:
                Q, P0, R0, qa = TG.complement(A, meth, ml, 'r0'); o['rho_tw'], o['cyc_tw'] = TB.twin_mixed(A, Q, P0, R0, *CR, count=xs)
            # --- approximate ideal transfers, recommended sparse rule (as twogrid_sparse3/5/9_run.py)
            ml = TG.ml_E(A, meth); kind = 'cf' if meth in ('RS', 'RSd', 'AIR') else 'r0'
            Q, P0, R0, qa = TG.complement(A, meth, ml, kind); PE = sp.csr_matrix(ml.levels[0].P); RE = sp.csr_matrix(ml.levels[0].R)
            if meth == 'AIR':
                C = np.flatnonzero(ml.levels[0].splitting)
                Pk, Rk, o['nnzP'] = TB.flow_PR_pdrop(A, Q, PE, RE, 1, drop=0.05, rowsum=True, kR=1, dropR=0.01, rowsumR=False, Rbudget='R0')
                o['rho_sp'], o['cyc_sp'] = TB.twin_mixed(A, Q, PE, RE, [], [('q', 'f'), ('q', 'f'), ('C', 'f')], Conly=C, PR=(Pk, Rk), count=xs)
            elif meth in ('RS', 'RSd'):
                Pk, Rk, o['nnzP'] = TB.flow_PR_pdrop(A, Q, PE, RE, 2, drop=0.02, rowsum=True, dropR=0.01, rowsumR=False)
                if sym: Rk = Pk.T
                o['rho_sp'], o['cyc_sp'] = TB.twin_mixed(A, Q, PE, RE, *(SY if sym else AL), PR=(Pk, Rk), count=xs)
            else:
                c1 = np.asarray(TG.phi_of(Q, P0) @ np.ones(A.shape[0])).reshape(-1, 1)
                Pk, Rk, o['nnzP'] = TB.flow_PR_pdrop(A, Q, P0, R0, 4, drop=0.05, rowsum=True, dropR=0.01, rowsumR=False, Bc=c1, bc_mult=True)
                if sym: Rk = Pk.T
                o['rho_sp'], o['cyc_sp'] = TB.twin_mixed(A, Q, P0, R0, *(SY if sym else AL), PR=(Pk, Rk), count=xs)
        except Exception as ex: o['err'] = repr(ex)[:160]
        o['t'] = time.time() - t0; open(out, 'a').write(json.dumps(o) + '\n'); print(json.dumps(o), flush=True)
