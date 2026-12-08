"""Multilevel study: convergence vs n and error norm vs work units for twin hierarchies (unoptimized W0 and
SGD-optimized per level) against PyAMG RS / SA / AIR.  Resumable JSONL.
Twin hierarchy (twin_sgd_ml.build): k = 2 twin smoother T_Q = I - Q Q# M A, R = Theorem 3 left twin R0 (I - A Q Q# M)^k with
R0 = [V; I]^T, lumped truncation 0.1 of P' and R'; V(k,0) cycle.  Stationary cycles from x0 = 0, b = A x*.
Work units: 1 WU = nnz(A_0); per level k (nnz A + nnz W + nnz Q#) + nnz A + nnz R + nnz P', coarsest: nnz(L + U).
usage: python twin_sgd_mlstudy.py out.jsonl prob1,prob2 m1,m2,.. variant1,variant2   (variants: twin W0, twin SGD, PyAMG RS|SA|AIR)"""
import sys, json, os, time, numpy as np, scipy.sparse as sp, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/user/AABB/rbamg')
import pyamg
from twin_amg_problems import ROBUST
from twin_sgd_ml import build

def twin_solve(A, levs, lu, xs, b, tol=1e-10, maxit=300):
    nnz0 = A.nnz
    wc = sum(L.k * (L.A.nnz + L.SF.nnz + L.Qsh.nnz) + L.A.nnz + L.R.nnz + L.Pp.nnz for L in levs) + lu.L.nnz + lu.U.nnz
    wc /= nnz0; x = np.zeros_like(b); nb, nx = np.linalg.norm(b), np.linalg.norm(xs)
    res, err, wus = [1.0], [1.0], [0.0]
    def cyc(l, r):
        if l == len(levs): return lu.solve(r)
        L = levs[l]; y = np.zeros_like(r)
        for _ in range(L.k): y = y + L.SF @ (L.Qsh @ (L.Dinv * (r - L.A @ y)))
        return y + L.Pp @ cyc(l + 1, L.R @ (r - L.A @ y))
    for it in range(maxit):
        x = x + cyc(0, b - A @ x); res.append(np.linalg.norm(b - A @ x) / nb); err.append(np.linalg.norm(xs - x) / nx); wus.append(wus[-1] + wc)
        if res[-1] < tol or not np.isfinite(res[-1]) or res[-1] > 1e8: break
    oc = (sum(L.A.nnz for L in levs) + lu.L.nnz * 0 + (levs[-1].R @ levs[-1].A @ levs[-1].Pp).nnz) / nnz0
    return res, err, wus, wc, oc, len(levs) + 1

def pyamg_solve(A, kind, xs, b, tol=1e-10, maxit=300):
    mk = dict(RS=pyamg.ruge_stuben_solver, SA=pyamg.smoothed_aggregation_solver, AIR=pyamg.air_solver)[kind]
    ml = mk(sp.csr_matrix(A)); wc = ml.cycle_complexity(); nb, nx = np.linalg.norm(b), np.linalg.norm(xs)
    res, err, wus = [1.0], [1.0], [0.0]; x = np.zeros_like(b)
    for it in range(maxit):
        x = ml.solve(b, x0=x, tol=1e-300, maxiter=1, accel=None)
        res.append(np.linalg.norm(b - A @ x) / nb); err.append(np.linalg.norm(xs - x) / nx); wus.append(wus[-1] + wc)
        if res[-1] < tol or not np.isfinite(res[-1]) or res[-1] > 1e8: break
    return res, err, wus, wc, ml.operator_complexity(), len(ml.levels)

if __name__ == '__main__':
    out, probs, ms, vs = sys.argv[1], sys.argv[2].split(','), [int(x) for x in sys.argv[3].split(',')], sys.argv[4].split(',')
    done = set()
    if os.path.exists(out):
        for l in open(out): r = json.loads(l); done.add((r['prob'], r['m'], r['v']))
    for prob in probs:
        for m in ms:
            A = sp.csr_array(ROBUST[prob](m)); xs = np.random.default_rng(1).standard_normal(A.shape[0]); b = A @ xs
            for v in vs:
                if (prob, m, v) in done: continue
                t0 = time.time()
                try:
                    if v.startswith('PyAMG'): res, err, wus, wc, oc, nl = pyamg_solve(A, v.split()[1], xs, b); ts = None; lr = None
                    else:
                        levs, lu = build(A, 'W0' if v == 'twin W0' else 'mlblock', pg=True, left=True, droptol=0.1, log=lambda s: print(s, flush=True))
                        ts = time.time() - t0; lr = [L.rr for L in levs]
                        res, err, wus, wc, oc, nl = twin_solve(A, levs, lu, xs, b)
                    ok = res[-1] < 1e-10; cyc = len(res) - 1
                    fac = float((res[-1] / res[min(3, cyc - 1)]) ** (1 / max(cyc - min(3, cyc - 1), 1))) if cyc > 1 else res[-1]
                    row = dict(prob=prob, m=m, n=A.shape[0], v=v, ok=bool(ok), cyc=cyc, wu=wus[-1] if ok else None, wu_cycle=wc, fac=min(fac, 99),
                               oc=oc, nlev=nl, setup_s=ts, level_rho=lr, res=res, err=err, wus=wus, t=time.time() - t0)
                except Exception as e:
                    row = dict(prob=prob, m=m, n=A.shape[0], v=v, ok=False, err_msg=repr(e)[:200], t=time.time() - t0)
                with open(out, 'a') as f: f.write(json.dumps(row) + '\n')
                print('%-16s m=%4d %-11s ok=%s cyc=%s WU=%s fac=%.3f oc=%.2f (%.0fs)' % (prob, m, v, row['ok'], row.get('cyc'), row.get('wu') and '%.0f' % row['wu'],
                      row.get('fac', 99), row.get('oc', 0), row['t']), flush=True)
