"""Markov chain stationary vectors: relaxation-based twins vs MLA / SAM (De Sterck et al.) under one work rule.
usage: python markov_study.py out.jsonl probs ms [variants]"""
import sys, json, time, numpy as np
import twin_nontriv as T, markov_problems as M, markov_baselines as B

TW = {'twin trivial': dict(T.BASE, coord=1, rtrick=0),
      'twin F': dict(T.BASE, coord=1, rtrick=1, W0='direct', R0='air', drop=0.1),
      'twin FC': dict(T.BASE, coord=1, rtrick=0, W0='direct', R0='air', drop=0.1, M='FC', omC=0.5),
      'twin anchored': dict(T.BASE, coord=1, dP=0, Z='jac', zdrop=0.9, R0='air', dA=3, drop=0.1, W0='direct')}
LIT = {'SAM V': dict(method='SAM', gamma=1, freeze=3),
       'MLA W': dict(method='MLA', gamma=2, freeze=3)}


def twin_solve(A, cfg, tol=1e-10, maxit=150):
    levs, lu, Ac, n0 = T.build(A, cfg); b = np.zeros(A.shape[0])
    x = np.random.default_rng(0).random(A.shape[0]) + 0.5; x /= x.sum(); work = [0.0]
    r0 = np.linalg.norm(A @ x, 1); res, wus = [1.0], [0.0]
    for k in range(maxit):
        x = T.cycle(levs, lu, 0, b, x, work, n0); x /= x.sum()
        res.append(np.linalg.norm(A @ x, 1) / r0); wus.append(work[0])
        if res[-1] < tol or not np.isfinite(res[-1]) or res[-1] > 1e8: break
    return x, res, wus, T.opcx(levs, Ac, n0)


if __name__ == '__main__':
    out, probs, ms = sys.argv[1], sys.argv[2].split(','), list(map(int, sys.argv[3].split(',')))
    only = sys.argv[4].split(',') if len(sys.argv) > 4 else None
    for p in probs:
        for m in ms:
            A = T.csr(M.PROBS[p](m)); xs = M.stationary(A); xs /= xs.sum()
            for v in list(TW) + list(LIT):
                if only and v not in only: continue
                t0 = time.time()
                try:
                    if v in TW: x, res, wus, oc = twin_solve(A, TW[v])
                    elif LIT[v].get('frozen'): x, res, wus = B.solve_frozen(A, LIT[v]['method'], LIT[v]['freeze'], maxit=150); oc = None
                    else: x, res, wus = B.solve(A, maxit=150, **LIT[v]); oc = None
                    err = float(np.abs(x - xs).max() / xs.max())
                except Exception as ex:
                    res, wus, oc, err = [1.0, np.inf], [0.0, np.inf], None, None
                ok = bool(res[-1] < 1e-10)
                row = dict(prob=p, m=m, n=A.shape[0], v=v, ok=ok, cyc=len(res) - 1, wu=float(wus[-1]), oc=oc, err=err,
                           res=list(map(float, res)), wus=list(map(float, wus)), t=time.time() - t0)
                open(out, 'a').write(json.dumps(row) + '\n')
                print('%-13s m=%4d %-14s %s cyc=%3d WU=%7.1f err=%s' % (p, m, v, 'ok  ' if ok else 'FAIL', row['cyc'], row['wu'],
                      '%.1e' % err if err is not None else '-'), flush=True)
