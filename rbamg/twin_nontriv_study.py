"""Scaling + error/residual vs work: non-trivial anchored twin vs trivial twin (Example 1) vs PyAMG AIR/RS/SA,
all charged by the same rule (every nonzero touched, incl. diagonal scalings, injections, coarse solve).
usage: python twin_nontriv_study.py out.jsonl probs ms"""
import sys, json, time, numpy as np
import twin_nontriv as T, twin_amg as TA

VARIANTS = {
    'twin non-trivial': dict(T.BASE, coord=1, dP=0, dA=8, Z='jac', zdrop=0.9, R0='air', fuse=1),
    'twin trivial': dict(T.BASE, coord=1, rtrick=0),
}
if __name__ == '__main__':
    out, probs, ms = sys.argv[1], sys.argv[2].split(','), list(map(int, sys.argv[3].split(',')))
    for p in probs:
        for m in ms:
            A = T.csr(T.PROBS[p](m)); xs = np.random.default_rng(0).standard_normal(A.shape[0]); b = A @ xs
            for v, cfg in VARIANTS.items():
                t0 = time.time(); levs, lu, Ac, nnz0 = T.build(A, cfg)
                res, wus, x = T.solve(A, levs, lu, nnz0, b, 1e-10, 100)
                err = []  # error history: rerun storing iterates
                xx = np.zeros_like(b); work = [0.0]; e = [1.0]
                for _ in range(len(res) - 1):
                    xx = T.cycle(levs, lu, 0, b, xx, work, nnz0); e.append(np.linalg.norm(xs - xx) / np.linalg.norm(xs))
                row = dict(prob=p, m=m, n=A.shape[0], v=v, ok=bool(res[-1] < 1e-10), cyc=len(res) - 1, wu=float(wus[-1]),
                           oc=T.opcx(levs, Ac, nnz0), res=list(map(float, res)), wus=list(map(float, wus)), err=e, t=time.time() - t0)
                print('%-10s m=%4d %-17s cyc=%d WU=%.1f oc=%.2f' % (p, m, v, row['cyc'], row['wu'], row['oc']), flush=True)
                open(out, 'a').write(json.dumps(row) + '\n')
            for base in ('AIR', 'RS', 'SA'):
                t0 = time.time()
                try:
                    H = TA.build(A, base); C = TA.Cycle(H); xx = np.zeros_like(b); res, wus, e = [1.0], [0.0], [1.0]
                    for _ in range(300):
                        xx = C.cycle(b, xx); res.append(np.linalg.norm(b - A @ xx) / np.linalg.norm(b)); wus.append(C.wu())
                        e.append(np.linalg.norm(xs - xx) / np.linalg.norm(xs))
                        if res[-1] < 1e-10 or not np.isfinite(res[-1]) or res[-1] > 1e8: break
                    oc = TA.complexities(H)[1]
                except Exception as ex: res, wus, e, oc = [1.0, np.inf], [0, np.inf], [1, np.inf], 0
                row = dict(prob=p, m=m, n=A.shape[0], v='PyAMG ' + base, ok=bool(res[-1] < 1e-10), cyc=len(res) - 1,
                           wu=float(wus[-1]), oc=oc, res=list(map(float, res)), wus=list(map(float, wus)), err=list(map(float, e)), t=time.time() - t0)
                print('%-10s m=%4d %-17s ok=%s cyc=%d WU=%.1f oc=%.2f' % (p, m, row['v'], row['ok'], row['cyc'], row['wu'], oc), flush=True)
                open(out, 'a').write(json.dumps(row) + '\n')
