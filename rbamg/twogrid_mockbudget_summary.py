"""mock-cycle sparsity budget vs fixed rule, E, E_best; work-normalised; rho_CR as a predictor of the exact twin."""
import json, glob, numpy as np
SRC = {'RS': 'sparse3', 'RSd': 'sparse3', 'AIR': 'sparse9', 'SA': 'sparse5', 'UA': 'sparse5', 'PW': 'sparse5'}
def L(pat, key): return {(r['fam'], r['prob'], r['method']): r for f in glob.glob(pat) for r in map(json.loads, open(f)) if key in r}
for lab, d, dF in (('2D m=64', 'm64_p*', 'm64?'), ('3D m=16', 'm16_3d', 'm16_3d*')):
    M = L('results_twogrid_mockbudget_%s.jsonl' % d, 'rho_sp'); F = L('results_twogrid_final_%s.jsonl' % dF, 'rhoE'); W = L('results_twogrid_work_rec_%s.jsonl' % d, 'WT')
    S = {v: L('results_twogrid_%s_%s.jsonl' % (v, d), 'rho_sp') for v in set(SRC.values())}
    ks = [k for k in M if k in F and k in S[SRC[k[2]]]]
    if not ks: continue
    a = lambda f: np.array([f(k) for k in ks])
    rM, nM, rS, nS = a(lambda k: M[k]['rho_sp']), a(lambda k: M[k]['nnzP']), a(lambda k: S[SRC[k[2]]][k]['rho_sp']), a(lambda k: S[SRC[k[2]]][k]['nnzP'])
    rE, rX, rC = a(lambda k: F[k]['rhoE']), a(lambda k: F[k]['rho_tw']), a(lambda k: M[k]['rho_cr'])
    rB = a(lambda k: min(v for kk, v in F[k].items() if kk in ('rhoE', 'rhoE_ff', 'rhoE_blk', 'rhoE_blkfull')))
    ad = a(lambda k: len(M[k]['tries']) > 1); hit = rM <= a(lambda k: M[k]['target'])
    t = lambda x, y: '%d / %d / %d' % ((x < y - 2e-3).sum(), (abs(x - y) <= 2e-3).sum(), (x > y + 2e-3).sum())
    print('\n## %s: %d pairs; budget increased on %d; target met on %d' % (lab, len(ks), ad.sum(), hit.sum()))
    print('adaptive vs fixed rule: %s; median nnz/col %.1f -> %.1f (adapted pairs: %.1f -> %.1f)' % (t(rM, rS), np.median(nS), np.median(nM), np.median(nS[ad]) if ad.any() else 0, np.median(nM[ad]) if ad.any() else 0))
    print('vs E: fixed %s | adaptive %s' % (t(rS, rE), t(rM, rE)))
    print('vs E_best: fixed %s | adaptive %s' % (t(rS, rB), t(rM, rB)))
    h = rB >= 0.1
    print('hard (E_best>=0.1, n=%d): halved fixed %d adaptive %d; /10 fixed %d adaptive %d; geo-mean factor fixed %.1f adaptive %.1f' % (h.sum(), (rS[h] <= rB[h] / 2).sum(), (rM[h] <= rB[h] / 2).sum(),
          (rS[h] <= rB[h] / 10).sum(), (rM[h] <= rB[h] / 10).sum(), np.exp(np.mean(np.log(rB[h] / np.maximum(rS[h], 1e-4)))), np.exp(np.mean(np.log(rB[h] / np.maximum(rM[h], 1e-4))))))
    lc, lx = np.log10(np.maximum(rC, 1e-4)), np.log10(np.maximum(rX, 1e-4))
    print('rho_CR vs exact twin: corr(log) %.2f; rho_CR >= exact on %d/%d (median ratio %.1f)' % (np.corrcoef(lc, lx)[0, 1], (rC >= rX - 2e-3).sum(), len(ks), np.median(np.maximum(rC, 1e-4) / np.maximum(rX, 1e-4))))
    wk = [i for i, k in enumerate(ks) if k in W and ad[i]]
    if wk:   # extra nnz cost: W changes by (nnzP_adapt - nnzP_fixed) * n_c ... approximate via ratio of P nnz (R = P^T for symmetric: x2)
        g = [np.log(max(rM[i], 1e-6)) / (W[ks[i]]['WT'] * (1 + 0.5 * (nM[i] / nS[i] - 1) * (W[ks[i]]['WT'] - 5) / W[ks[i]]['WT'])) / (np.log(max(rS[i], 1e-6)) / W[ks[i]]['WT']) for i in wk]
        print('adapted pairs: approx. per-work gain (digits/work, adaptive / fixed): median %.2f, min %.2f, max %.2f' % (np.median(g), min(g), max(g)))
    for i in np.argsort(rM / np.maximum(rS, 1e-4)):
        if ad[i] and (rS[i] - rM[i] > 0.02 or rM[i] > rS[i] + 2e-3): print('  %-10s %-24s %-4s E %.3f Ebest %.3f CR %.3f exact %.3f | fixed %.3f (%.0f) -> adaptive %.3f (%.0f)' % (*ks[i], rE[i], rB[i], rC[i], rX[i], rS[i], nS[i], rM[i], nM[i]))
