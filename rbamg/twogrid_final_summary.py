"""Final two-grid table E vs E' under FIXED rules (chosen per method and per symmetry of A, never per problem):
  RS, RSd        : C/F complement; A symmetric -> projected line-block GS on A, ff|ff (pblk); nonsymmetric -> line-block GS on A_Q (qblk)
  AIR            : C/F complement, post only: line-GS on A_FF, line-GS on A_FF, projected C sweep (QQC; cost 2nF+nC = AIR's FFC)
  SA, UA, PW     : A symmetric -> sqrt(diag A)-weighted aggregate complement (Phi_a = w_a^T), pblk;
                   A nonsymmetric -> root complement r0, C = pf qb | qb pf
                   (q = line-block GS on A_Q, p = projected line-block GS on A)
E      : pyamg as shipped.   E_best : min over E with {its default smoothing, point GS ff, line-block GS, full-A line GS (AIR)}.
usage: python twogrid_final_summary.py [out.md]"""
import sys, json
TOL = 2e-3; M = ['RS', 'RSd', 'AIR', 'SA', 'UA', 'PW']
def load(f):
    try: return {(r['fam'], r['prob'], r['method']): r for r in map(json.loads, open(f)) if 'err' not in r}
    except FileNotFoundError: return {}
lines = []; p = lambda s='': lines.append(s)
for suf, title in (('m32', '2D, m = 32 (n = 1024)'), ('m12_3d', '3D, m = 12 (n = 1728)')):
    ff, bk, pb, mx, wc = (load('results_twogrid_%s_%s.jsonl' % (k, suf)) for k in ('ff', 'blk', 'pb', 'mix', 'wcomp'))
    qq = {(k[0], k[1]): v for k, v in load('results_twogrid_airqqc_%s.jsonl' % suf).items()}
    rows = {}
    for k, b in bk.items():
        a, c, d = ff.get(k, {}), pb.get(k, {}), mx.get(k, {})
        Es = [b['rhoE'], b['rhoE_blk']] + ([a['rhoE_ff']] if 'rhoE_ff' in a else []) + ([c['rhoE_blkfull']] if 'rhoE_blkfull' in c else [])
        meth = k[2]
        if meth in ('RS', 'RSd'): tw = c.get('rho_twpb') if d.get('sym', mx.get((k[0], k[1], 'SA'), {}).get('sym')) else b['rho_twblk']
        elif meth == 'AIR': tw = qq.get((k[0], k[1]), {}).get('rho_QQC')
        else: tw = (wc.get(k, {}).get('rho_w') if d.get('sym') else d.get('rho_C')) if d else None
        if tw is not None: rows[k] = (b['rhoE'], min(Es), tw)
    p('## %s — %d (problem, method) pairs' % (title, len(rows)))
    for j, nm in ((0, 'E (as shipped)'), (1, 'E_best (E with its best smoother option)')):
        b = sum(v[2] < v[j] - TOL for v in rows.values()); w = [(k, v) for k, v in rows.items() if v[2] > v[j] + TOL]
        p("- E' vs %s: better %d, tie %d, worse %d" % (nm, b, len(rows) - b - len(w), len(w)))
        for k, v in w: p('  - worse: %s / %s / %s: %.3f -> %.3f' % (k[0], k[1], k[2], v[j], v[2]))
    big = [(k, v) for k, v in rows.items() if v[1] >= 0.2 and v[2] <= 0.5 * v[1]]
    p("- non-trivial wins (E_best >= 0.2 and E' <= E_best/2): %d" % len(big))
    p(); p('cells: rho_E / rho_E_best / rho_E\'  (bold: E\' better than E_best)'); p()
    p('| family | problem | ' + ' | '.join(M) + ' |'); p('|' + '---|' * (len(M) + 2))
    for fp in dict.fromkeys((k[0], k[1]) for k in rows):
        c = []
        for m in M:
            v = rows.get(fp + (m,))
            if v is None: c.append(''); continue
            t = '%.2f' % v[2]; t = '**%s**' % t if v[2] < v[1] - TOL else t
            c.append('%.2f / %.2f / %s' % (v[0], v[1], t))
        p('| %s | %s | %s |' % (fp[0], fp[1], ' | '.join(c)))
    p()
out = '\n'.join(lines); print(out)
if len(sys.argv) > 1: open(sys.argv[1], 'w').write(__doc__.split('usage')[0].replace('"""', '') + '\n' + out + '\n')
