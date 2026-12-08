"""Summarize an E -> E' sweep: per (family, problem, method) the base WU, the best rung and the gain WU(E)/WU(E').
usage: python emap_summary.py results.jsonl [--md out.md]"""
import sys, json, collections
rows = [json.loads(l) for l in open(sys.argv[1])]
G = collections.OrderedDict()
for r in rows: G.setdefault((r['fam'], r['prob'], r['method']), {})[r['rung']] = r
lines, stat = [], collections.defaultdict(lambda: [0, 0, 0, 0])   # fam -> [cases, improved>1.2, rescued, base fails & no rescue]
def fmt(r): return '%d/%.0f' % (r['cyc'], r['wu']) if r.get('ok') else 'fail'
lines.append('| family | problem | E | base E | best rung | E′ | gain |'); lines.append('|---|---|---|---|---|---|---|')
for (f, p, m), R in G.items():
    base = R.get('E', {}); ok = [ (r['wu'], rn) for rn, r in R.items() if rn != 'E' and r.get('ok')]
    st = stat[f]; st[0] += 1
    if not ok:
        lines.append('| %s | %s | %s | %s | — | — | — |' % (f, p, m, fmt(base)))
        if not base.get('ok'): st[3] += 1
        continue
    wu, rn = min(ok)
    if base.get('ok'):
        g = base['wu'] / wu; st[1] += g > 1.2; gs = '%.2f×' % g
    else: st[2] += 1; gs = 'rescued'
    lines.append('| %s | %s | %s | %s | %s | %s | %s |' % (f, p, m, fmt(base), rn, fmt(R[rn]), gs))
lines.append(''); lines.append('| family | cases | improved >1.2× | base fails, rung converges | all fail |'); lines.append('|---|---|---|---|---|')
for f, s in stat.items(): lines.append('| %s | %d | %d | %d | %d |' % (f, *s))
txt = '\n'.join(lines); print(txt)
if '--md' in sys.argv: open(sys.argv[sys.argv.index('--md') + 1], 'w').write(txt + '\n')
