r"""latex/data/run_numbers.tex: the numbers the text of sec_rbamg quotes, as macros, from results_<RBPFX>_* (default 'pair').
Steps not finished yet give \rbTBD (bold "TBD") so the text compiles while the runs go.  Usage: \input{data/run_numbers.tex}, then e.g.
\rbRatesMedT.  Conventions as rbamg_section_data_tpt.py: multilevel converged = its < 200 and rho < 1; WU = W x its; not converged -> 200 cycles."""
import json, os, glob, numpy as np
import os as _os; DATA = _os.environ.get('RBDATA') or ('latex/data_pair' if _os.environ.get('RBPFX') == 'pair' else 'latex/data')   # exact-pairing data kept apart
PFX = os.environ.get('RBPFX', 'pair'); DONE = lambda s: os.path.exists('logs_%s/%s.done' % (PFX, s))
L = lambda f: [json.loads(l) for l in open(f)] if os.path.exists(f) else []
CAP = 200; conv = lambda s: bool(s.get('its')) and s['its'] < CAP and s.get('rho', 2) < 1; its = lambda s: s['its'] if conv(s) else CAP
mac = {}
def put(name, v, fmt='%s'): mac[name] = (fmt % v) if v is not None else None
# ---- rates (Fig. rb:rates): 24 pairs, n = 128^2
R = L('results_%s_m128.jsonl' % PFX) if DONE('rates') else []
if R:
    t = [d['tw'] for d in R]; b = [d['M'] for d in R]; e = [d['E'] for d in R]
    put('rbRatesNpairs', len(R)); put('rbRatesMedT', np.median([s['rho'] for s in t]), '%.3f'); put('rbRatesMedB', np.median([s['rho'] for s in b]), '%.3f')
    put('rbRatesMedE', np.median([s['rho'] for s in e]), '%.3f')
    put('rbRatesSmallerB', sum(x['rho'] < y['rho'] for x, y in zip(t, b)))
    for k, S in (('T', t), ('B', b), ('E', e)): put('rbRatesNonconv' + k, sum(not conv(s) for s in S))
    for k, S in (('T', t), ('B', b), ('E', e)): put('rbRatesWUcyc' + k, np.median([s['W'] for s in S]), '%.1f')
    for k, S in (('B', b), ('E', e)):
        r = np.array([x['W'] * its(x) / (y['W'] * its(y)) for x, y in zip(t, S)])
        put('rbRatesRatioMed' + k, np.median(r), '%.3f'); put('rbRatesRatioGm' + k, np.exp(np.mean(np.log(r))), '%.3f'); put('rbRatesWins' + k, int((r < 1).sum()))
# ---- ladder (Table rb:ladder): the table itself is data/ladder_table.tex; here the hard medians of the two cycle rows
for tag, f in (('Two', 'results_%s_tg_m64.jsonl'), ('Three', 'results_%s_tg_m16_3d.jsonl')):
    N = [d for d in L(f % PFX) if 'err' not in d and 'errE' not in d] if DONE('ladder') else []
    fams = ('F1', 'F2', 'F3', 'F4', 'F5') if tag == 'Two' else ('F8', 'F9'); N = [d for d in N if d['fam'][:2] in fams]
    if N:
        H = [d for d in N if d['rhoE'] >= 0.2]; put('rbLad%sN' % tag, len(N)); put('rbLad%sHard' % tag, len(H))
        for r in ('E', 'M'): put('rbLad%sMed%s' % (tag, r), np.median([d['rho' + r] for d in N]), '%.3f'); put('rbLad%sHardMed%s' % (tag, r), np.median([d['rho' + r] for d in H]), '%.3f')
        for r in ('id', 'sp'): put('rbLad%sMed%s' % (tag, r), np.median([d['rho_' + r] for d in N]), '%.3f'); put('rbLad%sHardMed%s' % (tag, r), np.median([d['rho_' + r] for d in H]), '%.3f')
        put('rbLad%sDivSp' % tag, sum(d['rho_sp'] >= 1 for d in N))
        # twin rungs (ideal transfers, twin sweeps only): results_twogrid_ladder_*, the same pairs as Table rb:ladder (twogrid_ladder_summary_tpt.py)
        Lad = {(d['fam'], d['prob'], d['method']): d for g in glob.glob('results_twogrid_ladder_%s.jsonl' % ('m64_p*' if tag == 'Two' else 'm16_3d'))
               for d in map(json.loads, open(g)) if 'err' not in d and 'errE' not in d}
        key = lambda d: (d['fam'], d['prob'], d['method']); K = [d for d in N if key(d) in Lad]; HK = [d for d in K if d['rhoE'] >= 0.2]
        for r in ('jac', 'pgs', 'lgs'):
            put('rbLad%sMed%s' % (tag, r), np.median([min(Lad[key(d)]['rho_' + r], 9.9) for d in K]), '%.3f')
            put('rbLad%sHardMed%s' % (tag, r), np.median([min(Lad[key(d)]['rho_' + r], 9.9) for d in HK]), '%.3f')
            put('rbLad%sNonconv%s' % (tag, r), sum(Lad[key(d)].get('cyc_' + r) is None for d in K))
        for r, c in (('E', 'cycE'), ('M', 'cycM'), ('id', 'cyc_id'), ('sp', 'cyc_sp')): put('rbLad%sNonconv%s' % (tag, r), sum(d.get(c) is None for d in K))
# ---- space-time and graph (Table rb:stg)
G = L('results_%s_stg_m128.jsonl' % PFX) if DONE('stg') else []
if G:
    ok = lambda r: r.get('its') is not None and r.get('rho', 9) < 1; wu = lambda r: r['W'] * r['its'] if ok(r) else np.inf
    for fam, tg in (('F6', 'ST'), ('F7', 'Gr')):
        D = [d for d in G if d['fam'][:2] == fam]; put('rbStg%sN' % tg, len(D))
        put('rbStg%sWinsB' % tg, sum(wu(d['tw']) < wu(d['M']) for d in D)); put('rbStg%sWinsE' % tg, sum(wu(d['tw']) < wu(d['E']) for d in D))
        put('rbStg%sNonconvT' % tg, sum(not ok(d['tw']) for d in D))
# ---- multilevel scaling (Fig. rb:scaling): per-case exponents are data/scal_fit.tex; here the 256^2 work range
S = [d for d in L('results_%s_scaling.jsonl' % PFX) if d['m'] == 256] if DONE('scal') else []
if S:
    w = [d['tw']['W'] * its(d['tw']) for d in S]; put('rbScalWUmin', min(w), '%.0f'); put('rbScalWUmax', max(w), '%.0f')
    put('rbScalNonconvB', sum(not conv(d['M']) for d in S)); put('rbScalNonconvE', sum(not conv(d['E']) for d in S)); put('rbScalN', len(S))
# ---- histories (Fig. rb:hist): WU to 1e-8 / 1e-10 for ours, error at 1000 WU for matched and shipped
if DONE('hist'):
    for f in sorted(glob.glob(DATA + '/hist_*.dat')):
        tag = os.path.basename(f)[5:-4]; X = np.loadtxt(f, comments='#', skiprows=2); cap = tag.capitalize()
        w, e = X[:, 0], X[:, 1]
        for q, th in (('Eight', 1e-8), ('Ten', 1e-10)):
            i = np.flatnonzero(e <= th); put('rbHist%sWU%s' % (cap, q), w[i[0]] if len(i) else None, '%.0f')
        for c, lab in ((2, 'E'), (4, 'B')):
            j = np.flatnonzero(X[:, c] <= 1000); put('rbHist%sErr%s' % (cap, lab), X[j[-1], c + 1] if len(j) else None, '%.1e')
NAMES = (['rbRatesNpairs', 'rbRatesMedT', 'rbRatesMedB', 'rbRatesMedE', 'rbRatesSmallerB'] + ['rbRates%s%s' % (q, k) for q in ('Nonconv', 'WUcyc') for k in 'TBE']
         + ['rbRates%s%s' % (q, k) for q in ('RatioMed', 'RatioGm', 'Wins') for k in 'BE']
         + ['rbLad%s%s' % (t, q) for t in ('Two', 'Three') for q in ['N', 'Hard', 'DivSp'] + ['%s%s' % (h, r) for h in ('Med', 'HardMed') for r in ('E', 'M', 'id', 'sp')]]
         + ['rbLad%s%s%s' % (t, h, r) for t in ('Two', 'Three') for h in ('Med', 'HardMed', 'Nonconv') for r in ('jac', 'pgs', 'lgs')]
         + ['rbLad%sNonconv%s' % (t, r) for t in ('Two', 'Three') for r in ('E', 'M', 'id', 'sp')]
         + ['rbStg%s%s' % (t, q) for t in ('ST', 'Gr') for q in ('N', 'WinsB', 'WinsE', 'NonconvT')]
         + ['rbScalWUmin', 'rbScalWUmax', 'rbScalNonconvB', 'rbScalNonconvE', 'rbScalN']
         + ['rbHist%s%s' % (t.capitalize(), q) for t in ('airchk', 'pwrecirc', 'rsaniso', 'rsrecirc', 'saaniso', 'ualogn') for q in ('WUEight', 'WUTen', 'ErrE', 'ErrB')])
for k in NAMES: mac.setdefault(k, None)
os.makedirs(DATA, exist_ok=True)
with open(DATA + '/run_numbers.tex', 'w') as f:
    f.write('%% generated by run_numbers.py from results_%s_*; do not edit\n\\providecommand{\\rbTBD}{\\textbf{TBD}}\n' % PFX)
    for k, v in mac.items(): f.write('\\def\\%s{%s}\n' % (k, '\\rbTBD' if v is None else v))
    # step flags for sec_rbamg_new.tex: \rbIfDone{step}{shown when done}{shown while pending}
    f.write('\\providecommand{\\rbIfDone}[3]{\\ifcsname rbDone#1\\endcsname #2\\else #3\\fi}\n')
    for s in ('rates', 'ladder', 'stg', 'tgscal', 'scal', 'hist'):
        if DONE(s): f.write('\\expandafter\\def\\csname rbDone%s\\endcsname{}\n' % s)
print(len(mac), 'macros'); [print(' ', k, v) for k, v in mac.items()]
