"""Live results page for the theory-consistent rerun of sec_rbamg (run_theory_all.sh / run_theory_rest.sh, results_thy_*).
Writes rbamg/live/results_live.html: one section per step, with status, the numbers for the text and LaTeX tables.
usage: python live_results.py"""
import json, os, glob, math, html, statistics as st, datetime
import numpy as np
PFX = os.environ.get('RBPFX', 'thy'); OUT = 'live/results_live.html' if PFX == 'thy' else 'live/results_live_%s.html' % PFX
TITLE = 'Theory rerun results' if PFX == 'thy' else 'Exact-pairing rerun results'
from rbamg_section_data_tags import TAG
os.chdir(os.path.dirname(os.path.abspath(__file__)))
CAP = 200; key = lambda o: (o['fam'], o['prob'], o['method'])
def L(p):
    out = []
    for f in sorted(glob.glob(p)):
        for l in open(f):
            try: out.append(json.loads(l))
            except Exception: pass
    return out
conv = lambda s: bool(s.get('its')) and s['its'] < CAP and s.get('rho', 2) < 1
its = lambda s: s['its'] if conv(s) else CAP
wk = lambda s: s['W'] * its(s)
gm = lambda v: math.exp(st.mean(map(math.log, v))) if v else float('nan')
def name(fam, prob):
    f = fam.split()[0]; p = prob
    if f == 'F1': p = 'Poisson' if p.startswith('eps1e+00') else 'aniso. ' + p.replace('eps', 'ε=').replace(' th', ', θ=')
    elif f == 'F2': p = p.replace(' c', ' ')
    elif f == 'F3': p = p.replace(' eps', ' ε=')
    elif f == 'F5': p = 'heat flux ' + p.replace('eps', 'ε=')
    elif f == 'F6': p = 'space-time ' + p
    elif f == 'F7': p = 'graph ' + p
    elif f in ('F8', 'F9'): p = '3D ' + p
    return p
done = lambda s: os.path.exists('logs_'+PFX+'/%s.done' % s)
def status(step, n, N):
    if done(step): return '<span class="st ok">done</span>'
    if n == 0: return '<span class="st q">queued</span>'
    return '<span class="st run">running · %d of %d</span>' % (n, N)
f3 = lambda v: '—' if v is None or (isinstance(v, float) and not math.isfinite(v)) else ('&gt;1' if v >= 1 else '%.3f' % v)
cyc = lambda s: '%d' % s['its'] if conv(s) else '&gt;200'
S = []   # sections

# ---------------------------------------------------------------- 1. rates (24 pairs, 128^2)
R = L('results_'+PFX+'_m128.jsonl'); R = [d for d in R if 'err' not in d.get('tw', {})]
body = ''
if R:
    rt = [min(d['tw']['rho'], 1) for d in R]; rm = [min(d['M']['rho'], 1) for d in R]; re_ = [min(d['E']['rho'], 1) for d in R]
    rat = [wk(d['tw']) / wk(d['M']) for d in R]; ratE = [wk(d['tw']) / wk(d['E']) for d in R]
    wpc = st.median([d['tw']['W'] for d in R]); wpcM = st.median([d['M']['W'] for d in R]); wpcE = st.median([d['E']['W'] for d in R])
    nc = sum(not conv(d['tw']) for d in R); ncM = sum(not conv(d['M']) for d in R); ncE = sum(not conv(d['E']) for d in R)
    fails = [name(d['fam'], d['prob']) + ' (' + d['method'] + ')' for d in R if not conv(d['tw'])]
    body += '<div class="kpis">' + ''.join('<div><b>%s</b><span>%s</span></div>' % kv for kv in [
        ('%.3f' % st.median(rt), 'median factor, ours'), ('%.3f' % st.median(rm), 'median factor, matched'),
        ('%d / %d' % (sum(a < b for a, b in zip(rt, rm)), len(R)), 'smaller factor than matched'),
        ('%.3f' % st.median(rat), 'median work ratio ours / matched'), ('%d / %d' % (sum(x < 1 for x in rat), len(R)), 'less work than matched')]) + '</div>'
    body += '<ul class="facts"><li>Median factor: ours %.3f, matched %.3f, pyamg as shipped %.3f.</li>' % (st.median(rt), st.median(rm), st.median(re_))
    body += '<li>Not reaching 10⁻⁸ within 200 cycles: ours %d%s, matched %d, as shipped %d.</li>' % (nc, (' (' + ', '.join(fails) + ')') if fails else '', ncM, ncE)
    body += '<li>Work per cycle (median WU): ours %.1f, matched %.1f, as shipped %.1f.</li>' % (wpc, wpcM, wpcE)
    body += '<li>Work to 10⁻⁸, ours / matched: median %.3f, geometric mean %.3f, ours less on %d of %d (non-converged baselines counted at 200 cycles, so these ratios are upper bounds).</li>' % (st.median(rat), gm(rat), sum(x < 1 for x in rat), len(R))
    body += '<li>Ours / pyamg as shipped: median %.3f, geometric mean %.3f, ours less on %d of %d.</li></ul>' % (st.median(ratE), gm(ratE), sum(x < 1 for x in ratE), len(R))
    rows = ''.join('<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%.0f</td><td>%.0f</td><td>%.2f</td></tr>' % (
        d['method'], html.escape(name(d['fam'], d['prob'])), f3(d['E']['rho']), f3(d['M']['rho']), f3(d['tw']['rho']), cyc(d['M']), cyc(d['tw']), wk(d['M']), wk(d['tw']), wk(d['tw']) / wk(d['M']))
        for d in sorted(R, key=lambda d: (['RS', 'RSd', 'AIR', 'SA', 'UA', 'PW'].index(d['method']), d['fam'], d['prob'])))
    body += '<div class="scroll"><table><thead><tr><th>method</th><th>problem</th><th>ρ shipped</th><th>ρ matched</th><th>ρ ours</th><th>cyc matched</th><th>cyc ours</th><th>WU matched</th><th>WU ours</th><th>ratio</th></tr></thead><tbody>' + rows + '</tbody></table></div>'
S.append(('rates', 'V-cycle convergence factor and work, 24 promoted pairs, n = 128²', status('rates', len(R), 24), body))

# ---------------------------------------------------------------- 2. two-level ladder (rho only)
N2 = {key(d): d for d in L('results_'+PFX+'_tg_m64.jsonl') if 'err' not in d and 'errE' not in d}
N3 = {key(d): d for d in L('results_'+PFX+'_tg_m16_3d.jsonl') if 'err' not in d and 'errE' not in d}
OLD2 = {key(d): d for d in L('results_twogrid_ladder_m64_p*.jsonl')}; OLD3 = {key(d): d for d in L('results_twogrid_ladder_m16_3d.jsonl')}
RUNG = [('E', 'pyamg (as shipped)'), ('M', 'matched pyamg (T_b T_f C T_f²)'), ('jac', 'ideal transfers, twin of Jacobi (F-relaxation)'),
        ('pgs', 'ideal transfers, twin of Gauss–Seidel'), ('lgs', 'ideal transfers, twin of line-block Gauss–Seidel'),
        ('id', "ideal transfers, T_b T_f C T'_f²"), ('sp', "truncated transfers, T_b T_f C T'_f²")]
RUNGTEX = {'E': 'pyamg (as shipped)', 'M': r'matched pyamg ($T_bT_f\,C\,T_f^2$)', 'jac': r'ideal transfers, twin of Jacobi ($\mathcal F$-relaxation)',
           'pgs': r'ideal transfers, twin of Gauss--Seidel', 'lgs': r'ideal transfers, twin of line-block Gauss--Seidel',
           'id': r"ideal transfers, $T_bT_f\,C\,T_f'^2$", 'sp': r"truncated transfers, $T_bT_f\,C\,T_f'^2$"}
def lad(N, OLD, fams):
    K = [k for k in N if k[0][:2] in fams and k in OLD]; hard = [k for k in K if N[k]['rhoE'] >= 0.2]
    def g(k, r):
        if r in ('E', 'M'): return N[k]['rho' + r]
        if r in ('id', 'sp'): return N[k].get('rho_' + r, float('nan'))
        return OLD[k]['rho_' + r]
    med = lambda ks, r: float(np.median([min(g(k, r), 9.9) for k in ks])) if ks else float('nan')
    div = lambda r: sum(g(k, r) >= 1 for k in K)
    return len(K), len(hard), {r: (med(K, r), med(hard, r), div(r)) for r, _ in RUNG}
n2, h2, c2 = lad(N2, OLD2, ('F1', 'F2', 'F3', 'F4', 'F5')); n3, h3, c3 = lad(N3, OLD3, ('F8', 'F9'))
body = ''
if n2 or n3:
    body += '<p class="note">Two-level, exact coarse solve, no coarse filter. Median spectral radius ρ(E) over all pairs and over the hard pairs (pyamg as shipped ρ ≥ 0.2); the twin rungs (ideal transfers, complement sweeps only) do not depend on the cycle and come from the earlier ladder runs.</p>'
    rows = ''.join('<tr><td>%s</td><td>%s</td><td>%s</td><td>%d</td><td>%s</td><td>%s</td><td>%d</td></tr>' % (html.escape(lab), f3(c2[r][0]), f3(c2[r][1]), c2[r][2], f3(c3[r][0]), f3(c3[r][1]), c3[r][2]) for r, lab in RUNG)
    body += '<div class="scroll"><table><thead><tr><th>rung</th><th>2D all</th><th>2D hard</th><th>2D ρ≥1</th><th>3D all</th><th>3D hard</th><th>3D ρ≥1</th></tr></thead><tbody>' + rows + '</tbody></table></div>'
    body += '<p class="note">2D: %d pairs (%d hard) at 64²; 3D: %d pairs (%d hard) at 16³.</p>' % (n2, h2, n3, h3)
    T = [r'\begin{tabular}{@{}l rr rr@{}}\toprule', r' & \multicolumn{2}{c}{2D, $n=64^2$, %d pairs} & \multicolumn{2}{c}{3D, $n=16^3$, %d pairs}\\' % (n2, n3),
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-5} rung & all & hard & all & hard\\\midrule']
    T += ['%s & %.3f & %.3f & %.3f & %.3f\\\\' % (RUNGTEX[r], c2[r][0], c2[r][1], c3[r][0], c3[r][1]) for r, _ in RUNG] + [r'\bottomrule\end{tabular}']
    body += '<details open><summary>LaTeX (ladder_table.tex)</summary><pre>' + html.escape('\n'.join(T)) + '</pre></details>'
S.append(('ladder', 'Two-level ladder: median spectral radius, 2D and 3D', status('ladder', len(N2) + len(N3), 240), body))

# ---------------------------------------------------------------- 3. space-time and graph
G = {key(d): d for d in L('results_'+PFX+'_stg_m128.jsonl')}
body = ''
if G:
    rows = ''
    for k, d in sorted(G.items(), key=lambda kv: (kv[0][0], kv[0][1], ['RS', 'RSd', 'AIR', 'SA', 'UA', 'PW'].index(kv[0][2]))):
        t = N2.get(k, {}); tw, M, E = d.get('tw', {}), d.get('M', {}), d.get('E', {})
        w = lambda s: ('%.0f' % wk(s)) if 'W' in s and conv(s) else '—'
        rows += '<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>' % (
            html.escape(name(*k[:2])), k[2], cyc(tw) if 'rho' in tw else 'err', w(tw), w(M), w(E), f3(t.get('rho_sp')), f3(t.get('rhoM')))
    win = [k for k, d in G.items() if 'W' in d.get('tw', {}) and 'W' in d.get('M', {}) and wk(d['tw']) < wk(d['M'])]
    body += '<p class="facts">Ours needs less work than matched pyamg on %d of %d pairs.</p>' % (len(win), len(G))
    body += '<div class="scroll"><table><thead><tr><th>problem</th><th>method</th><th>cycles</th><th>WU ours</th><th>WU matched</th><th>WU shipped</th><th>2-level ρ ours</th><th>2-level ρ matched</th></tr></thead><tbody>' + rows + '</tbody></table></div>'
S.append(('stg', 'Space-time and graph problems: V-cycle at 128², two-level ρ at 64²', status('stg', len(G), 30), body))

# ---------------------------------------------------------------- 4. two-level size study (rho vs n)
Z = L('results_'+PFX+'_tg_scaling.jsonl'); body = ''
if Z:
    by = {}
    for d in Z: by.setdefault((d['fam'], d['prob'], d['method']), {})[d['m']] = d
    rows = ''
    for k, v in by.items():
        for m in sorted(v):
            d = v[m]; rows += '<tr><td>%s</td><td>%s</td><td>%d²</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>' % (
                html.escape(name(*k[:2])), k[2], m, f3(d.get('rhoE')), f3(d.get('rhoM')), f3(d.get('rho_id')), f3(d.get('rho_sp')))
    body += '<div class="scroll"><table><thead><tr><th>problem</th><th>method</th><th>n</th><th>ρ shipped</th><th>ρ matched</th><th>ρ ours ideal</th><th>ρ ours truncated</th></tr></thead><tbody>' + rows + '</tbody></table></div>'
S.append(('tgscal', 'Two-level size study: spectral radius against n', status('tgscal', len(Z), 15), body))

# ---------------------------------------------------------------- 5. scaling 32^2 .. 256^2
C = {(key(d), d['m']): d for d in L('results_'+PFX+'_scaling.jsonl') if 'err' not in d.get('tw', {})}; body = ''
if C:
    rows = ''; fits = []
    for k, tag in TAG.items():
        ms = sorted(m for (kk, m) in C if kk == k)
        for m in ms:
            t, b = C[(k, m)]['tw'], C[(k, m)]['M']
            rows += '<tr><td>%s</td><td>%s</td><td>%d²</td><td>%s</td><td>%.1f</td><td>%.0f</td><td>%.2f</td><td>%.3f</td><td>%s</td><td>%.0f</td></tr>' % (
                html.escape(name(*k[:2])), k[2], m, cyc(t), t['W'], wk(t), t['oc'], t['setup'] / m / m * 1e3, cyc(b), wk(b))
        if ms == [32, 64, 128, 256]:
            n = np.array(ms, float) ** 2; T_ = [C[(k, m)]['tw'] for m in ms]; ft = lambda y: np.polyfit(np.log(n), np.log(y), 1)[0]
            fits.append('<tr><td>%s</td><td>%s</td><td>%d → %d</td><td>%.2f</td><td>%.2f</td><td>%.2f</td></tr>' % (html.escape(name(*k[:2])), k[2], its(T_[0]), its(T_[-1]),
                        ft([wk(s) for s in T_]), ft([s['oc'] for s in T_]), ft([s['setup'] for s in T_])))
    if fits: body += '<h3>Growth exponents (power of n), 32² → 256²</h3><div class="scroll"><table><thead><tr><th>problem</th><th>method</th><th>cycles</th><th>work</th><th>op. complexity</th><th>setup</th></tr></thead><tbody>' + ''.join(fits) + '</tbody></table></div>'
    body += '<details><summary>All sizes</summary><div class="scroll"><table><thead><tr><th>problem</th><th>method</th><th>n</th><th>cycles</th><th>WU/cycle</th><th>WU to 10⁻⁸</th><th>op. compl.</th><th>setup/n [ms]</th><th>cyc matched</th><th>WU matched</th></tr></thead><tbody>' + rows + '</tbody></table></div></details>'
S.append(('scal', 'Multilevel scaling, ten problems, n = 32² … 256²', status('scal', len(C), 40), body))

# ---------------------------------------------------------------- 6. histories at 256^2
H = []; body = ''
for f in sorted(glob.glob('latex/data/hist_*.dat')):
    head = open(f).readline()
    if "T'_f^2" not in head: continue
    import numpy as _n
    D = _n.genfromtxt(f, skip_header=1, names=True)
    def reach(w, e, tol):
        ok = _n.where(_n.isfinite(e) & (e <= tol))[0]; return w[ok[0]] if len(ok) else None
    def at(w, e, W):
        ok = _n.isfinite(w) & (w <= W); return e[ok][-1] if ok.any() else None
    tag = os.path.basename(f)[5:-4]
    H.append('<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>' % (tag, ('%.0f' % reach(D['wtw'], D['etw'], 1e-8)) if reach(D['wtw'], D['etw'], 1e-8) else '—',
             ('%.0f' % reach(D['wtw'], D['etw'], 1e-10)) if reach(D['wtw'], D['etw'], 1e-10) else '—', '%.1e' % at(D['wB'], D['eB'], 1000), '%.1e' % at(D['wE'], D['eE'], 1000)))
if H: body = '<div class="scroll"><table><thead><tr><th>problem</th><th>ours: WU to 10⁻⁸</th><th>ours: WU to 10⁻¹⁰</th><th>matched: error at 1000 WU</th><th>shipped: error at 1000 WU</th></tr></thead><tbody>' + ''.join(H) + '</tbody></table></div>'
S.append(('hist', 'Error against work, six problems, n = 256²', status('hist', len(H), 6), body))

# ---------------------------------------------------------------- page
ndone = sum(done(s) for s, *_ in S)
now = datetime.datetime.now().strftime('%H:%M')
nav = ''.join('<a href="#%s">%s %s</a>' % (s, '●' if done(s) else '○', s) for s, *_ in S)
secs = ''.join('<section id="%s" class="band"><div class="hd"><h2>%s</h2>%s</div>%s</section>' % (s, html.escape(t), stt, b or '<p class="note">No results yet.</p>') for s, t, stt, b in S)
if os.path.exists('latex/data/run_numbers.tex'):
    tx = open('latex/data/run_numbers.tex').read()
    secs += ('<section id="tex" class="band"><div class="hd"><h2>LaTeX number macros (latex/data/run_numbers.tex)</h2></div>'
             '<p class="note">Input by sec_rbamg.tex; write e.g. <code>\\rbRatesMedT</code> in the text. Steps not finished print a bold TBD. '
             'The data files of the tables and figures (rates.dat, ladder_table.tex, stg_table.tex, tg_*.dat, scal_*.dat, scal_fit.tex, hist_*.dat) are '
             'regenerated by live_latex.sh as each step finishes, and sec_rbamg_standalone.pdf is rebuilt.</p>'
             '<details open><summary>run_numbers.tex</summary><pre>' + html.escape(tx) + '</pre></details></section>')
page = '''<title>@TITLE@</title>
<meta name="claude:search" content="Live results page for a rerun of the numerical experiments of an algebraic multigrid paper section. Shows, step by step as computations finish, convergence factors, work units, two-level spectral radii and scaling exponents in tables, with LaTeX snippets to paste. Plain report layout with status markers per step.">
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@100..125,400..800&display=swap" rel="stylesheet">
<style>
/* VOICE work report, read while writing a paper
   IDEA a lab notebook page filled in as runs finish
   PICTURE the status strip of steps and the key-figure row of the first finished step
   COLOUR white ground, black ink, signal red for running, one grey
   TYPE Archivo wide 800 for heads + Archivo text
   LAYOUT title and status strip across the top, sections stacked full width */
:root{color-scheme:light dark;--bg:light-dark(#fff,#0e0e0e);--ink:light-dark(#111,#eee);--mut:light-dark(#666,#9a9a9a);--rule:light-dark(#ddd,#333);--red:#e4002b;--ok:light-dark(#1f7a3a,#5cc77d)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{background:var(--bg);color:var(--ink);font:16px/1.55 Archivo,system-ui,sans-serif;overflow-x:clip;margin:0}
.band{padding-block:clamp(20px,3vw,40px);padding-left:max(5vw,16px,env(safe-area-inset-left,0px));padding-right:max(5vw,16px,env(safe-area-inset-right,0px));max-width:1240px}
header{border-top:6px solid var(--ink)}
h1{font-size:clamp(32px,5vw,48px);line-height:1.05;letter-spacing:-.02em;font-weight:800;font-stretch:112%;margin:0 0 8px}
h2{font-size:22px;line-height:1.2;margin:0;font-weight:750;font-stretch:108%}
h3{font-size:17px;margin:18px 0 6px}
.sub{color:var(--mut);margin:0 0 14px}
nav{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:15px}
nav a{color:var(--ink);text-decoration:none;border-bottom:1px solid var(--rule)}
section{border-top:1px solid var(--rule)}
.hd{display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:8px 16px;margin-bottom:12px}
.st{font-size:14px;padding:2px 10px;border:1px solid currentColor;white-space:nowrap}
.st.ok{color:var(--ok)}.st.run{color:var(--red)}.st.q{color:var(--mut)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(9em,1fr));gap:12px 20px;margin:6px 0 14px}
.kpis div{border-top:2px solid var(--ink);padding-top:6px}
.kpis b{display:block;font-size:30px;font-weight:800;font-variant-numeric:tabular-nums;line-height:1.1}
.kpis span{font-size:14px;color:var(--mut)}
.facts{margin:0 0 12px;padding-left:1.1em}.facts li{margin:2px 0}
.note{color:var(--mut);font-size:14px;margin:6px 0}
.scroll{overflow-x:auto}
table{border-collapse:collapse;font-size:14px;width:100%}
th{text-align:left;font-weight:600;border-bottom:2px solid var(--ink);padding:6px 8px;white-space:nowrap}
td{border-bottom:1px solid var(--rule);padding:5px 8px;font-variant-numeric:tabular-nums}
td:nth-child(n+3){white-space:nowrap}
pre{overflow-x:auto;background:light-dark(#f4f4f4,#1a1a1a);padding:10px;font-size:13px;line-height:1.45}
summary{cursor:pointer;font-size:15px;margin:8px 0}
@media(max-width:600px){table{font-size:13px}th,td{padding:5px 4px}}
</style>
<header class="band"><h1>@TITLE@</h1>
<p class="sub">Ours: T_b T_f C T′_f² (AIR: C T′_f) · matched pyamg: T_b T_f C T_f² (AIR: pyamg default) · @ND@ of @NS@ steps done · updated @NOW@ UTC</p>
<nav>@NAV@</nav></header>
@SECS@
'''.replace('@ND@', str(ndone)).replace('@NS@', str(len(S))).replace('@NOW@', now).replace('@NAV@', nav).replace('@SECS@', secs)
os.makedirs('live', exist_ok=True); open(OUT, 'w').write(page.replace('@TITLE@', TITLE)); print('written', ndone, 'of', len(S), 'steps done')
