"""LaTeX table of subset_search_m16.json for propagator_from_complete.tex (writes latex/data/subset_table.tex)."""
import json, re, math
d = json.load(open('subset_search_m16.json'))
def fmt(r):
    if not math.isfinite(r) or r > 99: return r"$\infty$"
    if r >= 0.01: return f"{r:.3f}"
    m, e = f"{r:.1e}".split("e"); return f"${m}\\cdot10^{{{int(e)}}}$"
def sets(lbl):
    ms = [x[1:] for x in re.findall(r"m\d+", lbl)]; cs = [x[1:] for x in re.findall(r"c\d+", lbl)]
    if not ms and not cs: return r"\varnothing"
    s = []
    if ms: s.append("m=" + ",".join(ms))
    if cs: s.append("j=" + ",".join(cs))
    return ";\\,".join(s)
short = {'aniso eps=1e-2 th=pi/8': r'rotated anisotropy, $\varepsilon=10^{-2}$, $\theta=\pi/8$',
         'aniso eps=1e-2 th=0': r'grid-aligned anisotropy, $\varepsilon=10^{-2}$',
         'jump checker 1e4': r'checkerboard coefficient, contrast $10^4$',
         'convdiff recirc 1e-2': r'recirculating convection--diffusion, $\varepsilon=10^{-2}$',
         'convdiff const 1e-2': r'constant-wind convection--diffusion, $\varepsilon=10^{-2}$'}
L = [r"\begin{tabular}{@{}ccccccl@{}}\toprule",
     r"cost & first powers & all terms & best & twin, $B+k$ sweeps & extra sweeps & best retained terms\\\midrule"]
for name, v in d.items():
    L.append(r"\multicolumn{7}{@{}l}{\emph{" + short[name] + r"}; Markovian $\rho=" + f"{v['markov']:.3f}" + r"$}\\")
    for r in v['rows']:
        if r['best'] < r['same'] * (1 - 1e-6):
            st = f"$I$: ${sets(r['best_I'])}$; $C$: ${sets(r['best_C'])}$"
        else:
            st = f"${sets(r['same_set'])}$"
        L.append(f"{r['B']} & {fmt(r['first'])} & {fmt(r['all'])} & {fmt(r['best'])} & {fmt(r['twin_equal_total'])} & {fmt(r['markov_extra_sweeps'])} & {st}\\\\")
    L.append(r"\addlinespace[2pt]")
L[-1] = r"\bottomrule\end{tabular}"
open('latex/data/subset_table.tex', 'w').write("\n".join(L) + "\n")
