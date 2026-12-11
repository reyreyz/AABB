"""LaTeX table of subset_search_m16.json for propagator_from_complete.tex (writes latex/data/subset_table.tex)."""
import json, re
d = json.load(open('subset_search_m16.json'))
def fmt(r): return r"$\infty$" if r == float('inf') or r > 99 else (f"{r:.3f}" if r >= 1e-3 else f"{r:.0e}".replace("e-0", r"\cdot10^{-") + "}" if False else f"{r:.1e}")
def sets(lbl):
    ms = [x[1:] for x in re.findall(r"m\d+", lbl)]; cs = [x[1:] for x in re.findall(r"c\d+", lbl)]
    s = []
    if ms: s.append("m\\," + ",".join(ms))
    if cs: s.append("j\\," + ",".join(cs))
    return "$" + ("\\ ".join(s) if s else "\\varnothing") + "$"
short = {'aniso eps=1e-2 th=pi/8': r'anisotropic, $\varepsilon=10^{-2}$, $\theta=\pi/8$', 'aniso eps=1e-2 th=0': r'anisotropic, $\varepsilon=10^{-2}$, $\theta=0$',
         'jump checker 1e4': r'checkerboard, contrast $10^4$', 'convdiff recirc 1e-2': r'recirculating flow, $\varepsilon=10^{-2}$',
         'convdiff const 1e-2': r'constant wind, $\varepsilon=10^{-2}$'}
L = [r"\begin{tabular}{@{}rccccll@{}}\toprule",
     r"cost & first powers & all terms & extra sweeps & best (same) & retained, same & retained, separate (I / C)\\\midrule"]
for name, v in d.items():
    L.append(r"\multicolumn{7}{@{}l}{\emph{" + short.get(name, name) + r"}, Markovian $\rho=" + f"{v['markov']:.3f}" + r"$}\\")
    for r in v['rows']:
        sep = "" if (r['best_I'] == r['same_set'] and r['best_C'] == r['same_set']) else f"{fmt(r['best'])}: {sets(r['best_I'])} / {sets(r['best_C'])}"
        L.append(f"{r['B']} & {fmt(r['first'])} & {fmt(r['all'])} & {fmt(r['markov_extra_sweeps'])} & {fmt(r['same'])} & {sets(r['same_set'])} & {sep}\\\\")
    L.append(r"\addlinespace")
L[-1] = r"\bottomrule\end{tabular}"
open('latex/data/subset_table.tex', 'w').write("\n".join(L) + "\n")
print("\n".join(L))
