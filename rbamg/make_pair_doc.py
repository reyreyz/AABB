"""latex/sec_rbamg_pair_standalone.tex: results-only document of the exact-pairing rerun (RBPAIR=ff, results_pair_*).
Only new values: each table/figure of sec_rbamg.tex is copied with its data read from latex/data_pair/ (written by the summary scripts
with RBPFX=pair) and shown only once its step is done; otherwise a 'pending' note.  Prose and captions of sec_rbamg.tex (old numbers) are
not copied; the captions here only say what is plotted.  Ends with the number macros (data_pair/run_numbers.tex) and their values."""
import os, re
S = open('latex/sec_rbamg.tex').read(); DONE = lambda s: os.path.exists('logs_pair/%s.done' % s)
def env(label):
    i = S.index(r'\label{%s}' % label); b = max(S.rfind(r'\begin{figure}', 0, i), S.rfind(r'\begin{table}', 0, i))
    kind = 'figure' if S.startswith(r'\begin{figure}', b) else 'table'; e = S.index(r'\end{%s}' % kind, i) + len(r'\end{%s}' % kind)
    x = S[b:e]; c = x.index(r'\caption{'); d = c + len(r'\caption{'); depth = 1
    while depth: depth += {'{': 1, '}': -1}.get(x[d], 0); d += 1
    return kind, x[:c], x[d:]
CAP = {
 'fig:rb:rates': ('rates', r"V-cycle, 24 promoted pairs, $n=128^2$. Ours: $T_bT_f\,C\,T_f'^2$ (AIR: $C\,T'_f$); matched: $T_bT_f\,C\,T_f^2$ with the same $T$ (AIR: \textsc{pyamg} default). (a) convergence factor, (b) work units to $10^{-8}$, ours against matched."),
 'tab:rb:ladder': ('ladder', r"Two-level ladder, exact coarse solve. ``Hard'': factor of \textsc{pyamg} as shipped $\ge0.2$. Rows 3--5: ideal transfers, twin sweeps only (independent of the pairing; same runs as before). Last two rows: the cycle $T_bT_f\,C\,T_f'^2$ with ideal and truncated transfers."),
 'tab:rb:stg': ('stg', r"Space-time and graph problems. V-cycle at $n=128^2$ (cycles and WU to $10^{-8}$; ours, matched with the same $T$, as shipped) and two-level factor at $n=64^2$."),
 'fig:rb:tg': ('tgscal', r"Two-level size study: factor, cycles and work to $10^{-8}$ against $n$; solid ours $T_bT_f\,C\,T_f'^2$ (truncated), dashed matched $T_bT_f\,C\,T_f^2$ (same $T$)."),
 'fig:rb:scaling': ('scal', r"Multilevel scaling, ten problems, $n=32^2,\dots,256^2$: (a) cycles, (b) work units to $10^{-8}$, (c) operator complexity, (d) setup time per unknown."),
 'fig:rb:hist': ('hist', r"Relative error against work units, $n=256^2$: ours $T_bT_f\,C\,T_f'^2$; matched $T_bT_f\,C\,T_f^2$ with the same $T$; \textsc{pyamg} as shipped."),
}
out = [r'''\documentclass[10pt]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage{amsmath,amssymb,booktabs,array,float,caption,lmodern,xcolor,longtable}
\usepackage[T1]{fontenc}
\usepackage{tikz}\usetikzlibrary{arrows.meta}
\usepackage{pgfplots}\usepgfplotslibrary{groupplots}\pgfplotsset{compat=1.17}
\usepackage[hidelinks]{hyperref}
\captionsetup{font=small,labelfont=bf}
\begin{document}''']
pre = S[:S.index(r'\section{')]; pre = pre.replace('data/scal_fit.tex', 'data_pair/scal_fit.tex')
if not DONE('scal'): pre = pre.replace(r'\input{data_pair/scal_fit.tex}', '')
out.append(pre)
nd = sum(DONE(s) for s in ('rates', 'ladder', 'stg', 'tgscal', 'scal', 'hist'))
out.append(r'''\section*{Exact-pairing rerun of the experiments of \S\,rbamg: results only}
Ours $T_bT_f\,C\,T_f'^2$, matched \textsc{pyamg} $T_bT_f\,C\,T_f^2$, with the same sweep $T$ on $A$: line-block Gauss--Seidel ordered
$\mathcal F$ first, whose $\mathcal F$-lines are the lines of $A_Q=Q^{\top}AQ$, so that $\bar QT_fQ=\bar QT'_fQ=I-L_Q^{-1}A_Q$.
AIR: ours $C\,T'_f$, matched = \textsc{pyamg} default. Every number in this document comes from this run; %d of 6 steps are done, the others are marked pending.
The powers-against-sweeps study (Fig.~rb:budget) is not part of this run: it uses complement sweeps and the flow only, with no sweep on $A$.''' % nd)
for lab, (step, cap) in CAP.items():
    kind, a, b = env(lab)
    ok = DONE(step) and (step != 'stg' or DONE('ladder'))
    a = a.replace(r'\addlegendentry{matched pyamg ($T_f$, $C$, $T_b$)}', r'\addlegendentry{matched pyamg ($T_bT_f\,C\,T_f^2$)}')   # old cycle in a legend
    if ok: out.append((a.replace('{data/', '{data_pair/').replace('data/', 'data_pair/') + r'\caption{%s}\label{%s}' % (cap, lab) + b).replace(r'\begin{%s}[H]' % kind, r'\begin{%s}[H]' % kind))
    else: out.append(r'\paragraph{%s (%s).} \textbf{Pending}: step \texttt{%s} still running or queued.' % (lab.replace('fig:rb:', 'Figure ').replace('tab:rb:', 'Table '), step, step))
out.append(r'\section*{Number macros (\texttt{data\_pair/run\_numbers.tex})}')
if os.path.exists('latex/data_pair/run_numbers.tex'):
    out.append(r'\input{data_pair/run_numbers.tex}' + '\n' + r'\begin{longtable}{@{}ll@{}}\toprule macro & value\\\midrule')
    for l in open('latex/data_pair/run_numbers.tex'):
        m = re.match(r'\\def\\(\w+)\{(.*)\}$', l.strip())
        if m: out.append(r'\texttt{\textbackslash %s} & \csname %s\endcsname\\' % (m.group(1), m.group(1)))
    out.append(r'\bottomrule\end{longtable}')
out.append(r'\end{document}')
open('latex/sec_rbamg_pair_standalone.tex', 'w').write('\n\n'.join(out) + '\n'); print('written,', nd, 'steps done')
