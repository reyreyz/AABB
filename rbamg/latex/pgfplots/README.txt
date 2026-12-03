Example 1 result figures in pgfplots (native LaTeX, no imported graphics).
Preamble:  \usepackage{pgfplots} \pgfplotsset{compat=1.18} \usepgfplotslibrary{groupplots} \usetikzlibrary{calc}
Body:      \input{pgfplots/ex1_styles}   (once; data path defaults to pgfplots/data, override with \newcommand{\exonedata}{...})
           then \input{pgfplots/ex1_scaling}, \input{pgfplots/ex1_errwork_main}, \input{pgfplots/ex1_errwork_further}
           inside figure environments.  ex1_figures_demo.tex shows all three with captions (compile in this folder).
data/      ew_<problem>_<method>.dat  (W = cumulative work units, E = relative error after each cycle)
           sc_<problem>_<method>.dat  (n, WU = total work to residual 1e-10, WUcyc = work per V-cycle)
