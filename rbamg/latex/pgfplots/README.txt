Result figures for Examples 1-3 in pgfplots (native LaTeX, no imported graphics).
Preamble:  \usepackage{pgfplots} \pgfplotsset{compat=1.18} \usepgfplotslibrary{groupplots} \usetikzlibrary{calc}
Body:      \input{pgfplots/ex1_styles}   (once; data path defaults to pgfplots/data, override with \newcommand{\exonedata}{...})
           then \input{pgfplots/ex1_scaling}, \input{pgfplots/ex1_errwork_main}, \input{pgfplots/ex1_errwork_further},
           \input{pgfplots/ex2_errwork}, \input{pgfplots/ex3_errwork}, \input{pgfplots/ex23_scaling}
           inside figure environments.  ex1_figures_demo.tex shows all six with captions (compile in this folder).
data/      ew_<problem>_<method>.dat  (W = cumulative work units, E = ||e^(k)||_2 / ||e^(0)||_2 after each cycle; e^(k) = x* - x^(k), x^(0) = 0)
           sc_<problem>_<method>.dat  (n, WU = total work to residual 1e-10, WUcyc = work per V-cycle)
