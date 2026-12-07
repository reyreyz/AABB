Result figures for Examples 1-3 in pgfplots (native LaTeX, no imported graphics).
Preamble:  \usepackage{pgfplots} \pgfplotsset{compat=1.18} \usepgfplotslibrary{groupplots} \usetikzlibrary{calc}
Body:      \input{pgfplots/ex1_styles}   (once; data path defaults to pgfplots/data, override with \newcommand{\exonedata}{...})
           then \input{pgfplots/ex1_scaling}, \input{pgfplots/ex1_errwork_main}, \input{pgfplots/ex1_errwork_further},
           \input{pgfplots/ex2_errwork}, \input{pgfplots/ex3_errwork}, \input{pgfplots/ex23_scaling}
           inside figure environments.  ex1_figures_demo.tex shows all six with captions (compile in this folder).
data/      ew_<problem>_<method>.dat  (W = cumulative work units, E = ||e^(k)||_2 / ||e^(0)||_2 after each cycle; e^(k) = x* - x^(k), x^(0) = 0)
           sc_<problem>_<method>.dat  (n, WU = total work to residual 1e-10, WUcyc = work per V-cycle)

Twins of PyAMG solvers (scaling study; data from twin_amg_scaling.py -> twin_amg_plotdata.py):
Body:      \input{pgfplots/ex1_styles}\input{pgfplots/twin_styles}   (data path \twindata, default pgfplots/data)
           then \input{pgfplots/twin_scaling_work}, \input{pgfplots/twin_scaling_summary}, \input{pgfplots/twin_twogrid_norms}
           twin_figures_demo.tex shows all three with captions; cropped PDFs in pdf/twin_*.pdf
data/      tw_<case>_<variant>.dat      (n, WU total work to residual 1e-10, cyc, WUcyc, oc operator complexity,
                                         gain = WU(base)/WU(variant), gainlb = lower bound when the base hit the 600-cycle cap, fac)
           tw_<case>_<variant>_cap.dat / _div.dat   (marker positions for runs stopped by the cap / diverged)
           tg_<case>.dat                (j, ||E^j||_2^{1/j} of the two-grid base and twin, n = 961)
           cases: anisoRS, anisoAIR, aniso2AIR, alignAIR, poisAIR, pois3AIR;  variants: base, tw, twS (sparser P'),
           twPp (R' = P'^T), Ponly (P' with the base smoother)
