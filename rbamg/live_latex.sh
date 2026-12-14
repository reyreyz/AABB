#!/bin/bash
# Live LaTeX for the exact-pairing rerun: data files in latex/data_pair from finished steps, number macros, results-only PDF
# latex/sec_rbamg_pair_standalone.pdf.  latex/data and sec_rbamg_standalone.pdf are not touched.
cd "$(dirname "$0")"; export RBPFX=pair RBDATA=latex/data_pair; D=logs_pair; mkdir -p latex/data_pair
[ -f $D/rates.done ] && python3 rbamg_section_data_tpt.py > $D/latex_rates.log 2>&1
[ -f $D/ladder.done ] && python3 twogrid_ladder_summary_tpt.py > $D/latex_ladder.log 2>&1
[ -f $D/stg.done ] && [ -f $D/ladder.done ] && python3 stg_summary_tpt.py > $D/latex_stg.log 2>&1
[ -f $D/tgscal.done ] && python3 tg_scaling_pgf_tpt.py > $D/latex_tg.log 2>&1
python3 run_numbers.py > $D/latex_numbers.log 2>&1
python3 make_pair_doc.py
cd latex && for i in 1 2; do pdflatex -interaction=nonstopmode -halt-on-error sec_rbamg_pair_standalone.tex > /dev/null 2>&1; done
# paper version of the section in the exact-pairing configuration (sec_rbamg_new.tex reads data_pair/), if it exists
[ -f sec_rbamg_new_standalone.tex ] && for i in 1 2; do pdflatex -interaction=nonstopmode sec_rbamg_new_standalone.tex > /dev/null 2>&1; done
grep -A3 "^!" sec_rbamg_pair_standalone.log | head -8; ls -la sec_rbamg_pair_standalone.pdf | awk '{print $5, $6, $7, $8}'
