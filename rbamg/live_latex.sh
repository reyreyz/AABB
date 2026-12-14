#!/bin/bash
# Live LaTeX for the exact-pairing rerun: regenerate the data files of sec_rbamg from finished steps, the number macros, and the PDF.
cd "$(dirname "$0")"; export RBPFX=${RBPFX:-pair}; D=logs_$RBPFX
[ -f $D/rates.done ] && python3 rbamg_section_data_tpt.py > logs_$RBPFX/latex_rates.log 2>&1
[ -f $D/ladder.done ] && python3 twogrid_ladder_summary_tpt.py > logs_$RBPFX/latex_ladder.log 2>&1
[ -f $D/stg.done ] && [ -f $D/ladder.done ] && python3 stg_summary_tpt.py > logs_$RBPFX/latex_stg.log 2>&1
[ -f $D/tgscal.done ] && python3 tg_scaling_pgf_tpt.py > logs_$RBPFX/latex_tg.log 2>&1
python3 run_numbers.py > logs_$RBPFX/latex_numbers.log 2>&1
cd latex && for i in 1 2; do pdflatex -interaction=nonstopmode -halt-on-error sec_rbamg_standalone.tex > /dev/null 2>&1; done
grep -c "^!" sec_rbamg_standalone.log | sed 's/^/latex errors: /'; ls -la sec_rbamg_standalone.pdf | awk '{print $5, $6, $7, $8}'
