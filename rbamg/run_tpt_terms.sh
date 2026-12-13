#!/bin/bash
# overnight, after run_tpt_stg.sh: V-cycle expansion-term studies with the T' C T cycle (block a: T'^a C T)
cd "$(dirname "$0")"
export RBCYCLE=tpt RBFMODE=path OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
until [ -f logs_tpt/stg.done ]; do sleep 30; done
for p in 0 1 2 3; do python3 ml_terms_run.py results_mlterms_tpt_m128.jsonl 128 $p 4 > logs_tpt/mlterms.$p.log 2>&1 & done; wait
for p in 0 1 2 3; do python3 why_terms_flowed.py results_why_flowed_tpt_m32.jsonl $p 4 > logs_tpt/why.$p.log 2>&1 & done; wait
echo DONE > logs_tpt/terms.done
