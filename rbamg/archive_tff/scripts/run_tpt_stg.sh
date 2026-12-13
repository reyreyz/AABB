#!/bin/bash
# overnight, after run_tpt_tg.sh: multilevel runs for the separate space-time / graph section (T' C T cycle)
cd "$(dirname "$0")"
export RBCYCLE=tpt RBFMODE=path OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
until [ -f logs_tpt/tg.done ]; do sleep 30; done
for p in 0 1 2 3; do python3 ml_tpt_run.py stg $p 4 > logs_tpt/stg.$p.log 2>&1 & done; wait
echo DONE > logs_tpt/stg.done
