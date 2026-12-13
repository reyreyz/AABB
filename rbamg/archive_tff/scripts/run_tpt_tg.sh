#!/bin/bash
# overnight, after run_tpt_numerics.sh: two-level runs of sec_rbamg with the T' C T cycle (tg_tpt.py)
cd "$(dirname "$0")"
export RBCYCLE=tpt RBFMODE=path OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
until [ -f logs_tpt/numerics.done ]; do sleep 30; done
for job in scal ladder; do
  for p in 0 1 2 3; do python3 tg_tpt.py $job $p 4 > logs_tpt/tg_$job.$p.log 2>&1 & done; wait
done
echo DONE > logs_tpt/tg.done
