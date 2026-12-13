#!/bin/bash
# overnight: multilevel numerics of sec_rbamg with the T' C T cycle (see ml_tpt_run.py)
cd "$(dirname "$0")"
export RBCYCLE=tpt RBFMODE=path OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs_tpt
for job in rates scal; do
  for p in 0 1 2 3; do python3 ml_tpt_run.py $job $p 4 > logs_tpt/$job.$p.log 2>&1 & done; wait
done
for p in 0 1 2; do python3 ml_tpt_run.py hist $p 3 > logs_tpt/hist.$p.log 2>&1 & done; wait
echo DONE > logs_tpt/numerics.done
