#!/bin/bash
# full rerun of sec_rbamg with the theory-consistent pre-smoothing: T_b T_f C T'_f^2 (RS, RSd, SA, UA, PW), C T'_f (AIR);
# matched pyamg T_b T_f C T_f^2 (AIR: pyamg default). Results results_thy_*.jsonl, logs logs_thy/. Steps resume.
cd "$(dirname "$0")"
export RBCYCLE=tpt RBFMODE=path RBTPT=theory RBAIRPOST=none RBPFX=thy OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs_thy
step() {  # name, command prefix, nparts
  [ -f logs_thy/$1.done ] && return
  for p in $(seq 0 $(($3 - 1))); do $2 $p $3 > logs_thy/$1.$p.log 2>&1 & done; wait; echo DONE > logs_thy/$1.done
}
step rates  "python3 ml_tpt_run.py rates" 4
step ladder "python3 tg_tpt.py ladder" 4
step scal   "python3 ml_tpt_run.py scal" 4
step tgscal "python3 tg_tpt.py scal" 4
step stg    "python3 ml_tpt_run.py stg" 4
step hist   "python3 ml_tpt_run.py hist" 3
echo DONE > logs_thy/all.done
