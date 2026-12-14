#!/bin/bash
# Exact-pairing rerun of sec_rbamg (RBPAIR=ff): ours T_b T_f C T'_f^2 against matched T_b T_f C T_f^2 with the SAME T on A
# (line GS ordered F first, F-lines = lines of A_Q, so Qbar T_f Q = Qbar T'_f Q).  AIR: ours C T'_f, pyamg default.  Fastest steps first.
cd "$(dirname "$0")"
export RBCYCLE=tpt RBFMODE=path RBTPT=theory RBAIRPOST=none RBPAIR=ff RBPFX=pair OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs_pair
step() {  # name, command prefix, nparts
  [ -f logs_pair/$1.done ] && return
  for p in $(seq 0 $(($3 - 1))); do $2 $p $3 > logs_pair/$1.$p.log 2>&1 & done; wait; echo DONE > logs_pair/$1.done
}
step rates  "python3 ml_tpt_run.py rates" 4
step ladder "python3 tg_tpt.py ladder" 4
step stg    "python3 ml_tpt_run.py stg" 4
step tgscal "python3 tg_tpt.py scal" 4
step scal   "python3 ml_tpt_run.py scal" 4
step hist   "python3 ml_tpt_run.py hist" 3
echo DONE > logs_pair/all.done
