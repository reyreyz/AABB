#!/bin/bash
# overnight rerun of sec_rbamg: T_b C T'_f (RS, RSd, SA, UA, PW), C T'_f (AIR); matched pyamg T_f C T_b (AIR: pyamg default). Steps resume.
cd "$(dirname "$0")"
export RBCYCLE=tpt RBFMODE=path RBTPT=fb RBAIRPOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs_tpt
step() {  # name, command prefix, nparts
  [ -f logs_tpt/$1.done ] && return
  for p in $(seq 0 $(($3 - 1))); do $2 $p $3 > logs_tpt/$1.$p.log 2>&1 & done; wait; echo DONE > logs_tpt/$1.done
}
step rates "python3 ml_tpt_run.py rates" 4
step scal  "python3 ml_tpt_run.py scal" 4
step hist  "python3 ml_tpt_run.py hist" 3
step tgscal "python3 tg_tpt.py scal" 4
step ladder "python3 tg_tpt.py ladder" 4
step stg   "python3 ml_tpt_run.py stg" 4
step mlterms "python3 ml_terms_run.py results_mlterms_tpt_m128.jsonl 128" 4
step why   "python3 why_terms_flowed.py results_why_flowed_tpt_m32.jsonl" 4
echo DONE > logs_tpt/all.done
