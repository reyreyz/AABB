#!/bin/bash
# continuation of run_theory_all.sh, fastest steps first: (ladder finishing) -> stg -> tgscal -> scal -> hist.
cd "$(dirname "$0")"
export RBCYCLE=tpt RBFMODE=path RBTPT=theory RBAIRPOST=none RBPFX=thy OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
while pgrep -f "tg_tpt.py ladder" >/dev/null; do sleep 10; done; [ -f logs_thy/ladder.done ] || echo DONE > logs_thy/ladder.done
step() {
  [ -f logs_thy/$1.done ] && return
  for p in $(seq 0 $(($3 - 1))); do $2 $p $3 > logs_thy/$1.$p.log 2>&1 & done; wait; echo DONE > logs_thy/$1.done
}
step stg    "python3 ml_tpt_run.py stg" 4
step tgscal "python3 tg_tpt.py scal" 4
step scal   "python3 ml_tpt_run.py scal" 4
step hist   "python3 ml_tpt_run.py hist" 3
echo DONE > logs_thy/all.done
