# sec_rbamg rewrite with the T' C T configuration (overnight, Dec 13-14)

Decisions from the user:
- Ours: T' (one forward line-block CR sweep on A_Q) -> flowed coarse correction -> T (one forward line-block GS sweep on A;
  AIR: fc_jacobi). Baseline: pyamg's own hierarchy with T before and after (AIR: pyamg default). Coarse filter: 'path'.
- Space-time (F6) and graph (F7) families get a SEPARATE section, written once the new numbers are in
  (two-level: tg_tpt ladder, results_tpt_tg_m64.jsonl; multilevel: ml_tpt_run.py stg -> results_tpt_stg_m128.jsonl).
  Main two-level counts then use F1-F5 (2D) and F8-F9 (3D); the problem table gets the 3D and the missing transport rows.
- Truncation rules and the 'path' filter are the method's own (only the column drop test matches pyamg's filter_matrix_columns);
  say so in the text.
