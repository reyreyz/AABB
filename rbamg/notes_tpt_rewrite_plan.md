# sec_rbamg rewrite with the T' C T configuration (overnight, Dec 13-14)

Decisions from the user:
- FINAL (Dec 13, 23:38): ours T_b C T'_f for RS, RSd, SA, UA, PW (forward F-sweep before, backward line-block GS on A after);
  AIR: C T'_f (one F-sweep before, nothing after, as in the talk). Baseline: matched pyamg T_f C T_b (AIR: pyamg default).
  Coarse filter: 'path'. Earlier variants archived: archive_tff/ (T'_f C T_f), archive_tfb/ (T'_f C T_b, AIR fc_jacobi).
- Space-time (F6) and graph (F7) families get a SEPARATE section, written once the new numbers are in
  (two-level: tg_tpt ladder, results_tpt_tg_m64.jsonl; multilevel: ml_tpt_run.py stg -> results_tpt_stg_m128.jsonl).
  Main two-level counts then use F1-F5 (2D) and F8-F9 (3D); the problem table gets the 3D and the missing transport rows.
- Truncation rules and the 'path' filter are the method's own (only the column drop test matches pyamg's filter_matrix_columns);
  say so in the text.
