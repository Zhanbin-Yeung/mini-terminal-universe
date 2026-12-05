## Serving checks (computed before any contrast)

| round | matched requests | median output tok per LLM-second | median request s |
|---|---|---|---|
| c2 | 9926 | 44.36 | 7.60 |
| c2r | 11176 | 45.75 | 7.08 |

c2 vs c2r: Ratios c2/c2r: tok/s 0.970, duration 1.073; tolerance +-5%: OUTSIDE; every contrast is also reported with c2r's budget shortened to 873 s.

| round | matched requests | median output tok per LLM-second | median request s |
|---|---|---|---|
| c2 | 9926 | 44.36 | 7.60 |
| e1 | 10428 | 39.57 | 7.81 |

c2 vs e1: Ratios c2/e1: tok/s 1.121, duration 0.972; tolerance +-5%: OUTSIDE; every contrast is also reported with c2's budget shortened to 803 s.

| round | matched requests | median output tok per LLM-second | median request s |
|---|---|---|---|
| c2r | 11176 | 45.75 | 7.08 |
| e1 | 10428 | 39.57 | 7.81 |

c2r vs e1: Ratios c2r/e1: tok/s 1.156, duration 0.906; tolerance +-5%: OUTSIDE; every contrast is also reported with c2r's budget shortened to 778 s.

