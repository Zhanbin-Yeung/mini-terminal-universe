# Decontamination check: re-run (v2) SFT data vs Terminal-Bench 2.1 (2026-11-27)

`nice -n 19 python3 -I analysis/decontam_tb21.py --v2`. The method, TB copy and matcher are unchanged from the v1 check
(`runs/analysis/decontam_tb21/SUMMARY.md`, kept as is).

**Verdict: no task-specific overlap.** All 14 shared spans are generic code or config idioms. No row needs to be removed.

## Method
- TB2.1: the pinned hub revision 6 (`vm/tb21/tb21.lock`), 89 tasks: `instruction.md` and the text files under `tests/` and `solution/`. 7 binary or oversized TB files are skipped, as in v1.
- SFT: every message, terminal observations included, of every row in `o_v2`, `r1_v2`, `r1v_v2`, `r1plus_v2` and `s_nothink_v2` (5,891 rows; file hashes in `per_file.csv`). Also the 331 Single-WS instructions behind the R1+ new-task rows, taken from each trial's task dir under `rerun_cc/resolve/r1plus/datasets/`; none is missing.
- Text is lowercased and split on whitespace into words. Assistant turns are matched both as stored and as decoded JSON strings.
- Positive control: the matcher finds all 89 TB instructions.

## Counts

| file | rows | rows with a shared 13-gram | rows with a shared 14-gram |
|---|---|---|---|
| o_v2 | 1,092 | 4 | 3 |
| r1_v2 | 1,092 | 5 | 4 |
| r1v_v2 | 1,092 | 4 | 2 |
| r1plus_v2 | 1,423 | 6 | 5 |
| s_nothink_v2 | 1,092 | 7 | 1 |
| Single-WS instructions | 331 | 0 | 0 |

- 11 distinct seeds are flagged: 6 in the re-solve files (o, r1, r1v, r1plus) and 5 more in s_nothink_v2 only.
- 10 of 89 TB tasks share a 13-gram (v1: 7), and 5 share a 14-gram (v1: 2).
- TB canary strings found in the SFT data: none. No TB instruction text is shared.

## The 14 spans (13–26 words, each from a single TB task's tests or solution)

| TB task | words | part | what it is |
|---|---|---|---|
| extract-moves-from-video | 26, 19, 15 | tests | textbook Levenshtein distance (the same idiom v1 flagged) |
| circuit-fibsqrt | 21 | tests | iterative Fibonacci |
| polyglot-c-py | 21, 18, 16 | solution | iterative Fibonacci |
| merge-diff-arc-agi-task | 15 | tests | a run of zeros in a JSON grid |
| nginx-request-logging | 15 | solution | stock nginx `try_files` / `error_page 404` block |
| custom-memory-heap-crash | 13 | tests | chunked md5 of a file |
| db-wal-recovery | 13 | tests | `json.load` and a "required fields" check |
| feal-differential-cryptanalysis | 13 | tests | the sentinel entry of a CPython `PyModuleDef` method table |
| portfolio-optimization | 13 | tests | a nested `for i … for j in range(i, n)` loop (also in v1) |
| rstan-to-pystan | 13 | solution | a heredoc that imports json, numpy and pandas |

Against v1: the same kind of overlap and no new kind. Most of the new spans come from O and R1 rows of top-up seeds that v1 did not have (Fibonacci, nginx, the PyModuleDef sentinel).
