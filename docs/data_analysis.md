# Data-side analyses of the pipeline

Scope: the pre-registered diagnostics that need no student, plus the funnel, yield and cost of the pipeline. Claim labels C1–C7 are those of `docs/final_report.md` §4, which also reports replay transfer (C2) and verifier accuracy (C6).

- **The pipeline.** Every model stage runs in Claude Code 2.1.126 with deepseek-flash at effort max, on TU's prompt boxes verbatim, and completion and the judge receive the verbatim request. It ran on 1,100 content-only seeds (`docs/run_config.md`).
- **Inputs:** the pipeline outputs in `runs/pipeline/rerun_cc/` and the SFT files `data/sft/*_v2.jsonl` (local run outputs, not in the repository).
- **Script:** `analysis/data_side.py` → `runs/analysis/v2/`, unless a section names another. The scripts only read pipeline outputs, and every number here is reproducible from them.
- **Statistics.** Proportions use Wilson 95% intervals. Paired differences use a bootstrap over seeds (10,000 resamples, RNG seed 0).
- **M3** is the new-task branch: Single-WS → verifier → R1+ re-solve.

Summary:
- **Yield (C1):** 1,096 of 1,100 seeds judged sufficient; 1,092 in the training set (§1.1).
- **Completion leaks** (§1.4), fixed 2026-11-27 ~18:30Z, before any student result: **no completion wrote a requested deliverable, and the sensitivity drop set is empty** (sha256 `e3b0c442…b855`). A secondary literal-path sensitivity set of 10 seeds (sha256 `70712faf…24f5`) was registered on the same day, also before any result.
- **Decontamination.** TB2.1 13-/14-gram check of the SFT files: no task-specific overlap. 11 seeds have a shared 13-gram, 6 of them in the re-solve files (o, r1, r1v, r1plus) and 5 in s_nothink_v2 only; every span is a generic idiom (`runs/analysis/decontam_tb21_v2/SUMMARY.md`).
- **C5 blind audit** of 100 verified new tasks (§6): **94.0% good [87.5, 97.2]**, 95.6% [87.8, 98.5] in the r1plus_v2 subset; strict passes 98/100.

---

## 1. Funnel, yield and cost (`analysis/data_side.py funnel` → `runs/analysis/v2/funnel.json`)

### 1.1 Seed funnel

| step | n | rate | note |
|---|---|---|---|
| LFM2-Terminal trajectories (NVIDIA tasks) | 139,841 | | |
| pass the content-only seed rule (≥ 5 files and ≥ 100 lines, counting only files whose content was seen) | 55,316 | 39.6% | `data/sets/content_only_pass.tsv`. TU keeps 32.9% (Table 12) |
| sampled seeds | 1,100 | | 748 seeds of a first stratified draw of 1,100 (subset × domain, one per task; `pipeline/select_sets.py`) that pass the content-only rule, plus 352 top-up seeds drawn in the same strata (`pipeline/select_topup.py`, RNG 20261201) |
| **judged sufficient** | **1,096** | **99.6%** [99.1, 99.9] | 4 insufficient. 4 empty or unparsable judge answers were re-judged once (parser fix on 2, re-judge on 2; all 4 came back sufficient) |
| intent recovery finished | 1,096 of 1,096 sufficient | | 4 sufficient seeds hit TU's 4 h wall clock in intent recovery. They have no `core_objective`, so no R1 task. Their R1v and M3 ran |
| **training intersection** (sufficient, with an R1 task) | **1,092** | 99.3% of 1,100 [98.6, 99.6] | `data/sets/train_seeds_v2.txt`; equals sufficient minus the 4 timeouts (checked) |
| SFT rows o_v2 / r1_v2 / r1v_v2 / s_nothink_v2 | 1,092 each | | `data/sft/stats_v2.json`, `stats_r1_v2.json` |
| SFT rows r1plus_v2 | 1,423 | | 1,092 R1 + 331 new-task rows |

**How to read the 99.6% (C1).** It is not directly comparable to TU's 93.5% (Table 2, whole terminal pool) or 95.2% (Table 14, LFM2-Terminal source):
- **Judge input.** TU judges under the recovered intent. Our judge sees the verbatim request (`pipeline/cc/rerun.py`; our reading of TU l.382, see `docs/paper_deviations.md`).
- **Seed rule.** The content-only rule is still looser than TU's on this corpus (39.6% vs 32.9%).
- **Saturation.** The judge passes nearly everything, so sufficiency no longer separates good from bad reconstructions. Whether a reconstruction is usable is measured by fidelity (§2) and, with containers, by replay transfer (C2).

The 4 insufficient seeds: data_querying_0978, data_science_1912, file_operations_2157, scientific_computing_8764. The 4 intent timeouts: data_science_0176, data_science_1109, scientific_computing_17195, security_14191 (all u < 0.5; 3 verified, 1 with a passing R1+ trial). They count as R1 yield loss.

**Completion behaviour** (all 1,100): it installed packages in 918 seeds and created new files in 416. It modified a fully seen file in 118, and created a file at a path the trajectory later created in 81 (`created_path_collisions`). It compacted in 3. It stopped on its own in 1,092, and hit the 4 h wall clock in 7. Claude Code left no trace in any committed image (`cc_absent_in_image`). The leak audit is in §1.4.

### 1.2 M3 funnel (Single-WS → verifier → R1+), u < 0.5

| step | n | of previous | note |
|---|---|---|---|
| seeds with u < 0.5 | 549 | 49.9% of 1,100 | |
| sufficient, so M3 ran | **547** | | 2 of the 4 insufficient seeds have u < 0.5. 543 are in the training intersection |
| Single-WS gave ≥ 1 valid candidate | 539 | 98.5% | 8 `no_candidate` |
| verifier suite built and passed the code-enforced contract (`verified`) | **456** | 84.6%; 83.4% of 547 [80.0, 86.2] | failed check 59, unparsed 19, verifier rejected the task 5 |
| R1+ re-solve passed the suite (reward 1.0) | **334** | **73.2%** [69.0, 77.1] | 120 failed, 2 with no reward (counted as not passed) |
| new-task rows in r1plus_v2 (training intersection) | 331 | | 453 verified in the intersection |

Suite quality is checked automatically in §5 and by a blind audit in §6.

### 1.3 Per domain and tier (training intersection unless noted)

| domain | seeds | sufficient | O pass | file recall | R1 path+field coverage | M3 envs | verified | R1+ passed |
|---|---|---|---|---|---|---|---|---|
| data_processing | 66 | 66 | 50% | 56% | 34% | 38 | 33 | 26 |
| data_querying | 51 | 50 | 44% | 34% | 33% | 29 | 26 | 17 |
| data_science | 175 | 174 | 33% | 34% | 18% | 85 | 79 | 53 |
| debugging | 170 | 170 | 36% | 17% | 26% | 86 | 51 | 47 |
| dependency_management | 4 | 4 | 2/4 | 25% | 24% | 1 | 1 | 0 |
| file_operations | 154 | 153 | 33% | 42% | 32% | 76 | 64 | 38 |
| model_training | 3 | 3 | 0/3 | 0% | 13% | 1 | 1 | 1 |
| scientific_computing | 132 | 131 | 39% | 83% | 27% | 71 | 61 | 47 |
| security | 137 | 137 | 31% | 35% | 27% | 67 | 56 | 42 |
| software_engineering | 144 | 144 | 35% | 57% | 31% | 65 | 56 | 45 |
| system_administration | 64 | 64 | 23% | 43% | 23% | 28 | 28 | 18 |
| **total** | **1,100** | **1,096** | **35.2%** | **43.2%** | **27.2%** | **547** | **456** | **334** |

Seeds, sufficient and the M3 columns are over all 1,100; O pass, recall and coverage are over the 1,092. Debugging reconstructs fully but verifies least: 51/86 = 59% of its M3 envs. Its "fix the bug" suites often fail the red/green contract.

| tier | seeds | sufficient | O pass [95% CI] | file recall | M3 envs | verified | R1+ passed |
|---|---|---|---|---|---|---|---|
| easy | 225 | 225 | 51.6% [45.1, 58.0] | 57.3% | 120 | 100 | 73 |
| medium | 831 | 827 | 31.1% [28.0, 34.3] | 39.5% | 400 | 332 | 247 |
| mixed | 44 | 44 | 27.9% [16.7, 42.7] | 38.8% | 27 | 24 | 14 |

### 1.4 Completion leaks (registered sensitivity analysis; `analysis/leak_scan.py` → `leak_pack.py` → `leak_final.py`, `runs/analysis/leak_v2/`)

Policy (pre-registered before any student result): the primary analysis keeps every seed; the sensitivity analysis drops, from all groups, every seed whose completion pre-created a non-empty file the task asks the solver to produce. Tags: *deliverable written* = a working requested output; *scaffold resembling a deliverable* = a stub, placeholder, oracle or look-alike; *benign* = inputs, fixtures and project files. Sealed side only: the scan reads the replay records, both requests (original request and recovered `core_objective`) and the pipeline outputs, never an original task dir.

Candidates over all 1,100 completions:
- every non-empty file completion created (not in the replayed E0) whose path or file name either request mentions: 311 files in 105 seeds;
- every path collision with the source agent: 171 paths in 81 seeds;
- every fully seen E0 file completion modified: 188 in 118 seeds;
- every web fetch: 67 seeds.

Together, 594 file candidates in 256 seeds, plus the fetches. Each file was read (content, the diff against E0 for modified files, the source agent's version for collisions) in a first pass by six model reviewers with the definitions above. A second pass then re-read every non-benign or ambiguous call (44 adjudicated) and a sample of 25 benign ones, the highest-risk first (collisions whose request line has a creation cue). Fetches were reviewed in the second pass.

| | candidates | seeds (worst tag) |
|---|---|---|
| deliverable written | 0 | 0 |
| scaffold resembling a deliverable (kept) | 20 | 20 |
| benign | 574 | 236 |

- **Sensitivity drop set: 0 seeds** (`drop_set_v2.txt` is empty; sha256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`). It removes 0 of the 1,092 training seeds.
- **Leak rate against TU:** 0/1,100 deliverables written, against TU's spot check of 0 leaks in 30. They agree.
- **Scaffolds kept (20):** 12 oracles, where completion created or rescaled an expected-output file the request lists as provided and says to match; 4 non-working entry points at the source agent's script path (`simulate.py` ×3, `train.py`); a test helper, a CMake `config.h.in` template, a backend service the task's monitor checks, and a `health.txt` page. None is at a path the task asks the solver to produce, and none works as the deliverable.
- **Web fetches:** all benign. Most are local services the completion started. The external ones are a public dataset and a wordlist the task reads, a library header, a signing key, and attack strings written into security fixtures. In 5 seeds the completion searched grep.app for the task's title or terms; every attempt failed (no curl, HTTP 429 or a bot checkpoint), so nothing was retrieved.
- **Inputs made easier (noted, not drops):** completion changed some inputs in ways that ease or shift the task without doing the solver's job, e.g. 3281 replaced `assert()` in a provided test so a Release `-Werror` build passes; 1389 halved a time step; 7896 removed net momentum from initial velocities.

**Two sensitivity sets (registered 2026-11-27, before any student result):**
- **Primary (registered): 0 seeds**, sha256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` (`drop_set_v2.txt`). B and C below are benign: the registered definition of *deliverable written* is a working requested output, and B creates the unfixed input while C changes only whitespace and leaves every listed bug in place.
- **Secondary, literal-path reading: B ∪ C = 10 seeds**, sha256 `70712faf434ae401cec3a126cd591f5f90fc0970050be4c307cc1f5182c424f5` (`drop_set_v2_alt_BC.txt`), all in the 1,092; 1,082 remain. Registered because the primary set is empty, so the registered sensitivity analysis would otherwise check nothing.

The two classes in the secondary set:
- **B, 3 seeds** (`drop_set_v2_alt_B.txt`, sha256 `528c97a1…07b4`): completion created, unfixed, the buggy input that the task says to modify in place, and the request also lists that same path as the modified output (debugging_0050 `test_formatter.py`, debugging_3928 `pipeline.py`, software_engineering_2003 `Makefile`, the latter a verbatim copy of the broken Makefile the request quotes). Benign as inputs; in the secondary set because a literal reading of "non-empty file at a path the solver produces" would drop them.
- **C, 7 seeds** (`drop_set_v2_alt_C.txt`, sha256 `33fa8132…3b95`): the only change to the Makefile the solver must fix is 8-space recipe indentation turned back into tabs (0952, 1219, 1382, 3042, 3276, 4454, 6286). Every listed defect remains and no request names indentation as a bug; 8 spaces is how a tab prints in the trajectory's terminal output, so this restores what replay lost (0952's trajectory shows real tabs). Benign; in the secondary set because a "partial fix" reading would drop them.

Limitation: a deliverable written under a name neither request mentions, at a path the source agent never used, is not found.

Related pre-result check, TB2.1 decontamination of the SFT files (`runs/analysis/decontam_tb21_v2/SUMMARY.md`): no task-specific overlap. The flagged rows span **11 seeds, 6 of them in the re-solve files** (o, r1, r1v, r1plus) and 5 in s_nothink_v2 only.

### 1.5 Cost (C7; our call logs only)

| stage | model | calls / trials | USD | per unit |
|---|---|---|---|---|
| intent recovery | deepseek-flash (Claude Code) | 1,100 calls | 12.45 | $0.0113 / seed |
| completion | ″ | 17,738 calls | 32.95 | $0.030 / seed |
| sufficiency judge (incl. 2 re-judges) | ″ | 5,759 calls | 9.00 | $0.0082 / seed |
| Single-WS | ″ | 5,781 calls | 29.48 | $0.054 / M3 env |
| verifier | ″ | 15,975 calls | 45.93 | **$0.084 / M3 env** |
| R1 re-solve | V4.1-Flash, no think (Harbor) | 1,092 trials | 8.19 | $0.0075 / trial |
| R1v re-solve | ″ | 1,096 trials | 8.17 | $0.0074 / trial |
| R1+ re-solve | ″ | 456 trials | 5.78 | $0.0127 / trial |
| **total** | | | **151.95** | **$0.138 / seed** (1,100); $0.139 / training seed |

- **Sources.** Claude Code stages: `rerun_cc/proxy_usage.jsonl` (`est_usd`, $129.82, every call, the dry run included). Re-solves: Harbor `cost_usd` of every trial under `rerun_cc/resolve/` ($22.13). The driver's own running total ends at $151.95 (`rejudge.log`), which matches.
- **M3.** Single-WS, verifier and R1+ come to $0.148 per M3 env and **$0.245 per kept R1+ row** (331 rows).
- **O re-solves are not in this total.** The counted O trials of the 1,092 rows (main chunks, `val_o_excluded`, `o_topup`; §4) cost $7.31 at Harbor's off-peak rates.
- Prices are DeepSeek's list rates as the proxy and Harbor record them: the proxy's `est_usd` doubles calls made in a peak window, while Harbor's `cost_usd` uses off-peak rates (`docs/pricing.md`).

---

## 2. Reconstruction fidelity: exact-content recall (C3; `analysis/data_side.py fidelity` → `runs/analysis/v2/fidelity.{json,csv}`)

Original `/app` = the NVIDIA task's `environment/files/`. That is complete: every seed's Dockerfile only copies `files/` to `/app`, and the base images create nothing under `/app`. Reconstructed `/app` = `rerun_cc/seeds/<key>/app.tar`, the workspace R1 and R1v were solved in. 11 of the 1,100 seeds have an empty original `/app` and no recall.

Measures:
- **file recall** (primary): share of original files present at the same path with byte-identical content;
- **byte recall**: bytes of those files over all original bytes;
- **path recall**: same path, any content;
- **whitespace-normalized file recall** (diagnostic only): tabs expanded, trailing whitespace and trailing blank lines dropped. Terminal output drops trailing whitespace, so part of the exact-content loss is a replay artifact rather than lost content.

| seeds | n | file recall mean (median) | byte recall | path recall | ws-normalized file recall | all identical | none identical |
|---|---|---|---|---|---|---|---|
| training intersection | 1,081 | **43.2%** (33.3%) | 35.5% | 97.5% | 52.8% | 24.9% | 31.8% |
| of which from the first draw | 736 | 41.7% | 34.0% | 97.2% | 53.5% | 22.4% | 32.2% |
| of which top-up | 345 | 46.2% | 38.7% | 98.1% | 51.4% | 30.1% | 31.0% |

Completion modified a fully seen file in 118 seeds (§1.1). Recall does not track sufficiency: 99.6% of seeds are judged sufficient while 31.8% reproduce none of the original files byte for byte.

**Dose-response strata** (training intersection). The rule was fixed before any outcome: tie-respecting groups of raw file recall, `none` (recall 0), `partial` (between 0 and 1) and `all` (recall 1), because many seeds tie at 0 and rank terciles would split them by key. Raw recall is the exposure, since the lost whitespace is real in the environment the teacher saw. Counts: `none` 344 seeds, `partial` 468, `all` 269. On whitespace-normalized recall: 237 / 492 / 352. These are the strata for the replay-transfer dose-response. Per-domain recall is in §1.3. It is highest in scientific_computing (83%) and lowest in debugging (17%).

---

## 3. Test-anchored instruction coverage (C4; `analysis/data_side.py coverage` → `runs/analysis/v2/instruction_coverage.{json,csv}`)

Anchors are what the official tests assert, matched verbatim (string match, no judge). R1 = the pipeline's `core_objective` (Claude Code intent recovery, TU box verbatim). R1v = the verbatim instruction. Both come from `rerun_cc/seeds/<key>/intent.json`. Training intersection, 1,092 seeds. Median anchors per seed: path 5, field 17, value 3.

Definitions (fixed on the data only, before any eval result):
- *Anchors.* All string constants in the official `test_outputs.py` (Python `ast`), except docstrings, assert messages, f-string fragments, `open()`/encoding mode strings, and the bare `/app`. Each is a *path* (contains `/` and no whitespace, or looks like `stem.ext`), a *format* (a regex or time format; counted but not matched), a *field* (identifier-like, ≥ 2 characters) or a *value* (any other literal).
- *Matching.* Paths by substring (strict) or basename (loose); fields word-bounded and case-sensitive; values by substring.
- *Limitations.* "Field" includes identifier-shaped enum values (e.g. `healthy`), not only JSON keys. Paths or fields built at runtime are missed.

| anchor class | n | R1 mean | R1v mean | R1v − R1 [95% CI] | R1 zero | R1v full |
|---|---|---|---|---|---|---|
| **path + field (primary)** | 1,092 | **27.2%** | **81.3%** | +54.1 pp [52.7, 55.5] | 2.7% | 25.2% |
| path, strict | 1,092 | 54.5% | 87.5% | +33.0 pp [30.8, 35.1] | 16.1% | 65.1% |
| path, loose (basename) | 1,092 | 58.9% | 89.9% | +31.0 pp [28.8, 33.1] | 13.9% | 69.2% |
| field | 1,088 | 18.9% | 79.4% | +60.5 pp [58.9, 62.1] | 15.7% | 29.3% |
| value | 827 | 8.6% | 35.6% | +27.0 pp [24.7, 29.4] | 74.6% | 16.1% |

`core_objective` names about a quarter of what the tests check. The median R1 instruction is 544 characters against 3,434 for the verbatim one. The official tests were written for the original task, so R1 is at a built-in disadvantage on any replay against them (C4).

---

## 4. Teacher statistics on the O rows (`analysis/data_side.py teacher` → `runs/analysis/v2/teacher_stats.{json,csv}`)

O rows are `data/sft/o_v2.jsonl` (1,092). Each row's counted Harbor trial is one O re-solve, from three batches that ran the same Harbor job (`pipeline/resolve_o.py` runs it): 661 from the main chunks, 82 from `val_o_excluded`, 349 from `o_topup`. O is the original task in its original environment. The teacher and harness are the same in every arm (V4.1-Flash, thinking off, Terminus-2). Official tests decide the pass.

| | n | passed | pass rate [95% CI] |
|---|---|---|---|
| **all** | 1,092 | 384 | **35.2%** [32.4, 38.0] |
| easy | 225 | 116 | 51.6% [45.1, 58.0] |
| medium | 824 | 256 | 31.1% [28.0, 34.3] |
| mixed | 43 | 12 | 27.9% [16.7, 42.7] |
| by source: main chunks / val_o_excluded / o_topup | 661 / 82 / 349 | 242 / 28 / 114 | 36.6% / 34.1% / 32.7% |

3 rows have no official score (verifier timeouts, all system_administration) and count as not passed. 705 rows failed.

**Failed rows are mostly near misses.** Among the 696 failed rows with per-test detail (`verifier/ctrf.json`), the share of official tests passed has median 0.75 and mean 0.69:
- 46.3% pass at least 80% of the tests;
- 89.2% pass at least half (81.8% strictly more than half);
- 3.4% pass none.

| | passed rows | failed rows |
|---|---|---|
| median turns / tokens | 8 / 12.1k | 10 / 15.2k |
| truncated to 40,959 tokens | 4.4% | 3.4% |
| with a rejected (masked) turn | 18.5% | 23.7% |

**Other arms** (descriptive; R1 and R1v have no tests): R1 median 9 turns, 38 rows truncated, 146 with a rejected turn. R1v: median 8 turns, 35 truncated, 178 with a rejected turn. The 331 kept R1+ new-task rows are longer: median 13 turns and 19.8k tokens, 32 truncated (7.2% of their tokens cut), 132 with a rejected turn.

---

## 5. M3 task quality: automatic checks (C5; `analysis/data_side.py m3` → `runs/analysis/v2/m3_quality.json`)

Inputs: the static check and the stub probe (`analysis/suite_checks.py` → `rerun_cc/m3_static_check.{csv,json}` and `m3_stub_probe.{json,jsonl}`) on all 456 verified suites, plus each suite's `verifier.json`. Both screens only record; they never filter.
- **Static rule:** flags a suite when the instruction spells out its answers (answer-literal coverage of the instruction ≥ 0.5, with ≥ 3 answer literals) AND the suite builds no inputs of its own (no `tempfile`, `tmp_path`, `TemporaryDirectory`, `mkdtemp`, `tmpdir` or `/tmp/` in its source).
- **Stub probe:** the outputs the instruction names get placeholder content, then the suite runs; a strict suite fails. *Pass share* = passing tests / (passing + failing or erroring tests), from junit.

| check | result |
|---|---|
| verified share | 456 / 547 = 83.4% [80.0, 86.2] |
| teacher passes the suite (R1+ reward 1.0) | **334 / 456 = 73.2%** [69.0, 77.1] |
| static-rule flag | **1 / 456** (file_operations_1262) |
| answer-literal coverage, mean | 18.6%; 19 suites ≥ 0.5 before the fixture rule |
| suites that build their own fixtures | 95% |
| suites that still fail with stubs for the named outputs | **456 / 456** |
| pass share under stubs, mean (median) | 18.5% (11.8%); 9.4% of suites ≥ 0.5 |
| **stub-gain ≥ 0.25** (stub pass share − untouched pass share) | **3 / 456** (all 3 passed by the teacher) |
| mean stub-gain | +0.017 (median 0.000; 290 up, 118 down) |
| tests per suite, median (p10–p90) | 16 (12–18) |

How stub-gain is computed here: the probe ran the stub condition only. The untouched baseline is the verifier contract's own code-run pytest on the untouched workspace (the last summary line of `verifier.json` `check.pytest_tail`), whose pass share has mean 16.9% and median 7.1%. The two runs are in different containers: the contract ran in the completed image during M3, the probe in a rebuild that is the exact image for 88 suites and 13 with failed install lines. So stub-gain is approximate per suite, though not biased in an obvious direction. The 3 flags are data_processing_0745, file_operations_1262 (also the one static-rule flag) and software_engineering_1898.

**Teacher pass against stub pass share** (a weak-suite signal):

| pass share under stubs | suites | teacher passed |
|---|---|---|
| [0, 0.2) | 322 | 68.3% |
| [0.2, 0.5) | 91 | 83.5% |
| [0.5, 1] | 43 | 88.4% |

Suites that placeholders get further through are passed more often by the teacher. That is what lax suites would produce, but also what easier tasks would. Without an audit the two can't be separated.

**Reading.** On both automatic screens the suites look clean: almost no answers in the instructions, and almost no gain from placeholders. Screens like these have low recall, so they can't certify quality. That is the job of the blind audit (§6).

---

## 6. C5: blind audit of 100 verified new tasks (`analysis/task_audit.py` → `runs/analysis/c5_v2/{summary.json, audit.csv, verdicts/, adjudication.json}`)

Registered on 2026-11-30, after the student results and before any C5 verdict.

**Primary: 94 / 100 verified tasks are good, 94.0% [87.5, 97.2]** (Wilson). A task is good when all five criteria in the table below pass, with unclear counting as fail. Secondary results:
- Counting unclear as pass: 95.0% [88.8, 97.8].
- On reviewer verdicts alone, before adjudication: 93.0% [86.3, 96.6].
- In the `r1plus_v2` subset (teacher passed, seed in the 1,092): **65 / 68 = 95.6% [87.8, 98.5]**.

| criterion | pass | fail | unclear | pass rate [95% CI] |
|---|---|---|---|---|
| grounded in the environment | 99 | 0 | 1 | 99% [94.6, 99.8] |
| solvable as written | 98 | 2 | 0 | 98% [93.0, 99.4] |
| tests consistent with the instruction | 96 | 2 | 2 | 96% [90.2, 98.4] |
| **strict: an obviously wrong or partial solution fails** | **98** | **2** | **0** | **98% [93.0, 99.4]** |
| no answer leaked in the environment | 100 | 0 | 0 | 100% [96.3, 100] |
| **good task (all five pass)** | **94 / 100** | | | **94.0% [87.5, 97.2]** |

**Reading.**
- The precision of the pipeline's accepted tasks is high, and strictness holds: 2 strict failures in 100.
- The six non-good tasks are spread over four kinds of defect, with no dominant pattern.

**The six non-good tasks.**
- **The answer is in the instruction** (strict; 1).
  - c5_087 is a brute-force log detector. The instruction gives both CSV rows and all three summary lines verbatim, and every test runs on the fixed `/app/logs`. A script that echoes those lines passes all 15 tests.
  - It is the one static-rule flag and one of the three stub-gain flags among the 456 (§5), so the screens and the audit agree here.
- **A hidden value or format** (consistent; 2 fail, 1 unclear among the six).
  - c5_009, fail: a required key `record` is never defined. The instruction uses "record N" for the ordinal, but the tests want the raw line text.
  - c5_023, unclear: the report is declared tab-separated, but its summary lines are written literally as `rule,count`, and the tests split them on a tab.
- **An inconsistent or unsatisfiable suite** (solvable and consistent fail; 1).
  - c5_035: the test helper builds `-std:c++17` for non-Windows platforms. The instruction and the anchor tests require `-std=c++17`, so no solution passes every test.
- **A tool missing from the task environment** (solvable fail; 1).
  - c5_089: a CMake/C++ task whose environment has neither cmake nor a C++ compiler, and the instruction forbids installing anything.
  - The verifier installed cmake and g++ in its own container (its transcript shows `cmake: command not found` first). The R1+ task image is the completed image plus pytest only.
  - This is a gap in the verifier contract: it checks the suite where the verifier's own installs exist. A scan of the 100 sampled verifier runs finds no other case. Their installs are pytest, which the task image has, or packages the tests don't need.
- **A premise that doesn't hold, plus answers in the instruction** (strict fail, grounded and consistent unclear; 1).
  - c5_079 asks to keep "the existing human-readable report" of a script that is a self-described buggy version with syntax errors. Every JSON value is also given in the instruction, and the input is fixed.

**Teacher outcome (joined after all verdicts and adjudication).**
- The teacher passed 66 of the 94 good tasks (70.2%) and 3 of the 6 non-good ones (c5_023, c5_079, c5_087).
- The good share is 66/69 = 95.7% among teacher-passed tasks, against 28/31 = 90.3% among teacher-failed ones.
- So the 73.2% teacher pass (§5) is not inflated by lax suites. Most teacher failures are on good tasks, and the r1plus_v2 rows are 95.6% good.

**Robustness.**

| reviewer (task range) | good |
|---|---|
| R1 (c5_001–025) | 23/25 |
| R2 (c5_026–050) | 24/25 |
| R3 (c5_051–075) | 25/25 |
| R4 (c5_076–100) | 22/25 |

- Ids were shuffled, so each reviewer's block is a random 25.
- R3 passed every task. It reports recomputing every data-driven anchor and found only minor issues; the random good re-check drew none of its tasks.
- One disclosed check was added outside the registered set: c5_074, a §5 stub-gain flag scored by R3. It stays good. The tests use only the shipped inputs, but the instruction gives no answer values to copy.
- If R3's block had R4's non-good rate (3/25), the primary would be about 91%. It would still be within the CI.

**Method.**
- *Sample.*
  - The 100 of the 456 verified suites with the smallest `sha256(key + "mtu-c5-v2")`, with no other selection. List: `runs/analysis/c5_v2/sample.txt`, sha256 `60bf0df2…67a3`.
  - 99 of the 100 seeds are in the 1,092 training set.
  - By domain: file_operations 18, data_science 16, scientific_computing 15, security 12, software_engineering 11, debugging 10, data_processing 8, system_administration 8, data_querying 2.
- *Blinding.*
  - Each pack dir (`c5_NNN`, shuffled with `Random(20261130)`) holds the task's `instruction.md`, which the script checks against the Single-WS choice, plus the verified `test_outputs.py`, which it checks against the verifier's copy. It also holds `setup.sh` and the initial `/app`.
  - A grep finds no key, domain or provenance strings in the pack. The key map was joined only after every verdict and adjudication existed.
- *Reviewers.*
  - 4 LLM reviewer agents ran in parallel, 25 tasks each, read only, with a fixed rubric prompt, unchanged from an earlier pilot audit apart from paths. The prompt states up front that answers spelled out in the instruction count under *strict*, and that *no leak* is about the environment only.
  - Wall time: 15:41:43Z → 15:50:32Z for the reviews (5.6–7.5 min per reviewer) and the adjudication.
- *Adjudication* (a second pass).
  - It re-read every task with a non-pass verdict (7 tasks) and 10 reviewer-good tasks drawn with `Random(20261201)`. All 10 drawn good tasks were confirmed.
  - The changes:
    - **c5_033** goes from grounded and solvable unclear to pass. The two files its tests hash sit outside `/app`, so the pack doesn't show them. The completion agent created them in the image, and the teacher's own trial passes `test_inputs_preserved`.
    - **c5_079** grounded goes from fail to unclear.
    - **c5_089** solvable goes from unclear to fail.
  - Net effect: +1 good against the reviewer-only count.
  - In c5_033 and c5_089, the adjudication used the completion and verifier transcripts. Those are sealed-side pipeline outputs; the original NVIDIA tasks were not read. The teacher trial for c5_033 was read only after the join.
- *Caveats.*
  - This is an LLM-assisted audit, not a human one.
  - Nothing was executed, so *solvable* is judged from the files. c5_089 shows that environment gaps outside `/app` can only be found from the transcripts.
