# results/

Summary files of every analysis in the reports, copied from the run outputs before those were discarded. The raw
outputs (reconstructed environments, trajectories, eval transcripts, adapters; about 60 GB under `runs/` and `data/`)
are not kept, so paths of that form in the documents no longer resolve. The table at the end of
[docs/report_zh.md](../docs/report_zh.md) maps each result to a file here.

| folder | what | written by |
|---|---|---|
| `pipeline/` | funnel, file fidelity, instruction coverage, teacher statistics, new-task checks, the blind audit, and the 30-seed scaffold comparison from the first run (`scaffold_comparison.json`) | `analysis/data_side.py`, `analysis/suite_checks.py`, `analysis/task_audit.py` |
| `replay_transfer/` | pass rates and paired differences of commands replayed in the original environment | `analysis/replay_transfer/` |
| `env_loss/` | per-case attribution of the 150 lost seeds: protocol, summary, every verdict | model readers on a fixed protocol |
| `test_validity/` | flaky reruns and the exploit probe of the new-task suites | `analysis/suite_flaky.py`, `analysis/exploit_probe.py` |
| `verifier_accuracy/` | generated suites against the official tests | `analysis/verifier_accuracy.py` |
| `eval/<round>/` | student scores, bootstrap contrasts and the per-task pass matrix; `e1e2` is the main evaluation | `vm/eval/score.py` |
| `teacher_ref/`, `eval_loss/` | the teacher under the students' settings; teacher-forced loss | `pipeline/teacher_ref.py`, `gpu/sft/val_paired.py` |
| `transcript_analysis/` | the independent review and the two transcript analyses behind final report §7.1 | model analyses, post hoc |

## Per-seed tables and pipeline outputs

Gzipped, one row per seed, trial or suite. Read with `zcat` or `gzip.open`.

| file | rows | what |
|---|---|---|
| `per_seed/pipeline_stages.jsonl.gz` | 1,100 | every stage's outcome for each seed (turns, stop reasons, judge label, re-solve rewards, new-task status) |
| `per_seed/replay_transfer_{o,r1v,r1}.jsonl.gz` | 1,092 each | replay in the original environment: reward, live reward, transcript similarity |
| `per_seed/replay_transfer_{o_e0,o_completed}.jsonl.gz` | 200 each | the positive control |
| `per_seed/eval_trials_{e1e2,p1h,pp1,c2r,c2}.csv.gz` | one per trial | student evaluation: pass, turns, agent time, over-length replies, how the trial ended |
| `per_seed/{fidelity,instruction_coverage,teacher_stats}.csv.gz` | per seed | file recall against the original, coverage of the paths the official tests check, teacher run statistics |
| `per_seed/flaky_reruns.jsonl.gz` | 456 | every test's outcome in each of the 3 reruns |
| `per_seed/exploit_probe.jsonl.gz` | 200 | the adversary's stated strategy and the suite's result |
| `per_seed/verifier_accuracy_{o,r1}.jsonl.gz` | 174 each | generated suite against the official result |
| `per_seed/leak_review.csv.gz` | per flagged file | the completion leak review |
| `per_seed/teacher_forced_loss.jsonl.gz` | 6 models | per-row loss on the 600 held-out teacher trajectories |
| `artifacts/recovered_intents.jsonl.gz` | 1,100 | intent recovery output; `core_objective` is the R1 instruction |
| `artifacts/completions.jsonl.gz`, `setup_scripts.jsonl.gz` | 1,100 | the completion agent's record and the install script it left |
| `artifacts/sufficiency_judgements.jsonl.gz` | 1,100 | judge label and reasons |
| `artifacts/new_task_candidates.jsonl.gz` | 547 | the 5 Single-WS candidates per environment |
| `artifacts/verifier_records.jsonl.gz` | 539 | the verifier's run and the code-enforced contract check |
| `artifacts/test_suites.jsonl.gz` | 515 | the pytest suites as written (456 passed the contract check) |
| `env_loss/evidence_bundles.jsonl.gz` | 150 | the evidence each attribution verdict was read from |

Not kept: environment file archives and images, stage transcripts, teacher and student trajectories, adapters. Paths
inside these rows that start with `runs/` point at those. E-mail addresses and names inside tasks and suites are
synthetic fixture data.

File and row names keep the run's identifiers (`o_v2`, `m3`, `p1h`, …); `docs/report_zh.md` §0 explains them.
