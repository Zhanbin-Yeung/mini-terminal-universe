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

File and row names keep the run's identifiers (`o_v2`, `m3`, `p1h`, …); `docs/report_zh.md` §0 explains them.
