# Dataset card: Mini Terminal-Universe SFT export (DRAFT)

Status: DRAFT. Two things are still undecided: whether the data is published at all, and the DeepSeek API terms for teacher outputs (see "Licence and provenance"). Numbers come from `data/sft/*_v2.meta.json`, `data/sft/stats_v2.json`, `data/sft/stats_r1_v2.json`, `data/sft/o_v2c.meta.json` and `docs/data_analysis.md`. The `_v2` suffix is part of the file names, not a pipeline version.

## Summary

Multi-turn terminal-agent trajectories for supervised fine-tuning, produced by a small-scale reproduction of the Terminal-Universe (TU, arXiv 2609.04148) single-workspace pipeline.

The pipeline:
1. Takes recorded agent trajectories on NVIDIA's Nemotron-Terminal tasks.
2. Rebuilds an executable `/app` workspace from each trajectory (replay plus agentic completion).
3. Re-solves a recovered task in it with a fixed teacher.
4. Optionally synthesizes new, test-verified tasks in the same workspace.

Because NVIDIA released the original task environments, the same teacher also re-solves the original tasks in the original environments (group O). That gives a controlled comparison TU could not run.

- **Seeds:** 1,100 trajectories, stratified by subset x domain, one per task. 1,096 were judged sufficient. 1,092 have a recovered task (4 hit the 4 h limit in intent recovery) and form the task set of every group.
- **Pipeline models:** intent recovery, completion, the sufficiency judge, Single-WS and the verifier each run in Claude Code 2.1.126 with `deepseek-flash` (V4.1-Flash) at effort max, on TU's prompt boxes (`pipeline/cc/`; configuration in `docs/run_config.md`).
- **Teacher:** DeepSeek V4.1-Flash, thinking disabled, in the Harbor Terminus-2 harness (JSON command format). Group S is the exception: those are NVIDIA's own trajectories (DeepSeek-V3.2).
- **Target model:** Qwen3.5-4B (non-thinking). The token counts below use its tokenizer and chat template. The template hash is in each `*.meta.json` (`fdd201986b7552cac56d0b179cc71949d434f4504bb11d1190bc77420b3f9d87`).
- **Held-out tasks:** the 600 held-out evaluation tasks are excluded from the seeds by (subset, task) (`analysis/near_dup.py` for the similarity check).

## Groups (one JSONL file each)

| file | rows | what it is | instruction | environment | filtered on success? |
|---|---|---|---|---|---|
| `o_v2.jsonl` | 1,092 | re-solve of the original NVIDIA task | original | original Docker env | no (official pass rate 35.2%) |
| `r1_v2.jsonl` | 1,092 | re-solve of the TU-recovered task | recovered intent (`core_objective`) | reconstructed | no (no verifier exists) |
| `r1v_v2.jsonl` | 1,092 | re-solve of the original wording | verbatim original instruction | reconstructed | no |
| `r1plus_v2.jsonl` | 1,423 | R1 plus 331 new Single-WS tasks | R1 + synthesized | reconstructed | new tasks only: verifier suite passed |
| `s_nothink_v2.jsonl` | 1,092 | NVIDIA's trajectory, `<think>` removed | original | original | as released |
| `o_v2c.jsonl` | 1,379 | post-hoc diagnostic: O re-solved under the eval's context settings (see below) | original | original Docker env | no (official pass 381/1,091) |

S rows are a reference only: their teacher (V3.2, with thinking) differs from every other group's.

`o_v2`, `r1_v2`, `r1v_v2` and `s_nothink_v2` cover the same 1,092 seeds, one row each. The files are exported by `pipeline/export_o_s.py` (o, s_nothink), `pipeline/export_r1.py` (r1, r1v, r1plus) and `pipeline/export_o_capped.py` (o_v2c).

Not part of this release: the `_full` files (`o_v2_full`, `r1v_v2_full`, `s_nothink_v2_full`), `val_o_excluded.jsonl` (held-out loss check), and the exploratory gate files `data/sft/candidates/gate_{a_opass,f_ofail}.jsonl` (293 O re-solve rows each, from the first seed draw, that passed / failed the official tests, after a quality rubric).

### o_v2c

A post-hoc diagnostic (round T2, `docs/final_report.md` §8). The teacher re-solved the 1,092 O tasks under the students' eval settings: 40,960 context with Terminus-2 summarization. Summary handoffs are kept as they occur, so one trial can give several rows. 114 trials (10.4%) had at least one handoff. Rows by kind: final 1,091, subagent-questions 144, subagent-answers 143, subagent-summary 1. One trial (model_training_task_19723) has an invalid reward because its verifier was stopped at a disk floor. Its agent phase was complete, so its trajectory is kept.

## Row format

```json
{"seed": "<trial key>", "group": "r1_v2", "messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "...", "train": false}, ...],
 "n_tokens": 17769, "truncated": false, "n_tokens_full": 17769, "source": "runs/pipeline/rerun_cc/resolve/<arm>/jobs/t-<key>/<trial>"}
```

- **`messages`** are the raw chat messages Harbor stored (`--ak store_all_messages=true`, `agent_result.metadata.all_messages`), never Harbor's ATIF trace export. The first user message is the Terminus-2 system prompt plus the task. Assistant turns are JSON objects (`analysis`, `plan`, `commands`, `task_complete`). User turns carry terminal output.
- **`"train": false`** marks an assistant turn the harness rejected: the next user message is Terminus-2's parse-error or output-limit reply. The turn stays in context but is excluded from the loss. The rule is the same for every group.
- **Length.** Rows are at most 40,959 tokens (training max length 40,960, equal to the eval context). Longer trajectories are cut after the last complete assistant turn that fits, never dropped. Every row ends with an assistant turn.
- **`source`** names the counted Harbor trial. For S rows it names the parquet row instead. O rows point into `runs/pipeline/{main_c*,val_o_excluded,o_topup}/`.
- **Extra fields.** New-task rows in `r1plus_v2.jsonl` carry `"r1plus_new_task": true`. `o_v2c.jsonl` rows carry `row` and `kind` (`final`, `subagent-questions`, `subagent-answers`, `subagent-summary`). A post-handoff row starts with two consecutive user turns, as the model saw it. Its rules are in the docstring of `pipeline/export_o_capped.py`.

## Statistics (Qwen3.5-4B tokens)

| group | rows | tokens median | p90 | turns median | over 40,959, truncated | rejected turns | supervised tokens |
|---|---|---|---|---|---|---|---|
| o_v2 | 1,092 | 14,163 | 32,097 | 9 | 42 (3.8%) | 317 | 6.35M |
| r1_v2 | 1,092 | 14,133 | 29,221 | 9 | 38 (3.5%) | 183 | 5.95M |
| r1v_v2 | 1,092 | 13,474 | 30,051 | 8 | 35 (3.2%) | 234 | 5.71M |
| r1plus_v2 | 1,423 | 15,027 | 31,986 | 10 | 70 (4.9%) | 371 | 8.59M |
| s_nothink_v2 | 1,092 | 15,228 | 23,208 | 8 | 2 (0.2%) | 550 | 7.20M |
| o_v2c | 1,379 | 13,745 | 36,651 | 9 (per trial) | 43 (3.1%) | 467 (rejected or masked) | 7.68M |

Tokens cut by truncation are not in the row. Their share of all tokens is in each meta file as `truncated_token_share`: o 3.2%, r1 2.4%, r1v 2.7%, r1plus 3.9%, s_nothink 0.1%, o_v2c 0.8%. The meta files do not record a masked-token share.

## How the data was made

See `docs/data_analysis.md` for the funnel and `docs/run_config.md` for the run configuration.

- **Seed filter.** The final workspace observed in the trajectory has at least 5 files and 100 lines, counting only files whose content was seen (TU §4.1). This admits 39.6% of the corpus, against TU's 32.9%.
- **Reconstruction.** A deterministic replay of the trajectory gives the starting workspace E0 (files the agent created are withheld). A completion step (Claude Code, deepseek-flash) fills missing files and installs dependencies, without solving the task. It receives the verbatim user request. A sufficiency judge (same setup, TU prompt B.3, also given the verbatim request) then decides: 1,096 of 1,100 = 99.6% sufficient. This is not comparable to TU's 95.2% (Table 14): the judge sees the verbatim request and passes nearly everything.
- **Recovered task (R1).** Intent recovery gives `core_objective`, the R1 instruction. Its test-anchored coverage is low: it names 27.2% of the paths and fields the official tests check, against 81.3% for the verbatim instruction (`docs/data_analysis.md` §3).
- **New tasks (R1+).** On the 549 environments with u < 0.5, Single-WS proposes 5 task candidates and one valid one is picked at random. The verifier writes a pytest suite that must fail on the untouched workspace and pass the structural checks. The teacher's trial is kept only if the suite passes. 547 sufficient environments gave 456 with a verified suite, and the teacher passed 334. In the training set that is 331 new-task rows.

## Results with this data

Details and caveats: `docs/final_report.md`. We trained Qwen3.5-4B (LoRA r64, 2 epochs, one run per group) on o_v2, r1_v2, r1v_v2, r1plus_v2 and s_nothink_v2 and evaluated on 600 held-out NVIDIA tasks at 900 s per task.

- The students did not beat the untrained base model. Base passed 24.7%; O 21.8% (O − Base −2.8 points [−6.2, +0.7]), R1+ 20.5%, R1v 19.3%, R1 18.3% (R1 − Base −6.3 [−9.5, −3.2]).
- R1 is 3.5 points [0.3, 6.7] below O. R1+ is +2.2 [−0.8, +5.2] over R1, which is no detectable gain. These are pass-rate differences, not measures of training value.
- On held-out teacher trajectories, the loss fell from 0.735 (Base) to 0.542-0.547 for the four re-solve groups. The trained models ended fewer runs themselves and hit the reply cap more often.
- Post-hoc rounds (a 4 h clock, a presence penalty, o_v2c) did not explain the deficit. o_v2c − o_v2 completion was +0.3 [−5.0, +5.7].
- Replaying each group's teacher commands in the original environment gives 35.1% (O), 24.4% (R1v) and 3.3% (R1) on the official tests (1,092 seeds). So the reconstructed environment loses 10.7 points of functional fidelity and the recovered instruction loses another 21.1.

At this scale (4B, LoRA, about 1.1k rows per group), we measured no benefit from training on this data over the base model.

## Known limitations

- **R1 is not filtered on success, and cannot be.** Reconstructed tasks have no ground-truth tests, so R1 and R1v rows include failed attempts. O is left unfiltered too, for comparability. Its official pass rate is 35.2%.
- **Fidelity of the reconstruction.** On average, 43.2% of original `/app` files are reproduced byte-identically (median 33.3%; path recall 97.5%). 31.8% of seeds reproduce none of them (`docs/data_analysis.md` §2).
- **New-task suites.** A blind audit of 100 verified tasks (LLM-assisted, with a second adjudication pass, nothing executed) found 94.0% good [87.5, 97.2] (`docs/data_analysis.md` §6). The R1+ new-task rows are still "passed the generated suite", not "solved correctly". The verifier-accuracy study (C6, `docs/final_report.md` §4) cannot isolate suite error. Its suites agree with the official tests only at chance, and the disagreements read are mostly environment drift, instruction loss and brittle official tests (suite errors 3 of 51).
- **Leaks.** All 1,100 completions were checked file by file. None wrote a requested deliverable; 20 left scaffolds that do not work as the deliverable and are kept. The sensitivity drop set is empty (`docs/data_analysis.md` §1.4).
- **Contamination check.** The files share no task-specific 13-gram with Terminal-Bench 2.1 (`runs/analysis/decontam_tb21_v2/SUMMARY.md`).
- **Single teacher, no thinking.** Every row except S comes from one model with thinking disabled. Style and failure modes are that model's.
- **Long replies.** Models trained on these rows hit the 8,192-token reply cap more often than the base model. The cause is not identified.
- **Scale.** 1,092 seeds from one corpus (NVIDIA skill-based subset); no deduplication beyond one trajectory per task.

## Licence and provenance

Upstream licences, checked on the Hugging Face dataset pages on 2026-11-26:
- **Trajectories:** [nvidia/Nemotron-Terminal-Corpus](https://huggingface.co/datasets/nvidia/Nemotron-Terminal-Corpus), `license: cc-by-4.0` (card YAML and sidebar). TU lists this corpus as CC-BY-4.0 (TU Table 12, "LFM2-Terminal"). The card says it was built from transformed Math/Code/SWE datasets and does not name them.
- **Tasks and original environments:** [nvidia/Nemotron-Terminal-Synthetic-Tasks](https://huggingface.co/datasets/nvidia/Nemotron-Terminal-Synthetic-Tasks), `license: cc-by-4.0`.
- Neither page adds terms on redistribution, derivatives or model outputs. The only request is to cite the Nemotron-Terminal paper ([arXiv 2602.21193](https://arxiv.org/abs/2602.21193)). CC BY 4.0 allows redistributing derivatives with attribution, so there is no upstream blocker.

Open before any release:
- (a) **Teacher outputs.** Every row except S contains outputs of DeepSeek models obtained through the DeepSeek API (V4.1-Flash, both as the teacher and inside the pipeline stages). Those API terms of use have not been checked yet.
- (b) **Whether to publish.** Whether the derived data is published at all is decided at release time. Until then, the repository README's statement that the NVIDIA data is not redistributed stands.
