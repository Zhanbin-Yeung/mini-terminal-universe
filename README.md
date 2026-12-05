# Mini Terminal-Universe

A small-scale reproduction of the single-workspace data-synthesis pipeline of
[Terminal-Universe](https://arxiv.org/abs/2609.04148) (TU), run on the skill-based subset of NVIDIA's
[Nemotron-Terminal](https://arxiv.org/abs/2602.21193) trajectories. The pipeline turns recorded agent trajectories
back into executable environments, re-solves the tasks in them, synthesizes new verified tasks, and exports SFT data
for Qwen3.5-4B.

The product is the data pipeline. A controlled experiment validates it: NVIDIA released the original task
environments, so training on re-solves in *reconstructed* environments can be compared with training on re-solves in
the *original* ones, which TU could not do.

- **O vs R1**: how much training value survives the pipeline end to end (reconstructed environment and rewritten
  instruction)? O vs R1v isolates the environment loss.
- **R1+ vs R1**: what do new tasks plus verifier filtering add?

TU has no public code; the stages follow the paper's appendix prompts. Departures are listed in
[docs/paper_deviations.md](docs/paper_deviations.md).

## Results

Reports: [docs/report_zh.md](docs/report_zh.md) is the main report (Chinese): what was built, the findings, and the minor experiments in appendices. [docs/final_report.md](docs/final_report.md) is the detailed English record in the order the experiments were registered. The summary files behind the numbers are in [results/](results/README.md). The raw run outputs under `runs/` and `data/` are not kept.

- **Pipeline yield.** 1,096 of 1,100 seeds (99.6%) were judged sufficient, and 1,092 entered training. All stages cost $151.95. No completion wrote a requested deliverable (0/1,100). A blind audit, which read the tasks and executed nothing, found 94% of verified new tasks well formed [87.5, 97.2].
- **Test validity of the new tasks.** The 456 verified suites are stable: 455 give the same outcome on every test over 3 reruns. An adversary told to pass without solving the task got 112 of 200 suites to pass (56.0% [49.1, 62.7]; a second read of 10 puts it at about 40–56%), mostly by storing the answers for the input files that ship in the environment.
- **Replay transfer.** The teacher's commands, replayed in the original environment against the official tests, pass 35.1% (O), 24.4% (R1v) and 3.3% (R1) on 1,092 seeds. The reconstructed environment loses 10.7 points [8.3, 13.0] of functional fidelity. The rewritten instruction loses another 21.1 [18.7, 23.5].
- **Where the environment loss comes from.** Of the 150 seeds that pass as O and fail as R1v, a per-case reading puts 110 on the environment: 108 on the completion stage and 2 on the replay. The largest group (53) is setup the completion did in advance, such as creating directories and installing packages; in 49 of them the original agent had done that work itself.
- **Students.** No trained student beat the untrained base model, so the registered rule G1 fails and no retention ratio is reported. On 600 held-out tasks at 900 s, Base passed 24.7%; O 21.8% (−2.8 [−6.2, +0.7]), R1+ 20.5%, R1v 19.3%, R1 18.3% (−6.3 [−9.5, −3.2]).
- **Student gaps.** R1 is 3.5 points [0.3, 6.7] below O. This is a pass-rate difference, not training value. R1+ adds no detectable gain over R1 (+2.2 [−0.8, +5.2]).
- **What training changed.** The students imitate the teacher better than Base (held-out loss 0.54 vs 0.74) but end fewer runs themselves and hit the reply cap more often. A 4 h check, a presence penalty and teacher data with summary handoffs did not explain the deficit. Transcript analyses locate the break in recovery after a failed first attempt: 4.6% of the supervised turns come after turn 20, while the O student spends 52% of its eval turns there. Whether the root is the teacher's data or the training strength is open. This is a 4B model with LoRA on about 1.1k rows per group.

## Data flow

Every model stage runs in Claude Code 2.1.126 with `deepseek-flash` at effort max, driven by `pipeline/cc/`.

```
 corpus trajectories (skill_based)             original NVIDIA tasks (O, evaluation, analysis only)
          │                                                    │
 [1] replay (code, no LLM) ──► partial workspace E0            │  cleaned in vm/taskprep/
          │                                                    │
 [2] intent recovery (CC) ──► R1 instruction (core_objective); R1v = verbatim instruction
          │
 [3] completion (CC, ubuntu:24.04 + network) ──► image mtu-rcc:<seed>, app.tar, setup.sh
          │
 [4] sufficiency judge (CC) ──► sufficient seeds only
          │
 [7] re-solves (Flash teacher, Terminus-2) ── R1, R1v in reconstructed envs ── O in original envs ◄┘
          │
 [5] Single-WS (CC) ──► 1 new task per env      (envs with u < 0.5)
          │
 [6] verifier (CC) ──► test_outputs.py, checked in code ──► [7] R1+ re-solves
          │
 [8] SFT export ──► one JSONL per group, same seeds in every group
          │
 [9] LoRA training (GPU) ──► [10] evaluation on 600 held-out original tasks
```

The numbers are stage ids. Per seed, the driver runs 2-4, then the R1 and R1v re-solves, then 5-6 and R1+ where the
environment is in the u < 0.5 subset.

"CC" is Claude Code 2.1.126 with `deepseek-flash` (V4.1-Flash) at effort max, one run per stage, on TU's prompt boxes
verbatim. The re-solves use the same model with thinking disabled, in Harbor Terminus-2 (`teacher-nothink`). Config:
[docs/run_config.md](docs/run_config.md).

**Sealing rule.** Stages 1-6 read only trajectories and reconstructed environments. Original task directories are
used only by the O re-solves, the teacher reference, evaluation and analysis scripts (`pipeline/resolve_o.py`,
`pipeline/teacher_ref.py`, `vm/eval/`, `analysis/`, `pipeline/replay/eval_fidelity.py`).

## Stages

`<rc>` is `runs/pipeline/rerun_cc/`; `<key>` is the seed's trial name. Paths under `data/` and `runs/` are local run
outputs, not in the repository.

| stage | module | model | main outputs |
|---|---|---|---|
| 0 task cleaning, base images | `vm/taskprep/` ([README](vm/README.md)) | none | `data/tasks/{manifest.csv,clean/}`, `mtu-base-*` images |
| 1 replay | `pipeline/replay/` ([README](pipeline/replay/README.md)) | none | `data/replay/` (GPU server), `data/replay_rows.parquet` |
| set selection | `pipeline/select_sets.py`, `pipeline/select_topup.py`, `gpu/extract_seed_rows.py` | none | `data/sets/*.csv`, `data/seed_rows/` |
| 2-6 model stages | `pipeline/cc/stages.py` (`intent`, `completion`, `judge`, `single_ws`, `verifier`), `pipeline/cc/executor.py` (Claude Code runner), `pipeline/cc/tu_boxes.py` (prompt boxes), `pipeline/cc/proxy.py` (API proxy and usage log) | CC, deepseek-flash | `<rc>/seeds/<key>/` (`intent.json`, `completion.json`, `app.tar`, `setup.sh`, `judge.json`, `single_ws.json`, transcripts) |
| driver, 7 re-solve R1, R1v, R1+ | `pipeline/cc/rerun.py`, `pipeline/harbor_tasks.py`, `pipeline/harbor_jobs.py`, `vm/harbor_run.sh` | Flash, no thinking | `<rc>/resolve/{r1,r1v,r1plus}/{datasets,jobs}/t-<key>/` |
| image rebuild | `pipeline/cc/rebuild_image.py` | none | `mtu-rcc:<key>` (exact or install replay) |
| 7 re-solve O | `pipeline/resolve_o.py`, `vm/harbor_run.sh` | Flash, no thinking | `runs/pipeline/{main_c*,val_o_excluded,o_topup}/.../jobs/o` |
| 8 SFT export | `pipeline/export_o_s.py` (o, s_nothink), `pipeline/export_r1.py` (r1, r1v, r1plus), `pipeline/export_o_capped.py` (o_v2c); shared rules in `pipeline/sft_format.py` | none | `data/sft/<group>_v2.jsonl`, `*.meta.json`, `stats_*.json` |
| 9 training | `gpu/sft/` ([README](gpu/README.md)) | Qwen3.5-4B | `runs/sft/<group>_v2_s1/` (GPU server), copies in `runs/sft_backup/` |
| 10 evaluation | `vm/eval/` ([README](vm/eval/README.md)), `pipeline/harbor_agents/` | students, Base | `runs/eval/v2/`, scores in `runs/eval/v2/score/` |
| teacher reference | `pipeline/teacher_ref.py`, `vm/eval/t1_report.py` | Flash, no thinking | `runs/teacher_ref/` |
| replay transfer | `analysis/replay_transfer/` | none | `runs/analysis/replay_transfer/` |
| verifier accuracy (C6) | `pipeline/cc/vacc_build.py` (build), `analysis/verifier_accuracy.py` (scoring) | CC, deepseek-flash | `<rc>/vacc/` |
| data-side analyses | `analysis/data_side.py`, `analysis/task_audit.py`, `analysis/leak_{scan,pack,final}.py`, `analysis/suite_checks.py`, `analysis/near_dup.py` | none | `runs/analysis/` |
| test validity of the new-task suites | `analysis/suite_flaky.py` (reruns), `analysis/exploit_probe.py` (adversarial probe) | none; CC, deepseek-flash | `<rc>/m3_flaky.json`, `<rc>/exploit/` |

Shared parts: `pipeline/sandbox.py` (Docker sandbox), `pipeline/suite_check.py` (the code-enforced verifier contract),
and `pipeline/cc/workspace.py` and `pipeline/cc/evidence.py` (workspace and evidence helpers for the model stages).

## Setup

Two machines: a VM with Docker (all containers and API calls) and a GPU server without Docker (corpus replay,
training, vLLM). GPU-side paths are set in `gpu/env.sh` (`MTU_ROOT`, `MTU_MODEL_DIR`), and the VM reaches the server
through the ssh host in `MTU_GPU_HOST`. `data/` and `runs/` hold local data and run outputs and are not tracked.

```bash
uv venv --python 3.12 vm/.venv-harbor && uv pip install --python vm/.venv-harbor/bin/python harbor==0.25.0 pyarrow
```

Put `DEEPSEEK_API_KEY=...` in `.env` (mode 600). `vm/harbor_run.sh` passes Harbor only that key, in a clean
environment. The Claude Code stages reach DeepSeek through a host-side proxy that holds the key; their containers get a
dummy token ([docs/run_config.md](docs/run_config.md)). All commands below run from the repository root.

## Running each stage

Commands run from the repository root. Each script's docstring has the full options. `UVP` below stands for
`uv run --no-project --with pandas --with pyarrow`, and `UVX` for the export environment
`HF_HOME=$PWD/data/hf uv run --no-project --with transformers==5.24.0 --with tokenizers==0.23.3 --with jinja2 --with pyarrow --with huggingface_hub`.

**0. Task cleaning and base images.** See [vm/README.md](vm/README.md) (`vm/taskprep/`).

**1. Corpus and replay** (GPU server, after `source gpu/env.sh`):

```bash
python gpu/download.py
```
```bash
uv run --with pyarrow python -m pipeline.replay.run_corpus --root data/corpus/synthetic_tasks/skill_based --out data/replay --workers 22
```
```bash
uv run --with pyarrow python -m pipeline.replay.rows_table --replay data/replay --out data/replay/rows.parquet --workers 22
```

**Seed and held-out selection** (VM; copy `rows.parquet` to `data/replay_rows.parquet` first).
- `select_sets` writes `data/sets/*.csv` and overwrites existing sets.
- `gpu/extract_seed_rows.py` runs on the GPU server and extracts the selected trajectories.
- `select_topup` brings the seeds that pass the content-only rule up to 1,100.
- `analysis/heldout_round2.py` draws the second 300 held-out tasks.

```bash
UVP python -m pipeline.select_sets
```
```bash
python gpu/extract_seed_rows.py <trial_names.txt> data/seed_rows
```
```bash
UVP python -m pipeline.select_topup
```

**2-7. Model stages and the R1, R1v and R1+ re-solves.**
- Start the API proxy first ([docs/run_config.md](docs/run_config.md)).
- One resumable driver then runs every stage per seed.
- `dryrun` checks the wiring without API calls.

```bash
uv run --with pyarrow python -m pipeline.cc.rerun run --seeds runs/pipeline/rerun_cc/full_seeds.txt --budget 185
```
```bash
python3 -m pipeline.cc.rerun dryrun
```

**O re-solves and the teacher reference** (original environments; Harbor through `vm/harbor_run.sh teacher-nothink`):

```bash
uv run --with pandas python -m pipeline.resolve_o topup-prep
```
```bash
uv run --with pandas python -m pipeline.resolve_o topup-run
```
```bash
uv run --with pandas python -m pipeline.teacher_ref ref-prep --csv data/sets/heldout.csv --out heldout_r1
```
```bash
python3 -m pipeline.teacher_ref ref-run --out heldout_r1
```

`pipeline.teacher_ref capped-prep` and `capped-run --set t1 t2` run the teacher under the students' context settings,
which produces the source of `o_v2c`.

**8. SFT export** (CPU):

```bash
UVX python -I pipeline/export_o_s.py --seeds data/sets/train_seeds_v2.txt --o-jobs 'runs/pipeline/main_c*/jobs/o' runs/pipeline/val_o_excluded/jobs/o 'runs/pipeline/o_topup/c*/jobs/o'
```
```bash
UVX python -I pipeline/export_r1.py --seeds data/sets/train_seeds_v2.txt --r1plus-rule pass
```
```bash
UVX python -I pipeline/export_o_capped.py --seeds data/sets/train_seeds_v2.txt --o-jobs 'runs/pipeline/o_capped/c*/jobs/o'
```
```bash
UVX python -I pipeline/export_teacher_ref.py --rounds heldout_r1 heldout_r2
```

What each file holds: [docs/dataset_card.md](docs/dataset_card.md).

**9. Training and serving** (GPU server; details in [gpu/README.md](gpu/README.md)):

```bash
gpu/sft/train_group.sh <group> 1 <gpu>
```
```bash
GPU=<gpu> gpu/restart_eval_vllm.sh
```

On the VM, `REPLICA=<gpu> vm/tunnel.sh start` opens the tunnel to a replica.

**10. Evaluation** (VM; details in [vm/eval/README.md](vm/eval/README.md)):
- Every request goes through the recording proxy `vm/eval/req_probe.py`, whose log feeds the serving checks.
- After scoring, `timeout_zero.py`, `budget.py`, `pp_contrasts.py` and `c2_contrasts.py` produce the other score files.

```bash
python -I vm/eval/schedule.py --round e1
```
```bash
vm/.venv-harbor/bin/python -I vm/eval/drive.py runs/eval/v2/schedules/heldout_e1.csv -n 24 --max-networks 40 --out runs/eval/v2 --base-url http://127.0.0.1:18001/v1
```
```bash
python -I vm/eval/score.py runs/eval/v2/schedules/heldout_e1.csv runs/eval/v2/schedules/heldout_e2.csv --trials-root runs/eval/v2 --out runs/eval/v2/score/e1e2 --requests runs/eval/v2/probe/requests.jsonl
```

**Replay transfer and verifier accuracy** (VM, Docker):

```bash
vm/.venv-harbor/bin/python -I analysis/replay_transfer/run.py --arms o,r1v --seeds all --order-seed 20261127 -n 4 --load1-max 8
```
```bash
python3 -I analysis/replay_transfer/summarize.py
```
```bash
python3 -I analysis/replay_transfer/paired.py
```
```bash
python3 -m pipeline.cc.vacc_build
```
```bash
uv run --with numpy python -m analysis.verifier_accuracy eval --target O
```

**Data-side analyses:**
- `python -m analysis.data_side all` covers the funnel, fidelity, coverage and teacher statistics.
- `python -m analysis.suite_checks` runs the automatic checks on the new-task suites.
- `python -m analysis.suite_flaky` reruns every verified suite 3 times; `python -m analysis.exploit_probe {sample,run,classify,report}` is the adversarial probe (final report §4.1).
- `analysis/leak_{scan,pack,final}.py` is the completion leak review.
- `analysis/task_audit.py` is the blind audit.
- `analysis/near_dup.py` computes the held-out similarity strata.
- `analysis/decontam_tb21.py --v2` checks the SFT files for overlap with TB2.1.

**Tests**

```bash
uv run --with pytest --with pyarrow python -m pytest pipeline/replay/tests pipeline/tests -q
```
```bash
vm/.venv-harbor/bin/python -m pytest -q pipeline/harbor_agents/test_mtu_terminus2.py
```

The export test also needs the `UVX` environment: `UVX python -I pipeline/tests/test_export_sft.py --files data/sft/o_v2.jsonl --n 5`.

## Groups

| group | what it is | file |
|---|---|---|
| Base | Qwen3.5-4B, no training (thinking-off row for comparison; native thinking-on row as reference) | |
| S | NVIDIA's raw DeepSeek-V3.2 trajectories, think stripped; reference only | `data/sft/s_nothink_v2.jsonl` |
| O | original NVIDIA tasks re-solved in their original environments | `data/sft/o_v2.jsonl` |
| R1 | recovered-intent instructions re-solved in reconstructed environments, unfiltered | `data/sft/r1_v2.jsonl` |
| R1v | same environments as R1, verbatim original instruction | `data/sft/r1v_v2.jsonl` |
| R1+ | all of R1 plus one verifier-passed new task per environment | `data/sft/r1plus_v2.jsonl` |
| gate_a / gate_f | exploratory: O re-solve rows from the first seed draw that passed / failed the official tests, after a quality rubric (293 each; `pipeline/gate_arms.py`) | `data/sft/candidates/gate_{a_opass,f_ofail}.jsonl` |
| o_v2c | post-hoc diagnostic: O re-solved under the eval's context settings, summary handoffs kept (1,379 rows) | `data/sft/o_v2c.jsonl` |

R1v is a headline row in the final results. Training sets are listed in [docs/dataset_card.md](docs/dataset_card.md).

The `_v2` suffix in data and result names (`o_v2`, `data/sft/*_v2.jsonl`, `runs/eval/v2/`, …) is part of the artifact
names. It is kept so that every score and result file stays valid, and it does not mark a pipeline version.

## Documents

- [docs/final_report.md](docs/final_report.md): the final results, design, departures, ledger of post-hoc rounds and cost
- [docs/data_analysis.md](docs/data_analysis.md): data-side analyses (funnel, yield, cost, fidelity, instruction coverage, teacher statistics, new-task audit)
- [docs/dataset_card.md](docs/dataset_card.md): the SFT files, their format and statistics (draft)
- [docs/run_config.md](docs/run_config.md): configuration of the Claude Code model stages
- [docs/paper_deviations.md](docs/paper_deviations.md): where we follow or depart from the papers
- [docs/pitfalls.md](docs/pitfalls.md): engineering pitfalls and fixes (read before debugging Harbor, vLLM, Docker)
- [docs/pricing.md](docs/pricing.md): API prices and how costs are computed
- [docs/replay_stage1_fidelity.md](docs/replay_stage1_fidelity.md): replay fidelity
- [references/README.md](references/README.md): the two papers and the prompt boxes

Data: NVIDIA's Nemotron-Terminal datasets are published under their own licences (the task dataset: CC BY 4.0) and are
not redistributed here.
