# vm/: VM-side scripts

Run from the repository root. Scripts that read downloaded task data are run with `python -I`
(here `vm/.venv-harbor/bin/python -I`, the Harbor venv: `uv pip install --group harbor`, see `pyproject.toml`).

## Used while the pipeline and evaluations run

| script | purpose |
|---|---|
| `harbor_run.sh` | the only entry point to Harbor: clean environment, one API key. Modes: `teacher-nothink` (every re-solve), `teacher`, `student`, `base-native`, `resume-teacher`, `resume-vllm` |
| `tunnel.sh` | `start`/`stop`/`status` of the ssh tunnel to vLLM on the GPU server (`127.0.0.1:18000`; `REPLICA=g` for eval replica `g` on `180<g>0`), in tmux. The ssh host is `$MTU_GPU_HOST` |
| `eval/` | the student evaluation: schedule, drive, score (see `eval/README.md`) |
| `tb21/` | Terminal-Bench 2.1: `pin.py` checks the pinned copy against `tb21.lock`; the decontamination check (`analysis/decontam_tb21.py`) reads it |

Evaluate an adapter by hand: `MTU_MODEL=hosted_vllm/<adapter name> vm/harbor_run.sh student ...` (the name given to
`--lora-modules`; unset = base model; the job's `config.json` records it, and `resume-vllm` reuses it).

## Task preparation (stage 0, `taskprep/`), run once

In this order. Inputs: the archives of `nvidia/Nemotron-Terminal-Synthetic-Tasks` in `data/tasks/raw/`, each
extracted into its own directory under `data/tasks/extracted/`.

| step | script | output in `data/tasks/` |
|---|---|---|
| 1 | `taskprep/inventory.py` | `inventory.csv` |
| 2 | `taskprep/scan_urls.py` | `url_hits.jsonl` |
| 3 | `taskprep/classify_urls.py` | `url_class.jsonl` |
| 4 | `taskprep/decide_urls.py` | `url_decision.jsonl` (also reads `host_dns.json`, a DNS-resolution table; the script that wrote it is not in the repository) |
| 5 | `taskprep/check_urls.py` | `url_status.json` (liveness, statistics only) |
| 6 | `taskprep/make_manifest.py` | `manifest.csv` (which tasks are kept, and why not) |
| 7 | `taskprep/build_base.py` | `mtu-base-<domain>:v1` images, from `base/<domain>/Dockerfile` |
| 8 | `taskprep/make_clean.py` | `clean/<archive>__<task_id>/` (hardlinks; never edit files there in place) |

`build_base.py` and `inventory.py` expect the extracted archives. `build_base.py` reads its templates from
`extracted/easy/`, which pruning removes; the generated Dockerfiles are kept in `base/`.

`taskprep/build_corpus_task_map.py` maps every corpus trajectory to its original task by instruction text
(`corpus_task_map.parquet`, read by `pipeline/select_sets.py`); its input comes from `gpu/extract_first_user.py`.
`taskprep/dup_report.py` checks whether equal task ids across subsets are the same task (they are not) and writes the
hashes `extract_tasks.py` verifies.

## Maintenance of the task pool

| script | purpose |
|---|---|
| `taskprep/extract_tasks.py LIST` | re-extract selected tasks from `raw/` and verify them against `task_hashes.csv` |
| `taskprep/make_clean.py --only LIST` | clean copies for just those tasks |
| `taskprep/prune_tasks.py KEEPFILE [--execute]` | delete all extracted and clean task dirs not listed (`data/sets/keep_clean_dirs.txt`); dry run by default |
