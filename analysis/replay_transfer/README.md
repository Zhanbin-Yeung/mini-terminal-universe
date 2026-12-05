# Replay transfer: functional fidelity of reconstructed environments

**Question.** Does a solution produced inside a reconstructed environment also work in the REAL environment? The method:
1. Take a re-solve trial's executed command stream.
2. Replay it in a fresh container of the seed's ORIGINAL NVIDIA task.
3. Grade it with that task's official tests.

The result is reported as functional fidelity, not as training value.

This is fidelity analysis: it reads original task dirs, so it lives here, never in `pipeline/`.

## Pieces

| file | role |
|---|---|
| `agent.py` | `ReplayTerminus2`: our teacher Terminus-2 with its LLM replaced by the recording (details below) |
| `run.py` | driver: one `harbor trial start` per replay; eval outcome classes and re-runs; paired order; live control |
| `envs.py` | phase-2 environments (`e0`, `completed`) and the bootstrapped official grader |
| `summarize.py` | agreement tables, transfer rate, similarity bins, divergence vs the O floor, grade kinds (`summary.json`) |
| `paired.py` | paired differences between arms on the same seeds, with bootstrap CIs (`paired.json`) |
| `r1_tranche.py` | fixes the 300-seed R1 tranche and the verifier-accuracy study's 200 seeds, before any R1 replay |

How `ReplayTerminus2` replays a trial:
- The recording is the source trial's raw `all_messages`, never the SFT row.
- It returns the recorded assistant messages verbatim, in order. Everything else is Terminus-2's own live path: the JSON parser (live-rejected turns are rejected again), tmux `send_keys` with the recorded durations, and the completion confirmation.
- Before each turn it waits the live request time for that turn.
- If the recording runs out early, the agent stops normally and the verifier runs.

## Data (2026-11-27)

- The run uses the 1,092 training seeds (`data/sets/train_seeds_v2.txt`) and the reconstructed environments of the
  pipeline run (`runs/pipeline/rerun_cc/`). An earlier replay run into the first run's environments was stopped
  part-way and is not reported.
- Recordings come from `data/sft/{o,r1v,r1}_v2.jsonl` `source`.
- The R1 tranche (`r1_tranche.py`) is 300 seeds, chosen by the verifier-accuracy study's rule. The study's 200 nest
  inside them. Both lists and their sha256 were written before any replay into these environments.
- O noise floor (20 seeds): agreement 20/20 (7 pass/pass, 13 fail/fail), median wall time 91 s.

## Arms

- `o`: O's own trial in its own environment, the noise floor; 1,092 seeds.
- `r1v`: verbatim instruction, reconstructed environment; 1,092 seeds. This is the environment-fidelity arm.
- `r1`: TU-rewritten instruction; first tranche of 300 seeds (`r1_tranche_300.txt`), then the other 792 (`r1_rest_792.txt`, sha256 ea265889…) after the eval check. It mostly shows instruction loss.
- Phase 2, the positive control (TU Table 5). O's recordings, on the 200 vacc seeds (`r1_vacc_200.txt`), are replayed into degraded environments and graded with the official tests. Expected: `o_e0` < `o_completed` < `o`.
  - `o_e0`: plain ubuntu:24.04 plus the stage-1 E0 workspace, materialized exactly as completion started.
  - `o_completed`: the completed reconstructed environment (`runs/pipeline/rerun_cc/seeds/<seed>`), rebuilt with the pipeline's builder `pipeline.cc.rebuild_image` (exact, or an install replay where the completion agent installed packages) under `mtu-rtrecon:<seed>` and removed after its trial.
  - The grader runs the official `test.sh`, preceded by a bootstrap that installs python3 and pip only when they are missing. It is a no-op on original images and is recorded in `verifier/bootstrap.txt`.
  - The bootstrap can only lift a degraded environment, so it works against the expected ordering. The summary reports how often it installed something per arm, and the phase-2 pass rates both overall and restricted to trials where it was a no-op.

## Fixed rules (decision 2026-11-26)

These were fixed after the 20-seed O pilot and before any R1v or R1 replay existed.

- **Divergence signal.** `transcript_similarity` is the multiset Jaccard of all observation lines, live vs replay, after removing run-specific noise:
  - hostnames, ls dates, tempfile names and hex ids are masked;
  - every digit run becomes 0;
  - heredoc continuation echoes are dropped.

  The per-turn `first_divergence_turn` stays in the records but is noisy. Even on O it fires for 17 of 20 seeds, because of output shifting between turns, Terminus' screen/incremental capture switch, timings, and apt mirror order.
- **diverged** = `transcript_similarity` below the 5% quantile of O's `transcript_similarity` over the FULL O run (`summarize.DIVERGED_Q`). On the pilot alone this is 0.894, from 20 seeds.
- **Similarity bins:** [0, .8), [.8, .9), [.9, .95), [.95, 1].
- **Grade kinds**, which separate test-harness failures from solution failures:
  - `tests_ran`;
  - `collection_error`: `test_outputs.py` could not be collected, e.g. it imports a module or path missing from the environment;
  - `no_pytest_run`: the grader never reached pytest.
- **Outcome classes and re-runs**, as `vm/eval/README.md`:
  - `ok` is final;
  - `suspect` is re-run once and the second result is kept;
  - `infra` is re-run up to 3 times, then the item is unresolved and not scored.

  Live trials without a verifier result (3 O trials hit `VerifierTimeoutError`) are never scored.

## Pilot (20 O seeds, 2026-11-26)

- Agreement with the live reward was 20/20: 6 pass/pass and 14 fail/fail.
- 0 infra, 0 suspect, 0 exhausted.
- Rejected turns re-rejected identically, in 2 of 2 recordings.
- Wall time per trial: median 90 s, mean 119 s.

## Running

The full run is paired: O and R1v back to back per seed, in a fixed shuffled order that is written to `order_<seed>.txt`. Then R1, then phase 2.
```
nohup vm/.venv-harbor/bin/python -I analysis/replay_transfer/run.py --arms o,r1v --seeds all --order-seed 20261127 \
    -n 4 --load1-max 8 > runs/analysis/replay_transfer/run_o_r1v.log 2>&1 &
echo $! > runs/analysis/replay_transfer/run.pid
vm/.venv-harbor/bin/python -I analysis/replay_transfer/run.py --arms r1 --seeds runs/analysis/replay_transfer/r1_tranche_300.txt --order-seed 20261128 -n 4 --load1-max 8
vm/.venv-harbor/bin/python -I analysis/replay_transfer/run.py --arms o --env e0 --seeds runs/analysis/replay_transfer/r1_vacc_200.txt -n 4
vm/.venv-harbor/bin/python -I analysis/replay_transfer/run.py --arms o --env completed --seeds runs/analysis/replay_transfer/r1_vacc_200.txt -n 4 \
    --load1-max 8 --disk-min-gb 28 --solo-seeds runs/analysis/replay_transfer/phase2_heavy_seeds.txt
vm/.venv-harbor/bin/python -I analysis/replay_transfer/run.py --arms o,r1v --status
python3 -I analysis/replay_transfer/summarize.py
python3 -I analysis/replay_transfer/paired.py
```

Control files in `runs/analysis/replay_transfer/`:
- `concurrency`: an integer that overrides `-n` live;
- `--load1-max N`: start nothing new while load1 ≥ N. The load at each launch is logged in `launches.jsonl`;
- `--disk-min-gb N`: start nothing new while free disk is below N GB. `--solo-seeds FILE`: those seeds (whose tests or recordings install torch/tensorflow, about 10 GB of writable layer each) run alone;
- `PAUSE`: start nothing new;
- `STOP`: interrupt and tear down.

Alternatively stop with `kill -TERM <pid>`. A restart resumes. Nothing is pruned: trial images go with Harbor's `down --rmi local`, and any leftovers and `mtu-rtrecon:*` are removed by exact name, after checking label `mtu=1`.
