# Student evaluation

Evaluates Base and the students on 600 held-out tasks (two rounds of 300). vLLM on the GPU server serves the base
model and every adapter; the VM runs the trials with Harbor. Models are interleaved in time, so host load and drift
hit every row equally. Output: `runs/eval/v2/` (schedules, trials, request logs, scores).

| file | role |
|---|---|
| `rows.json` | eval rows (served model name, agent, sampling, k), the agent settings, the rounds (task lists with sha256, order seeds, per-round overrides) and the registered pairs |
| `schedule.py` | writes an immutable schedule: every (row, task, run) item of one round, shuffled with a fixed seed |
| `drive.py` | runs the items through `harbor trial start`, one process per trial; replicas, concurrency, resume, re-run rules |
| `req_probe.py` | recording proxy in front of a replica: logs each request's model, sampling fields and timing (LLM time per trial) |
| `score.py` | per-trial rows, per-row rates, the task x row matrix, paired bootstrap of the registered pairs, strata, diagnostics |
| `timeout_zero.py` | the primary score beside the AgentTimeout = 0 version |
| `budget.py` | pass rate by agent-time budget (the post-hoc 4 h round p1h) |
| `posthoc_checks.py`, `pp_contrasts.py`, `c2_contrasts.py` | the registered contrasts of the post-hoc rounds pp1 and c2/c2r (serving-speed check, speed-matched budget) |
| `t1_report.py` | the teacher under the students' context settings vs the teacher reference (T1) |
| `supersede.py` | archives attempts by server state only (never by outcome) so the driver re-runs them |
| `common.py` | outcome classes (ok / suspect / infra), the TrialConfig builder, the minimal Harbor environment |

## Rounds (`rows.json` `rounds`)

| round | tasks | rows (k=1) |
|---|---|---|
| e1 | `data/sets/heldout.csv` (300) | base_nothink, o_v2, r1_v2, r1v_v2, r1plus_v2 (headline); s_nothink_v2, base_native, gate_a, gate_f (reference) |
| e2 | `runs/heldout_expand/round2_300.csv` (300 new, `analysis/heldout_round2*.py`) | the 5 headline rows |
| p1h | `data/sets/heldout_posthoc1h_150.csv` (75 per round) | the 5 headline rows, 4 h agent clock, 500 turns |
| pp1 | the e1 tasks | base_nothink_pp, o_v2_pp (presence_penalty 1.5) |
| c2 / c2r | the e1 tasks | o_v2c / o_v2 (same-condition re-run) |
| pp2 | the e1 tasks | registered, conditional on pp1; not triggered |

Within a round every (row, task) item is shuffled under `Random(f"{order_seed}:heldout:{round}")`. Round 1 completes
before round 2 starts. Every join keys by `clean_dir` (two round-2 tasks share a bare task name).

## Rules (identical for every row)
- Sampling per request: thinking-off rows use temperature 0.7, top_p 0.8, top_k 20, min_p 0, presence_penalty 0.
  Base native uses 0.6 / 0.95 / 20 / 0 / 0 with `enable_thinking: true` and the official template. Every row sends
  `max_tokens` 8192 and runs at a 40,960 context.
- Agent timeout: the task's own `timeout_sec` (900 s), unless the round overrides it (p1h: 14,400 s and
  `max_turns` 500); verifier timeouts stay per task.
- Context summarization (`rows.json` `agent_settings`; TU Table 20, Nemotron-Terminal-32B column): Terminus-2
  `enable_summarize=true`, `proactive_summarization_threshold=8000`, so it summarizes when fewer than 8,000 tokens are
  free (more than 32,960 used). The evaluated model writes its own handoff (summary, questions, answers) with the
  row's sampling. Tokens are counted with the Qwen3.5 tokenizer (`qwen_token_count=true`,
  `pipeline/harbor_agents/mtu_terminus2.py`): Harbor's default counter undercounts Qwen3.5 by 4.5-18%. On a hard
  overflow Terminus-2 unwinds the latest turns until 4,000 tokens are free and summarizes. In `trials.csv`,
  `summarizations` is Harbor's count (failed attempts included) and `summarizations_ok` the completed ones.
- Every re-run criterion is **outcome-blind**: decided from harness and verifier artifacts only, never from the
  reward.
  - **ok** (scored as is): a finished trial, including `ContextLengthExceededError`, `AgentTimeoutError`,
    `OutputLengthExceededError` and `TerminalLost`, which score 0 and are never re-run. `TerminalLost` is a tmux send
    failure with positive evidence that the agent destroyed its own terminal (the tmux socket directory is gone, or
    the recorded pane ends with the shell's `logout`); without that evidence a send failure is infra.
  - **suspect**: a verifier exception (`VerifierTimeoutError`, `RewardFileNotFoundError`, `RewardFileEmptyError`,
    `VerifierOutputParseError`, `AddTestsDirError`, `DownloadVerifierDirError`), or no exception and either no
    `verifier/ctrf.json` or a network-error signature in `verifier/test-stdout.txt` before `Running pytest...`. Re-run
    once, whole; the second result is kept, and if it is suspect again the trial scores 0.
  - **infra**: any other exception, or an attempt that never finished (driver stopped, vLLM down, environment start
    failure). Re-run up to 3 times; an item still failing is *unresolved*, and its (round, task, run) is excluded
    from **every** row (`excluded.json`).
- An attempt's name is `<batch>.<row>.<task>.r<run>.a<n>`. Names are never reused.
- Superseding by server state: `supersede.py` archives attempts that overlapped a server condition fixed before
  their outcomes were looked at (too many trials in flight, a load window, or the 2026-11-28 switch from one GPU to
  three replicas, `--started-before`). The scorer reports the primary view without them and, as a sensitivity, with
  them (`--include-superseded`).

## Serving: three replicas
| replica | GPU server | VM tunnel | recording proxy | request log |
|---|---|---|---|---|
| 0 | GPU 0, port 8000 | 18000 (`vm/tunnel.sh start`) | 18001 | `runs/eval/v2/probe/requests.jsonl` |
| 1 | GPU 1, port 8001 | 18010 (`REPLICA=1 vm/tunnel.sh start`) | 18011 | `runs/eval/v2/probe/requests_r1.jsonl` |
| 2 | GPU 2, port 8002 | 18020 (`REPLICA=2 vm/tunnel.sh start`) | 18021 | `runs/eval/v2/probe/requests_r2.jsonl` |

Each replica is started and verified with `GPU=g gpu/restart_eval_vllm.sh` (all adapters loaded at start-up, each
served adapter checked against its adapter check). The driver assigns each trial, row-blind, to the replica with the
fewest of its trials in flight; all its requests go there.

## Commands
```
python -I vm/eval/schedule.py --round e1               # then e2, p1h, pp1, c2, c2r
python -I vm/eval/req_probe.py --port 18001 --upstream http://127.0.0.1:18000 --log runs/eval/v2/probe/requests.jsonl
                                                       # one per replica: 18011 -> 18010, 18021 -> 18020
nohup vm/.venv-harbor/bin/python -I vm/eval/drive.py runs/eval/v2/schedules/heldout_e1.csv -n 24 --max-networks 40 \
    --out runs/eval/v2 --base-url http://127.0.0.1:18001/v1,http://127.0.0.1:18011/v1,http://127.0.0.1:18021/v1 \
    >> runs/eval/v2/drive.log 2>&1 &
echo 8 > runs/eval/v2/concurrency                      # change concurrency live; touch PAUSE / STOP to hold or drain
python -I vm/eval/score.py runs/eval/v2/schedules/heldout_e1.csv runs/eval/v2/schedules/heldout_e2.csv \
    --trials-root runs/eval/v2 --out runs/eval/v2/score/e1e2 \
    --requests runs/eval/v2/probe/requests.jsonl,runs/eval/v2/probe/requests_r1.jsonl,runs/eval/v2/probe/requests_r2.jsonl
python -I vm/eval/timeout_zero.py runs/eval/v2/score/e1e2/trials.csv --out runs/eval/v2/score/e1e2/timeout_zero.md
python -I vm/eval/budget.py runs/eval/v2/score/p1h/trials.csv --primary runs/eval/v2/score/e1e2/trials.csv \
    --out runs/eval/v2/score/p1h/budget
```
The pp1 and c2 contrasts and the T1 report: see the usage lines of `pp_contrasts.py`, `c2_contrasts.py` and
`t1_report.py`. To stop the driver, send it SIGTERM (`kill -TERM <pid>`): it sends SIGINT to each running trial by
PID, so Harbor tears its containers down. A restart resumes from where it stopped.
