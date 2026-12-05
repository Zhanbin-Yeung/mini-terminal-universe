# Run configuration of the model stages

The five model stages run in Claude Code: intent recovery, completion, the sufficiency judge, Single-WS and the verifier. Code: `pipeline/cc/` (`executor.py`, `stages.py`, `rerun.py`). Run outputs go to `runs/pipeline/rerun_cc/`, which is not in the repository.

## Executor
- **Claude Code.** Version 2.1.126, native binary.
  - It is bind-mounted read-only into a stage container. For completion, whose container is committed as the environment image, it is copied in instead and removed before the commit; a check confirms no trace is left.
  - The expected path is in the `pipeline/cc/executor.py` docstring.
- **Model.** Every model variable points to DeepSeek's `deepseek-flash` (V4.1-Flash):
  - opus, sonnet and main use `deepseek-flash[1m]`, so the window is not capped at 200k;
  - haiku and subagent use `deepseek-flash`.
- **Effort.** `CLAUDE_CODE_EFFORT_LEVEL=max`.
- **Compaction.** `CLAUDE_CODE_AUTO_COMPACT_WINDOW=256000` (TU's 256k window) with `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE=74.5763`, so Claude Code compacts at 176,000 tokens, TU's threshold.
- **Limits.**
  - `--max-turns 500`;
  - a 4 h wall clock per stage run;
  - `CLAUDE_CODE_MAX_OUTPUT_TOKENS=65536`.
- **Disallowed tools.** WebFetch, WebSearch, AskUserQuestion, EnterPlanMode, ExitPlanMode.
- **Sampling.** Claude Code's defaults: no temperature, top_p or top_k is sent, and thinking is "adaptive".

## API access
- **Proxy.** Stage containers reach DeepSeek through a host-side proxy, `pipeline/cc/proxy.py`, at `172.17.0.1:18765` on Docker's default bridge, using a dummy token. The API key stays on the host and never enters a container.
- **Usage log.** The proxy logs every call with token counts and `est_usd`, which is peak-aware (`docs/pricing.md`). These logs are the cost record.
- **Spend cap.** `--stop-usd` makes the proxy refuse calls once the cap is reached.

Start command (`pipeline/cc/proxy.py --help` lists every option):

```
python3 -I pipeline/cc/proxy.py --env .env --token-file runs/pipeline/rerun_cc/_cc/token \
    --log runs/pipeline/rerun_cc/proxy_usage.jsonl --sock <socket path> --stop-usd 160
```

## Prompts
- **Source.** TU's prompt boxes, taken verbatim from the paper PDF (`references/terminal-universe/prompts/tu_boxes/`). Each box is sent whole as the user message, with no system prompt.
- **Additions.**
  - The verifier gets a query block: `RUNTIME INPUT\n<query>\n{query}\n</query>\n`.
  - Intent recovery and the verifier get one JSON re-emit turn if their answer does not parse (`executor.REEMIT_PROMPT`).
- **Completion and the judge** receive the verbatim user request of the trajectory (see `docs/paper_deviations.md`).

## Stage containers
All stage containers are based on ubuntu:24.04, with the network on (Docker's default bridge, so no new networks are created).

| stage | starting image | resources |
|---|---|---|
| intent recovery | the replayed workspace | 1 CPU / 2 GB |
| completion | the replayed workspace | 2 CPU / 4 GB |
| judge, Single-WS, verifier | the completed image | 1 CPU / 2 GB each |

## Seeds and scope
- **Seed rule.** 1,100 seeds that pass the content-only seed rule: at least 5 files and 100 lines, counting only files whose content the trajectory shows.
  - The seeds are stratified by subset and domain.
  - 748 of them come from the first seed draw, which kept only those passing the rule.
  - 352 top-up seeds were drawn in the same strata, with held-out tasks excluded (`pipeline/select_topup.py`, RNG 20261201).
- **New tasks.** Single-WS, the verifier and the new-task re-solves run only on the seeds with u < 0.5 (`pipeline/m3_subset.py`), 549 in all.
- **Driver.** `python -m pipeline.cc.rerun run --seeds runs/pipeline/rerun_cc/full_seeds.txt --budget 185` is resumable, and `dryrun` checks the wiring without API calls.
- **Final records.**
  - `runs/pipeline/rerun_cc/sufficient_seeds.txt` lists the 1,096 seeds judged sufficient.
  - `final_results.jsonl` holds one record per seed.
  - Two empty judge answers were re-judged once, and the second verdict is final. Two answers with prose before the JSON were recovered by the parser's fenced-block fallback (`pipeline/tests/test_cc_parse.py`).
  - Four seeds hit the 4 h limit in intent recovery. They count as yield loss.
