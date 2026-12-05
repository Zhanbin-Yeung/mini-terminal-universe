# Pitfalls

Engineering pitfalls hit during the project, with their fixes (found 2026-11-24/25). Check this list before debugging anything similar.

**Harbor 0.25**
- The ATIF trace exporter rewrites outputs as `Analysis:…<tool_call>`. SFT data must come from `--ak store_all_messages=true` → `result.json` `agent_result.metadata.all_messages` (raw JSON).
- A hosted_vllm model requires `model_info`. Without it, the run hard-fails at start despite the warning-like text. This is in `vm/harbor_run.sh`.
- Trial dir names are truncated. Match trials to dataset entries by the basename of `task_id.path` in `result.json`, NOT by `task_name`. For O, the entry is a seed-key symlink while `task_name` is the original task's name; matching by `task_name` stalled an O batch on 2026-11-25.
- The chunk-end `__env-main` cleanup must be scoped to that chunk's own trials. Eval images inherit `mtu=1` from mtu-base too.
- A job can be resumed with `harbor job resume -f CancelledError`.
- Loading the whole `.env` let Terminus-2 pick up `OPENAI_BASE_URL`/`OPENAI_API_KEY` belonging to another provider. Always go through `vm/harbor_run.sh`, which uses `env -i`.
- With summarization off, a context overflow raises an error and ends the trial. It does not trim history.
- The default network is public for both the agent and verifier phases.

**vLLM 0.32**
- The reasoning field is `reasoning`, in and out. A history `reasoning_content` gets dropped, so the custom agent `pipeline/harbor_agents/mtu_terminus2.py` puts think inline in content.
- It accepts `{% generation %}` tags.
- **It silently does NOT apply our PEFT LoRA adapter** (found 2026-11-25). It logs "Loaded new LoRA adapter", yet logprobs are identical to base. The cause is a key-name mismatch: text-only `model.layers` versus `Qwen3_5ForConditionalGeneration`'s `language_model.layers`. FIXED 2026-11-25: serve only `<run>/adapter_vllm`, produced by `gpu/sft/convert_adapter_vllm.py` (train.py writes it automatically). serve_vllm.sh refuses raw adapters. Verified with `gpu/sft/verify_adapter.py`: vLLM-vs-HF diff 0.030, below the 0.038 base noise floor. LoRA inference in vLLM is not bit-deterministic (run-to-run diff of about 0.01–0.02).
- A chat_template_kwargs `enable_thinking: true` sent per request overrides the server's no-think default, so a thinking-off eval client must not send it.
- Training: `train.py` aborts on any example of 40,960 tokens or more (`MAX_LENGTH`), so the exporter truncates to ≤ 40,959.
- **Slow requests can come from the VM↔GPU ssh tunnel, not the GPUs** (found 2026-11-29). In the p1h window of 22:40–01:40 SGT, the proxy's median request time doubled (7–8 s → ~15 s) and `/v1/models` probes timed out at 10 s. Yet the engine's own 10 s log line ("Avg generation throughput", "Running") showed per-stream decode unchanged at ~48 tok/s, with fewer requests in flight. Requests were stuck in transit.
  - The tunnel costs ~0.38 s per round trip at baseline; locally `/v1/models` takes ~2 ms. It congests in the evening peak.
  - Diagnose by comparing proxy durations with engine-side gen/s ÷ running in `vllm_*.log` on the GPU server, and by timing `/v1/models` through the tunnel ports against the same call on the server.

**DeepSeek API**
- Models: `deepseek-flash` and `deepseek-v4-pro`. Max output is ≥65,536.
- `thinking: {"type":"disabled"}` turns thinking off. `reasoning_effort` barely shortens the long turns.
- Flash thinks 10–15× more than V3.2.
- Compute cost from call logs and Harbor's per-trial usage (`docs/pricing.md`).
- Peak pricing is 2×.

**Training**
- At 32k the logits OOM; Liger fused CE is required. The causal-conv1d torch fallback costs only about 4%.
- transformers 5.24 treats `warmup_steps < 1` as a ratio.

**Shared VM**
- Another project's `pkill` killed our Harbor runs once. Stop jobs by PID only, never with `pkill -f`.
- `pgrep -f` matches its own wrapper shell. Wait on PIDs instead.
- A case-insensitive grep on image names deleted the `mtu-recon-keep` tags. Clean up only images that carry label `mtu=1` and end in the `__env-main` suffix.

- Disk: on a shared Docker host, never run container, volume or system prune. For the build cache, `docker builder prune --filter until=24h` freed almost nothing because the cache was young; a full `docker builder prune -f` freed about 17 GB on 2026-11-25.

**Completion / Single-WS / verifier**
- The completion agent may search the web for the task's code (it once searched sourcegraph). Its fetches are recorded as `web_fetches` and reviewed in the leak audit (`docs/data_analysis.md` §1.4).
- The completion agent may "repair" original generator artifacts (e.g. base64 text named `.tar.gz`). Changes to fully seen files are recorded as `modified_full_files` and reviewed in the same audit.
- Single-WS sometimes returns `[{"task":…}]` or a `[json]` prefix; the parser is now lenient.
- In the verifier check, `.pyc` files falsely triggered "tests modified /app" (fixed with PYTHONDONTWRITEBYTECODE and an exclusion).

**Sizes**
- A completed recon image is about 0.75 GB median, so images are deleted after use and only `app.tar` + `setup.sh` are kept. `pipeline/cc/rebuild_image.py` rebuilds one when needed.
- VM↔GPU scp runs at about 5 MB/s.

**Docker network pool**
- Docker's default address pools give about 31 networks. Harbor uses 1 network and 2 containers (main + egress sidecar) per trial, so the pool caps concurrent trials. Widening it means adding `default-address-pools` to `/etc/docker/daemon.json` and restarting Docker, which affects every container on the host.

**Sandbox output truncation**
- `Sandbox.exec` cuts output over 16,000 chars out of the middle, which is intended for agent observations. Any code that PARSES exec output must read in full (`max_chars=10**9`). `check_suite` (now in `pipeline/suite_check.py`) read the junit report through it and silently lost testcases: 17.6 KB reports, still well-formed XML. That produced false "red-set mismatch" failures. Fixed 2026-11-25, with a guard that fails the suite if the junit testcase count ≠ pytest's summary count.
