# Deviations from the TU and NVIDIA papers

Verified against `references/` (TU 2609.04148, NVIDIA 2602.21193). This page describes the pipeline and evaluation reported in `docs/final_report.md`.

**TU details we follow:**
- The B.1 completion prompt exists only in the PDF. The judge prompt sits under B.3. We send each TU prompt box verbatim from the PDF (`references/terminal-universe/prompts/tu_boxes/`).
- Every model-driven stage runs inside the Claude Code scaffold (TU §3.3, footnote at l.414 of the .txt).
- Intent Recovery output: only `core_objective` becomes the instruction (C.1). The other fields are metadata, so R1 instructions lose output paths and formats.
- Intent Recovery is NOT verifier-filtered (Appendix D). Our verifier on intent tasks only measures accuracy, on 200 sampled tasks (174 suites accepted; results in `docs/final_report.md` §4, C6).
- Single-WS: 5 candidates, keep 1 random valid one per env.
- Table 10: doubling the data through queries on the same envs gives 53.2 → 53.8, which is noise. Expect R1+ ≈ R1.
- Verifier contract: ≥1 red test, preservation tests pass, no skip/xfail, ≤18 tests, one `test_outputs.py`. We enforce it in code.
- Seed filter: the final workspace has ≥5 files and ≥100 lines. We count only files whose content the trajectory shows, which keeps 39.6% of the corpus (TU keeps 32.9% of LFM2-Terminal, Table 12).
- Completion runs in a standard ubuntu:24.04 container with network access (TU §3.1).
- Training rows are not success-filtered (TU §6.1; NVIDIA Table 7).
- Over-length trajectories are truncated, not dropped (NVIDIA).
- 2 training epochs (both papers).

**Budgets (TU Table 20 vs NVIDIA §5.5):**

| | context | turn max | summarize at | think | history think | train len |
|---|---|---|---|---|---|---|
| NVIDIA | 40,960 | 8,192 | 32,960 | on | off | 32,768, truncated |
| TU | 256k | 65,536 | 176k | on | on | 256k (27B) |
| **Ours** | 40,960 | 8,192 | 32,960 at eval; off for the teacher re-solves | off (no-think teacher and students) | n/a | 40,960, truncated at the last complete turn |

A no-think teacher with non-thinking students departs from both papers.

**Departures in the pipeline and evaluation:**
- **Pipeline model.**
  - TU runs every stage with Qwen3.7-Max (xhigh).
  - We run every stage with `deepseek-flash` (V4.1-Flash) at effort max in Claude Code 2.1.126.
  - Sampling is left at Claude Code's defaults.
  - Data-quality numbers (sufficiency, the task audit, leaks) describe this executor, not TU's as published.
- **Text in completion's `<ORIGINAL_INSTRUCTION>` slot and given to the judge: the verbatim user request.**
  - TU B.1 calls it the "recovered request", but the slot is named ORIGINAL_INSTRUCTION, and TU l.382 says a single-round trajectory's sole user request defines the task.
  - This is our reading. It is also why our sufficiency (99.6%) is not comparable to TU's 93.5%.
- **Teacher.**
  - V4.1-Flash with thinking disabled, not Qwen3.7-Max.
  - The scaffold is Harbor's Terminus-2 (JSON), not Claude Code, so the teacher writes in the format the eval parses and NVIDIA's data uses.
  - The teacher re-solves ran with summarization off and no context cap (the MtuTeacherTerminus2 default), so no training row contains a summary handoff. A post-hoc round (T2/c2) trained on teacher data with handoffs; it changed nothing (`docs/final_report.md` §8).
- **Student and scale.**
  - Qwen3.5-4B with LoRA r64 on one GPU per run. TU uses 27B and NVIDIA 8B–32B, both with full fine-tuning.
  - About 1.1k rows per arm, against TU's 35.8k and NVIDIA's 83k–264k.
  - 1,100 seeds in all. New tasks ran on the u < 0.5 half: 549 seeds, of which 547 were judged sufficient.
- **Hyperparameters.** The papers' optimizer numbers are for full fine-tuning and are not copied. Our recipe is in `docs/final_report.md` §2.4: lr 1e-4, not tuned.
- **Eval sampling.**
  - Thinking off, with temperature 0.7, top_p 0.8 and top_k 20. TU Table 20 lists 0.6 / 0.95 / 20 with thinking on.
  - presence_penalty 0, as in the papers, which list none. The Qwen3.5-4B card's non-thinking setting uses 1.5. A post-hoc round (pp1) measured 1.5: fewer over-length replies, the same pass rate.
- **Benchmark.**
  - 600 held-out NVIDIA tasks, k=1, at NVIDIA's per-task 900 s. O vs R1 needs the original environments, which only NVIDIA's tasks have.
  - TU reports TB2.1 at a 4 h wall clock, 6 runs. TB2.1 was conditional on a student beating Base, and did not run.
  - A post-hoc check ran 150 tasks at TU's 4 h and 500 turns.
- **Eval serving.** Three identical vLLM replicas with 24 trials in flight. The papers do not state theirs.
- **Not done:** Cross-WS and multi-round tasks (scope).
