# T1: teacher under the student eval's context settings (post-hoc diagnostic, descriptive)

300 e1 tasks, k=1, V4.1-Flash with thinking disabled. r1c adds summarization (threshold 8,000), Qwen token count, max input 40,960 and max_tokens 8,192. The teacher decodes through the API, so its speed under the 900 s clock differs from the students'.

| arm | completed | pass (verifier) | pass (timeout=0) | AgentTimeout | other exceptions | turns median (p90) | summarized | over-length replies (trials) | median agent s | cost USD, Harbor list | cost USD, peak-aware |
|---|---|---|---|---|---|---|---|---|---|---|---|
| r1 (reference) | 1.000 | 0.367 | 0.367 | 0 | {'VerifierTimeoutError': 1} | 9 (21) | 0 (0.0%) | 15 (15) | 46 | 1.82 | 1.82 |
| r1c (student context) | 1.000 | 0.343 | 0.343 | 0 | {'VerifierTimeoutError': 1} | 9 (22) | 31 (10.3%) | 19 (18) | 51 | 2.05 | 2.05 |

Paired over tasks, r1c - r1, 10,000 task bootstrap resamples, seed 0, 95% percentile interval:

| measure | difference |
|---|---|
| completed | +0.0 [+0.0, +0.0] pts |
| pass (verifier) | -2.3 [-6.3, +1.7] pts |
| pass (timeout=0) | -2.3 [-6.3, +1.7] pts |

Pass with and without summarization (r1c). Which trials summarize is not random (long trials do), so the same tasks' r1 pass rate is shown beside each group:

| r1c group | tasks | r1c pass | r1 pass, same tasks | r1c completed | r1c median turns |
|---|---|---|---|---|---|
| at least one summarization | 31 | 0.097 | 0.161 | 1.000 | 27 |
| none | 269 | 0.372 | 0.390 | 1.000 | 8 |

Handoffs in r1c: 42 (Harbor's count, failed attempts included); trials with a completed one: 31.

Output cap: r1 15 over-length replies (cut off and asked again), r1c 19. r1 sent no max_tokens, yet it was cut off too: no recorded turn of either arm exceeds 8,192 completion tokens and the cut-off replies are 29,000-39,000 characters, so the API's default limit evidently was about the same (inference). The 8,192 setting therefore barely differs between the arms. The re-ask message names the harness's limit (393,216 tokens in r1, 40,960 in r1c, as for the students), not the cap that bound. The training export masks the cut-off turns (mark_rejected).

Cost is Harbor's per-trial figure at list price; peak-aware cost doubles trials whose agent starts in a weekday peak window (docs/pricing.md). Trials without a cost: r1 0, r1c 0. Completed = ended by the agent itself (a verifier timeout counts as ended).
