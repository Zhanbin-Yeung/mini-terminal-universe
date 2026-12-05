# Training-distribution check T2 (c2) with its same-condition reference (c2r): registered contrasts (post-hoc diagnostic)

300 tasks, k=1. o_v2c (c2) against o_v2 re-run under e1's settings one model at a time (c2r, the primary reference), and against o_v2 and base_nothink from e1. Task bootstrap, 10000 resamples, seed 0, 95% percentile interval. Completed = ended by the agent itself (not AgentTimeout, not turn cap).

Training: o_v2: 1,092 rows, 138 optimizer steps, 36,086,774 input tokens, 14,249 s; o_v2c: 1,379 rows, 174 optimizer steps, 45,140,254 input tokens, 18,075 s

## Serving checks (computed before any contrast)

| round | matched requests | median output tok per LLM-second | median request s |
|---|---|---|---|
| c2 | 9926 | 44.36 | 7.60 |
| c2r | 11176 | 45.75 | 7.08 |

c2 vs c2r: Ratios c2/c2r: tok/s 0.970, duration 1.073; tolerance +-5%: OUTSIDE; every contrast is also reported with c2r's budget shortened to 873 s.

| round | matched requests | median output tok per LLM-second | median request s |
|---|---|---|---|
| c2 | 9926 | 44.36 | 7.60 |
| e1 | 10428 | 39.57 | 7.81 |

c2 vs e1: Ratios c2/e1: tok/s 1.121, duration 0.972; tolerance +-5%: OUTSIDE; every contrast is also reported with c2's budget shortened to 803 s.

| round | matched requests | median output tok per LLM-second | median request s |
|---|---|---|---|
| c2r | 11176 | 45.75 | 7.08 |
| e1 | 10428 | 39.57 | 7.81 |

c2r vs e1: Ratios c2r/e1: tok/s 1.156, duration 0.906; tolerance +-5%: OUTSIDE; every contrast is also reported with c2r's budget shortened to 778 s.

## Per row (900 s)

| row | trials | completed | pass (verifier) | pass (timeout=0) | AgentTimeout | other exceptions | median turns | summarized share | over-length share | parse-fail / turn |
|---|---|---|---|---|---|---|---|---|---|---|
| o_v2c (c2) | 300 | 0.550 | 0.200 | 0.170 | 135 | {'VerifierTimeoutError': 1} | 28 (p90 58) | 0.543 | 0.173 (52/300) | 0.0116 (106/9142) |
| o_v2 (c2r) | 300 | 0.547 | 0.213 | 0.173 | 136 | - | 27 (p90 67) | 0.547 | 0.233 (70/300) | 0.0073 (75/10334) |
| o_v2 (e1) | 300 | 0.517 | 0.207 | 0.183 | 145 | - | 27.5 (p90 65) | 0.570 | 0.207 (62/300) | 0.0100 (97/9684) |
| base_nothink (e1) | 300 | 0.677 | 0.220 | 0.207 | 97 | {'VerifierTimeoutError': 1} | 21 (p90 55) | 0.450 | 0.023 (7/300) | 0.0024 (20/8499) |

Completion and pass by whether the trial summarized (descriptive; summarizing is itself an outcome).

| row | summarized | trials | completed | pass (verifier) |
|---|---|---|---|---|
| o_v2c (c2) | yes | 163 | 0.184 | 0.104 |
| o_v2c (c2) | no | 137 | 0.985 | 0.314 |
| o_v2 (c2r) | yes | 164 | 0.177 | 0.116 |
| o_v2 (c2r) | no | 136 | 0.993 | 0.331 |
| o_v2 (e1) | yes | 171 | 0.152 | 0.094 |
| o_v2 (e1) | no | 129 | 1.000 | 0.357 |
| base_nothink (e1) | yes | 135 | 0.319 | 0.081 |
| base_nothink (e1) | no | 165 | 0.970 | 0.333 |

## Contrasts at 900 s

| contrast | completed | pass (verifier) | pass (timeout=0) |
|---|---|---|---|
| o_v2c (c2) - o_v2 (c2r) [primary on completion] | +0.3 [-5.0, +5.7] pts | -1.3 [-6.0, +3.3] pts | -0.3 [-4.7, +4.0] pts |
| o_v2c (c2) - o_v2 (e1) | +3.3 [-2.3, +9.0] pts | -0.7 [-5.3, +3.7] pts | -1.3 [-5.7, +3.0] pts |
| o_v2c (c2) - base_nothink (e1) [cross-round] | -12.7 [-18.3, -7.0] pts | -2.0 [-6.7, +2.7] pts | -3.7 [-8.0, +0.7] pts |
| o_v2 (c2r) - base_nothink (e1) [cross-round] | -13.0 [-18.3, -7.3] pts | -0.7 [-5.3, +4.0] pts | -3.3 [-7.3, +0.7] pts |
| o_v2 (e1) - base_nothink (e1) | -16.0 [-22.0, -10.0] pts | -1.3 [-6.0, +3.3] pts | -2.3 [-6.7, +2.0] pts |
| o_v2 (c2r) - o_v2 (e1) [test-retest] | +3.0 [-2.7, +8.7] pts | +0.7 [-4.0, +5.3] pts | -1.0 [-5.0, +3.0] pts |

## Contrasts at the speed-matched budget (only between rounds whose serving check is outside +-5%; the faster round cut at B, the other at 900 s)

| contrast | cut | completed | pass (verifier) | pass (timeout=0) |
|---|---|---|---|---|
| o_v2c (c2) - o_v2 (c2r) [primary on completion] | c2r at 873 s | +0.3 [-5.0, +5.7] pts | +2.7 [-2.0, +7.3] pts | -0.3 [-4.7, +3.7] pts |
| o_v2c (c2) - o_v2 (e1) | c2 at 803 s | +1.7 [-4.0, +7.3] pts | -4.3 [-8.3, -0.3] pts | -2.0 [-6.3, +2.3] pts |
| o_v2c (c2) - base_nothink (e1) [cross-round] | c2 at 803 s | -14.3 [-20.0, -8.7] pts | -5.7 [-10.3, -1.3] pts | -4.3 [-8.7, +0.0] pts |
| o_v2 (c2r) - base_nothink (e1) [cross-round] | c2r at 778 s | -15.0 [-20.7, -9.3] pts | -5.3 [-9.7, -1.0] pts | -4.0 [-8.3, +0.0] pts |
| o_v2 (c2r) - o_v2 (e1) [test-retest] | c2r at 778 s | +1.0 [-4.7, +6.7] pts | -4.0 [-8.3, +0.3] pts | -1.7 [-6.0, +2.7] pts |

## Test-retest: o_v2 c2r - o_v2 e1 (descriptive)

Same adapter and settings, a different round and serving mix (c2r: one model in flight on 2 GPUs; e1: 9 rows on 3 GPUs). Completion +3.0 [-2.7, +8.7] pts, pass (verifier) +0.7 [-4.0, +5.3] pts, over-length share +2.7 [-3.3, +8.7] pts; serving ratio c2r/e1 tok/s 1.156, duration 0.906. This is the project's first same-model, same-setting repeat across rounds and serving configurations.

## Near-replicate reading (descriptive)

o_v2c is a near-replicate of O (a new teacher sample under different context settings plus a new training run). On pass (verifier): o_v2c - o_v2 (c2r) -1.3 [-6.0, +3.3] pts; o_v2c - Base -2.0 [-6.7, +2.7] pts beside o_v2 (c2r) - Base -0.7 [-5.3, +4.0] pts (both cross-round, Base from e1) and o_v2 - Base within e1 -1.3 [-6.0, +3.3] pts. This is the project's first look at how far an arm moves across a data redraw plus a training run.

## Wording (amendment 2026-12-01 ~02:30Z, applied mechanically; primary reference c2r per ~07:30Z)

- primary (vs c2r): Adding the summary handoffs the teacher produces under the eval's context settings (10% of trials) did not reduce non-termination. Whether longer teacher trajectories would is not tested.
- beside (vs e1): Adding the summary handoffs the teacher produces under the eval's context settings (10% of trials) did not reduce non-termination. Whether longer teacher trajectories would is not tested.
- primary (vs c2r), speed-matched: Adding the summary handoffs the teacher produces under the eval's context settings (10% of trials) did not reduce non-termination. Whether longer teacher trajectories would is not tested.
- beside (vs e1), speed-matched: Adding the summary handoffs the teacher produces under the eval's context settings (10% of trials) did not reduce non-termination. Whether longer teacher trajectories would is not tested.

T1 showed the teacher's turn count does not change under the eval's settings (median 9 -> 9), so cause (3) (short teacher trajectories) is not manipulated. Pass-rate differences are bounds only.
Caveats: post-hoc; c2 and c2r ran on different hours and replica counts (c2r on 2 GPUs while o_v2c trained on the third; c2 on 3); e1 a different day (load, network); beside replay.
