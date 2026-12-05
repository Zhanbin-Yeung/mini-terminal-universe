# Presence-penalty check (pp1): registered contrasts (post-hoc diagnostic)

300 tasks, k=1, each _pp row (pp1, presence_penalty 1.5: the card's non-thinking general-task setting) against the same row's e1 run (presence_penalty 0, as in the papers); task bootstrap, 10000 resamples, seed 0, 95% percentile interval. Completed = ended by the agent itself (not AgentTimeout, not turn cap).

## Serving check (computed before any contrast)

| round | matched requests | median output tok per LLM-second | median request s |
|---|---|---|---|
| pp1 | 24849 | 46.98 | 5.22 |
| e1 | 19441 | 39.24 | 6.69 |

Ratios pp1/e1: tok/s 1.197, duration 0.781; tolerance +-5%: OUTSIDE; every contrast is also reported with pp1's budget shortened to 752 s.

## Per row (900 s)

| row | trials | completed | pass (verifier) | pass (timeout=0) | pass given completion | AgentTimeout | other exceptions | over-length share | parse-fail / turn |
|---|---|---|---|---|---|---|---|---|---|
| o_v2_pp | 300 | 0.590 | 0.213 | 0.193 | 0.328 | 123 | - | 0.037 (11/300) | 0.0134 (178/13263) |
| o_v2 | 300 | 0.517 | 0.207 | 0.183 | 0.355 | 145 | - | 0.207 (62/300) | 0.0100 (97/9684) |
| base_nothink_pp | 300 | 0.650 | 0.233 | 0.207 | 0.318 | 105 | {'VerifierTimeoutError': 1} | 0.013 (4/300) | 0.0036 (36/10053) |
| base_nothink | 300 | 0.677 | 0.220 | 0.207 | 0.305 | 97 | {'VerifierTimeoutError': 1} | 0.023 (7/300) | 0.0024 (20/8499) |

## Contrasts at 900 s

| contrast | completed | pass (verifier) | pass (timeout=0) |
|---|---|---|---|
| O_pp - O (primary on completion) | +7.3 [+1.3, +13.3] pts | +0.7 [-3.7, +5.0] pts | +1.0 [-3.3, +5.3] pts |
| Base_pp - Base | -2.7 [-7.3, +2.3] pts | +1.3 [-2.7, +5.3] pts | +0.0 [-3.7, +3.7] pts |
| (O_pp - Base_pp) - (O - Base) | +10.0 [+2.3, +17.7] pts | -0.7 [-6.3, +5.0] pts | +1.0 [-4.7, +6.7] pts |
| O - Base (e1) | -16.0 [-21.7, -10.0] pts | -1.3 [-6.0, +3.3] pts | -2.3 [-6.7, +2.0] pts |
| O_pp - Base_pp (pp1) | -6.0 [-11.3, -0.7] pts | -2.0 [-6.7, +2.3] pts | -1.3 [-5.3, +3.0] pts |

| pass given completion | difference |
|---|---|
| O_pp - O | -2.7 [-10.3, +4.8] pts |
| Base_pp - Base | +1.3 [-4.4, +6.7] pts |

| descriptive difference | parse-fail per turn | over-length share |
|---|---|---|
| O_pp - O | +0.0034 [-0.0037, +0.0113] | -17.0 [-22.3, -11.7] pts |
| Base_pp - Base | +0.0012 [-0.0012, +0.0036] | -1.0 [-3.0, +1.0] pts |

## Contrasts at the speed-matched budget (pp1 cut at 752 s, the other round at 900 s)

| contrast (pp1 at 752 s) | completed | pass (verifier) | pass (timeout=0) |
|---|---|---|---|
| O_pp - O (primary on completion) | +4.7 [-1.7, +11.0] pts | -2.0 [-6.3, +2.3] pts | +0.3 [-3.7, +4.7] pts |
| Base_pp - Base | -6.3 [-11.3, -1.3] pts | -2.0 [-6.0, +1.7] pts | -0.7 [-4.3, +3.0] pts |
| (O_pp - Base_pp) - (O - Base) | +11.0 [+3.3, +18.7] pts | +0.0 [-5.7, +5.7] pts | +1.0 [-4.3, +6.7] pts |
| O - Base (e1) | -16.0 [-22.0, -10.0] pts | -1.3 [-6.0, +3.3] pts | -2.3 [-6.7, +2.0] pts |
| O_pp - Base_pp (pp1) | -5.0 [-10.7, +0.3] pts | -1.3 [-5.3, +2.7] pts | -1.3 [-5.7, +2.7] pts |

| pass given completion (pp1 at 752 s) | difference |
|---|---|
| O_pp - O | -2.3 [-10.0, +5.2] pts |
| Base_pp - Base | +2.1 [-3.4, +7.8] pts |

## Wording (amendment 2026-12-01 ~02:30Z, applied mechanically)

A presence penalty of 1.5 mitigates the trained model's non-termination by 7.3 points [1.3, 13.3]. Eval sampling mitigates a substantial part of the completion deficit: the O - Base completion gap changes by +10.0 [+2.3, +17.7] pts.

At the speed-matched budget: The trained model's non-termination is not changed by a presence penalty of 1.5, which in vLLM penalises repetition inside one reply only.

Completion is read beside pass and pass-given-completion: completion also rises if the agent declares completion earlier. Between two pp=0 rounds the completion gap change moved +12.0 [+1.3, +22.7] at n=150 with no change of setting. Pass-rate differences are bounds only.

pp2 trigger: (a) primary completion CI lower bound +1.3 > 0: True; (b) verifier-pass gap change point estimate -0.7 > 0: False -> NOT triggered.

Caveats: post-hoc; a different day from e1 (load, network); same server type, 3 replicas at 8 each as e1, but pp1 has 2 rows in flight where e1 had 9; beside replay.
