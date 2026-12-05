# runs/eval/v2/score/e1e2/trials.csv: verifier reward (primary) and forced stops (AgentTimeout, turn cap) = 0

| row | trials | pass (verifier) | pass (timeout=0) | forced-stop passes | turn-capped |
|---|---|---|---|---|---|
| base_native | 300 | 0.2200 | 0.2067 | 4 | 0 |
| base_nothink | 600 | 0.2467 | 0.2233 | 14 | 0 |
| gate_a | 300 | 0.2000 | 0.1700 | 9 | 0 |
| gate_f | 300 | 0.2233 | 0.1867 | 11 | 0 |
| o_v2 | 600 | 0.2183 | 0.1850 | 20 | 0 |
| r1_v2 | 600 | 0.1833 | 0.1583 | 15 | 0 |
| r1plus_v2 | 600 | 0.2050 | 0.1667 | 23 | 0 |
| r1v_v2 | 600 | 0.1933 | 0.1600 | 20 | 0 |
| s_nothink_v2 | 300 | 0.1700 | 0.1367 | 10 | 0 |
| pooled | 4200 | 0.2076 | 0.1776 | 126 | 0 |

Paired gaps in points, 95% bootstrap CI over tasks (10000 resamples).

| pair | role | tasks | verifier | timeout=0 |
|---|---|---|---|---|
| O - R1v (environment loss) | headline | 600 | +2.5 [-0.7, +5.8] | +2.5 [-0.3, +5.2] |
| O - R1 (full-pipeline loss) | headline | 600 | +3.5 [+0.3, +6.7] | +2.7 [-0.3, +5.8] |
| R1v - R1 (instruction-recovery loss) | headline | 600 | +1.0 [-2.2, +4.2] | +0.2 [-2.7, +3.0] |
| R1+ - R1 (new tasks + verifier) | headline | 600 | +2.2 [-0.8, +5.3] | +0.8 [-2.0, +3.7] |
| O - Base (G1) | headline | 600 | -2.8 [-6.2, +0.5] | -3.8 [-7.2, -0.7] |
| R1 - Base | headline | 600 | -6.3 [-9.7, -3.2] | -6.5 [-9.5, -3.5] |
| R1v - Base | headline | 600 | -5.3 [-8.7, -2.0] | -6.3 [-9.3, -3.2] |
| R1+ - Base | headline | 600 | -4.2 [-7.5, -0.8] | -5.7 [-8.7, -2.7] |
| S - Base | reference | 300 | -5.0 [-9.3, -0.7] | -7.0 [-11.0, -3.0] |
| Base thinking-off - Base native | reference | 300 | +0.0 [-4.3, +4.3] | +0.0 [-4.3, +4.3] |
| gate_a - gate_f | reference, descriptive (D6) | 300 | -2.3 [-7.0, +2.3] | -1.7 [-6.0, +2.7] |
| gate_a - Base | reference, descriptive (D6) | 300 | -2.0 [-6.7, +2.7] | -3.7 [-8.0, +0.7] |
| gate_f - Base | reference, descriptive (D6) | 300 | +0.3 [-4.7, +5.0] | -2.0 [-6.3, +2.3] |

Re-run note: infra re-runs per row (rows.csv `infra_reruns`): o_v2 e2 2, r1v_v2 e2 1, all others 0. All 3 are the
known passwd edge case (vm/eval/PLAN.md): Harbor "Failed to remove verifier reward files ... unable to find user root",
on medium_shard2__security_task_1096 (o_v2 a0, a1; r1v_v2 a0), most likely agent-caused; re-run under the infra rule
as written. Final scores 0 (o_v2 a2: reward 0; r1v_v2 a1: AgentTimeout, reward 0); counting the first attempt as 0
gives the same numbers.
