# runs/eval/v2/score/p1h/trials.csv: verifier reward (primary) and forced stops (AgentTimeout, turn cap) = 0

| row | trials | pass (verifier) | pass (timeout=0) | forced-stop passes | turn-capped |
|---|---|---|---|---|---|
| base_nothink | 150 | 0.2933 | 0.2867 | 1 | 10 |
| o_v2 | 150 | 0.2400 | 0.2133 | 4 | 37 |
| r1_v2 | 150 | 0.2133 | 0.2000 | 2 | 36 |
| r1plus_v2 | 150 | 0.1933 | 0.1867 | 1 | 32 |
| r1v_v2 | 150 | 0.2267 | 0.2067 | 3 | 32 |
| pooled | 750 | 0.2333 | 0.2187 | 11 | 147 |

Paired gaps in points, 95% bootstrap CI over tasks (10000 resamples).

| pair | role | tasks | verifier | timeout=0 |
|---|---|---|---|---|
| O - R1v (environment loss) | headline | 150 | +1.3 [-5.3, +8.0] | +0.7 [-6.0, +7.3] |
| O - R1 (full-pipeline loss) | headline | 150 | +2.7 [-2.7, +8.0] | +1.3 [-4.0, +6.7] |
| R1v - R1 (instruction-recovery loss) | headline | 150 | +1.3 [-4.0, +6.7] | +0.7 [-4.7, +6.0] |
| R1+ - R1 (new tasks + verifier) | headline | 150 | -2.0 [-7.3, +3.3] | -1.3 [-6.7, +4.0] |
| O - Base (G1) | headline | 150 | -5.3 [-12.0, +0.7] | -7.3 [-13.3, -1.3] |
| R1 - Base | headline | 150 | -8.0 [-14.0, -2.7] | -8.7 [-14.7, -3.3] |
| R1v - Base | headline | 150 | -6.7 [-13.3, +0.0] | -8.0 [-14.7, -2.0] |
| R1+ - Base | headline | 150 | -10.0 [-16.7, -3.3] | -10.0 [-16.7, -3.3] |

Note (lead, 2026-11-30): the registered secondary column zeroes AgentTimeout only. None of the 6 AgentTimeout trials passed, so under that literal rule the secondary column equals the verifier column. The "forced stops = 0" / "timeout=0" column here also zeroes the 500-turn cap, which binds at 4 h; it is kept as that extension of the registered rule.
