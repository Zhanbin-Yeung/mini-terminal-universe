# heldout: paired bootstrap over tasks (10000 resamples, 95% CI, points)

| a | b | tasks | a mean | b mean | a - b | 95% CI |
|---|---|---|---|---|---|---|

## Stage-4 pairs (rows.json pairs)

| pair | role | rounds | tasks | a mean | b mean | a - b | 95% CI | SD diff (e1) | half-width / MDG at e1 n | at planned n |
|---|---|---|---|---|---|---|---|---|---|---|
| O - R1v (environment loss) | headline | e1+e2 | 0 | | | |  |  | |  |
| O - R1 (full-pipeline loss) | headline | e1+e2 | 0 | | | |  |  | |  |
| R1v - R1 (instruction-recovery loss) | headline | e1+e2 | 0 | | | |  |  | |  |
| R1+ - R1 (new tasks + verifier) | headline | e1+e2 | 0 | | | |  |  | |  |
| O - Base (G1) | headline | e1+e2 | 0 | | | |  |  | |  |
| R1 - Base | headline | e1+e2 | 0 | | | |  |  | |  |
| R1v - Base | headline | e1+e2 | 0 | | | |  |  | |  |
| R1+ - Base | headline | e1+e2 | 0 | | | |  |  | |  |
| S - Base | reference | e1 | 0 | | | |  |  | |  |
| Base thinking-off - Base native | reference | e1 | 0 | | | |  |  | |  |
| gate_a - gate_f | reference, descriptive (D6) | e1 | 0 | | | |  |  | |  |
| gate_a - Base | reference, descriptive (D6) | e1 | 0 | | | |  |  | |  |
| gate_f - Base | reference, descriptive (D6) | e1 | 0 | | | |  |  | |  |

retention (r1_v2 - base_nothink) / (o_v2 - base_nothink): not reported: G1 (O - Base (G1)) CI lower bound not above 0 (pre-registered condition)

retention (r1v_v2 - base_nothink) / (o_v2 - base_nothink): not reported: G1 (O - Base (G1)) CI lower bound not above 0 (pre-registered condition)

retention (r1plus_v2 - base_nothink) / (o_v2 - base_nothink) (descriptive: more training rows): not reported: G1 (O - Base (G1)) CI lower bound not above 0 (pre-registered condition)
