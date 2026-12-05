# heldout: paired bootstrap over tasks (10000 resamples, 95% CI, points)

| a | b | tasks | a mean | b mean | a - b | 95% CI |
|---|---|---|---|---|---|---|

## Stage-4 pairs (rows.json pairs)

| pair | role | rounds | tasks | a mean | b mean | a - b | 95% CI | SD diff (e1) | half-width / MDG at e1 n | at planned n |
|---|---|---|---|---|---|---|---|---|---|---|
| O - R1v (environment loss) | headline | e1+e2 | 600 | 21.8 | 19.3 | +2.5 | [-0.7, +5.7] | 0.387 | ±4.4 / 6.3 (n=300) | ±3.1 / 4.4 (n=600) |
| O - R1 (full-pipeline loss) | headline | e1+e2 | 600 | 21.8 | 18.3 | +3.5 | [+0.3, +6.7] | 0.382 | ±4.3 / 6.2 (n=300) | ±3.1 / 4.4 (n=600) |
| R1v - R1 (instruction-recovery loss) | headline | e1+e2 | 600 | 19.3 | 18.3 | +1.0 | [-2.2, +4.2] | 0.370 | ±4.2 / 6.0 (n=300) | ±3.0 / 4.2 (n=600) |
| R1+ - R1 (new tasks + verifier) | headline | e1+e2 | 600 | 20.5 | 18.3 | +2.2 | [-0.8, +5.2] | 0.351 | ±4.0 / 5.7 (n=300) | ±2.8 / 4.0 (n=600) |
| O - Base (G1) | headline | e1+e2 | 600 | 21.8 | 24.7 | -2.8 | [-6.2, +0.7] | 0.409 | ±4.6 / 6.6 (n=300) | ±3.3 / 4.7 (n=600) |
| R1 - Base | headline | e1+e2 | 600 | 18.3 | 24.7 | -6.3 | [-9.5, -3.2] | 0.363 | ±4.1 / 5.9 (n=300) | ±2.9 / 4.2 (n=600) |
| R1v - Base | headline | e1+e2 | 600 | 19.3 | 24.7 | -5.3 | [-8.7, -2.0] | 0.411 | ±4.7 / 6.7 (n=300) | ±3.3 / 4.7 (n=600) |
| R1+ - Base | headline | e1+e2 | 600 | 20.5 | 24.7 | -4.2 | [-7.3, -1.0] | 0.379 | ±4.3 / 6.1 (n=300) | ±3.0 / 4.3 (n=600) |
| S - Base | reference | e1 | 300 | 17.0 | 22.0 | -5.0 | [-9.3, -0.7] | 0.385 | ±4.3 / 6.2 (n=300) | ±4.3 / 6.2 (n=300) |
| Base thinking-off - Base native | reference | e1 | 300 | 22.0 | 22.0 | +0.0 | [-4.3, +4.3] | 0.384 | ±4.3 / 6.2 (n=300) | ±4.3 / 6.2 (n=300) |
| gate_a - gate_f | reference, descriptive (D6) | e1 | 300 | 20.0 | 22.3 | -2.3 | [-7.0, +2.7] | 0.420 | ±4.8 / 6.8 (n=300) | ±4.8 / 6.8 (n=300) |
| gate_a - Base | reference, descriptive (D6) | e1 | 300 | 20.0 | 22.0 | -2.0 | [-6.7, +2.7] | 0.408 | ±4.6 / 6.6 (n=300) | ±4.6 / 6.6 (n=300) |
| gate_f - Base | reference, descriptive (D6) | e1 | 300 | 22.3 | 22.0 | +0.3 | [-4.7, +5.0] | 0.429 | ±4.9 / 6.9 (n=300) | ±4.9 / 6.9 (n=300) |

retention (r1_v2 - base_nothink) / (o_v2 - base_nothink): not reported: G1 (O - Base (G1)) CI lower bound not above 0 (pre-registered condition)

retention (r1v_v2 - base_nothink) / (o_v2 - base_nothink): not reported: G1 (O - Base (G1)) CI lower bound not above 0 (pre-registered condition)

retention (r1plus_v2 - base_nothink) / (o_v2 - base_nothink) (descriptive: more training rows): not reported: G1 (O - Base (G1)) CI lower bound not above 0 (pre-registered condition)
