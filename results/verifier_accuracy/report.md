# Verifier-accuracy study (C6): evaluation side

Run 2026-12-02 by `analysis/verifier_accuracy_rcc.py`: target O from 01:48 to 03:32Z, then target R1 from 03:32 to 05:10Z, 4 workers.
- The full numbers are in `report.json` (sha256 4aa21534af8b02ba4fc104aa0702b650befcf807aa07db0ae747ea146174752b).
- Design: `docs/verifier_accuracy_study.md`, adapted on 2026-11-27 (see the script's docstring).

## Sample and build side

- **Seeds:** 200 (the `r1_vacc_200` draw).
- **Suites:** 174 accepted (87%); 17 failed_check, 7 rejected, 2 unparsed.
- **Environment rebuilds:** 22 exact and 178 install replays.
- **Scoring:** every accepted suite was applied to the target's final workspace and scored, for both targets: 174/174 each.
  - Infra failures, null verdicts and missing references: 0 for each target.
- **O, the 11-27 row:** the first row of `eval_o.jsonl` (system_administration_task_13809) was written on 2026-11-27 and kept. Every file it depends on was last modified before then.
- **R1 reference:** `r1_ref_replay.jsonl` (sha256 ea151d02f77167182089c5c4035eccf3fb632717b0a8f2fad1c2287b25df9e76).
  - It holds `official_pass = (replay_reward == 1.0)` from `runs/analysis/replay_transfer/results_r1.jsonl`.
  - It has no nulls on the 200 seeds; 8 of them pass.

## Agreement: "verifier says solved" vs the official result

The 95% CIs come from 10,000 bootstrap resamples over seeds.

| | O: final O workspace vs O's official reward | R1: final R1 workspace vs R1's commands replayed into the original env, graded by the official tests |
|---|---|---|
| n scored | 174 | 174 |
| verifier pass / official pass | 9 | 7 |
| verifier pass / official fail (FP) | 14 | 114 |
| verifier fail / official pass (FN) | 60 | 1 |
| verifier fail / official fail | 91 | 52 |
| official pass rate | .397 | .046 |
| verifier pass rate | .132 | .695 |
| accuracy | .575 [.500, .649] | .339 [.270, .408] |
| precision | .391 [.190, .600] | .058 [.018, .102] |
| recall | .130 [.056, .216] | .875 [.571, 1.000] |
| Cohen's kappa | −.003 [−.119, .115] | .024 [−.012, .060] |
| infra / missing | 0 | 0 |

The verifier agrees with the official result no better than chance on either target (kappa ≈ 0). The two targets fail in opposite directions:
- **On O**, the verifier is far stricter than the official tests: 13% solved vs 40%.
- **On R1**, it is far more lenient: 70% vs 5%.

Neither comparison isolates verifier error.
- **O:** the suite was built from the reconstructed environment and the R1 instruction, then applied to a workspace produced in the original environment.
- **R1:** the reference carries the whole transfer loss that D5 measured (R1 replay passes 3.3% of all 1,092 seeds).

## Why they disagree

The disagreements were sorted in two ways:
- **Random samples** were read by hand, file by file: the suite, both instructions, the reconstructed `/app`, the target workspace and the official test output.
  - The categories are in `o_disagree_cats.jsonl` and `r1_disagree_cats.jsonl`; the keys are in `*_disagree_sample.txt`.
  - Each was read once by a model reader, not double-coded. I spot-checked two of them, data_science_0193 and data_processing_4068, and both hold.
- **For R1, all 114 FPs** were also split automatically, using the same-seed replays from D5.

Categories:
- **instruction_gap:** the R1 instruction asks for something the original did not, or drops something the original asked for.
- **workspace_drift:** the reconstructed environment differs from the original.
- **suite_error:** the suite is wrong under both instructions.
- **official_error:** the official tests are brittle or wrong.

### O (30 of 74 read: 16 of the 60 FN, seed 20261202, and all 14 FP)

| direction | workspace_drift | suite_error | instruction_gap | official_error |
|---|---|---|---|---|
| verifier fail / official pass (16) | 12 | 3 | 1 | 0 |
| verifier pass / official fail (14) | 0 | 0 | 2 | 12 |

- **FN: mostly workspace drift (12/16).** The suite encodes the reconstructed inputs, so O's correct work on the original inputs fails it.
  - In 4 of these 12, the suite hard-codes an input's sha256, row count or aggregate. For example, the reconstructed `sales_data.csv` in data_science_0193 has 90 rows; the original and O's copy have 19.
  - In 8, behavioural tests rest on reconstructed data or code that differs from the original, such as a reconstructed `run_backend.py` that serves different payloads.
  - `only_in_recon_initial` (files in the reconstructed initial /app that are missing from O's final /app) is non-empty in 23 of the 74 disagreements.
- **FN suite errors (3).** Examples: a key normaliser that never matches `simulation_completed`, and a demanded field that the original schema never has.
- **FN instruction gap (1), software_engineering_9892:** the original says the report file is empty when there are no cycles. R1 drops this, and the suite requires a non-empty file.
- **FP: mostly brittle official tests (12/14).** Examples:
  - exact float `==`;
  - exact error-message text;
  - fixed heading or label strings;
  - an unstated numeric bound;
  - a speed check off by the save interval (scientific_computing_2875);
  - `./` prefixed to an absolute path, which exits 127 (software_engineering_1110).

  On these, the verifier is arguably right.
- **FP instruction gaps (2).** R1 dropped a requirement the official tests check: case-insensitive counting in 0758, and a fixed JSON schema in 1005.

### R1, all 114 FP split by the same-seed D5 replays

| same-seed replay outcome | n | reading |
|---|---|---|
| R1v replay passes | 34 | the verbatim instruction in the same reconstructed environment transfers, so the loss is in the R1 instruction |
| O replay passes, R1v replay fails | 17 | the task is passable in the original environment, but work done in the reconstructed one does not transfer: environment loss |
| O replay fails | 63 | the original task is not passed even by O's own replay: a hard task or brittle official tests |

TN and TP seeds, by the same split:
- TN (52): R1v passes 18, O passes but R1v fails 5, O fails 29.
- TP (7): R1v passes 4, O passes but R1v fails 1, O fails 2.

### R1 (21 read: 20 of 114 FP, seed 20261202, plus the single FN)

| direction | instruction_gap | workspace_drift | official_error | suite_lenient | replay_artifact |
|---|---|---|---|---|---|
| verifier pass / official fail (20) | 12 | 6 | 2 | 0 | 0 |
| verifier fail / official pass (1) | 0 | 0 | 1 | 0 | 0 |

- **Instruction gap (12/20).** The R1 rewrite keeps the goal but drops the exact output contract: JSON key and column names, output paths, log formats, required evidence files. R1 picks its own schema, the suite (built from the same R1 instruction) accepts it, and the official tests reject it.
  - Example, data_processing_4068: R1 wrote `valid_record_count` where the official tests need `total_valid_records`. The O and R1v replays both pass.
- **Workspace drift (6/20).** The reconstructed `/app` had things the original lacks: a pre-created `/app/output` in all 6, plus installed rdflib, torch or cmake, or different inputs. R1's commands then fail in the original environment. Example, software_engineering_14548: every `cat > /app/output/...` fails there.
- **No sampled FP is a too-lenient suite.** By the R1 instruction, R1's work was complete in every one of the 20.
- **No replay artifacts.** Every replay ran its tests, with no replay exceptions or truncation.
- **The single FN (security_11794).** The suite is right: R1's fix breaks legitimate downloads. The official tests are too weak to notice.

## What this means

- **R1:** the verifier is not the weak link. Its FPs mostly re-measure the instruction loss and environment loss that D5 already quantified, and in the sample it never passed work that was incomplete by its own instruction.
- **O:** a suite built in the reconstructed environment carries that environment's data. Applied to work done on the original data, it rejects correct solutions (recall .13).
- **Both targets:** when the two disagree on a pass, the official tests are often the brittle side (12/14 O FPs).
- **Limitations:**
  - The R1 reference has only 8 positives, so R1's precision and recall are imprecise.
  - The category counts come from samples read by a single model reader.
