# Worked examples: from a trajectory to a training row (DRAFT)

Draft by the data-analysis session, 2026-11-26. Three seeds followed through every stage: one clear success, one typical case and one failure. All three come from the random 30-task audit sample (`docs/data_analysis.md` §A6.2), so they were not cherry-picked from the whole set. Within that sample, they were chosen to show the range.

Every stage's raw material is in `runs/analysis/worked_examples/<key>.md` (`python -m analysis.worked_examples <key> ...`).

Stages:
1. **Trajectory:** NVIDIA's DeepSeek-V3.2 run on the original task.
2. **Replay:** deterministic replay gives E0, the files the agent read, with files it created withheld.
3. **Intent recovery:** V4.1-Flash produces the `core_objective`, which is the R1 instruction.
4. **Completion:** V4-Pro fills E0 without solving the task.
5. **Sufficiency judge:** V4.1-Flash decides whether the workspace is enough for the task.
6. **Single-WS:** V4-Pro proposes 5 new tasks, and one is picked at random.
7. **Verifier:** V4-Pro writes a pytest suite. It must fail on the untouched workspace and pass the structural checks.
8. **Teacher:** V4.1-Flash, without thinking, solves the new task in Harbor. The row is kept if the suite passes.

---

## A. Clear success: `security_task_16032__qBmv3Je` (path traversal)

| stage | what happened |
|---|---|
| 1. Trajectory | 14 messages. The task is a "Security Code Audit and Fix Challenge": audit `/app/config_processor.py` and write a JSON security report, a fixed processor, a validation script and a validation report. |
| 2. Replay E0 | 3 files: `config_processor.py` (partial, 4.1k chars; the agent never printed all of it), and `uploads/sample_config.yaml` and `uploads/malicious_config.yaml` (full). The trajectory's final workspace had 8 files, 5 of them the agent's own outputs, which are withheld. |
| 3. Intent → R1 | "Audit the vulnerable configuration file processor at /app/config_processor.py, identify all security vulnerabilities, and document them in a structured security report. Produce a fixed version …" The recovered intent keeps all four deliverables and their paths in `success_criteria` and `specified_output_format`, but the one-paragraph R1 instruction drops the paths and the report schema (compare §4's coverage gap). |
| 4. Completion | 15 turns. It finished the partial `config_processor.py` so the vulnerable code runs (restored the unsafe YAML loader and the pickle branch), and added `output/` and `requirements.txt`. It installed PyYAML. The YAML fixtures were left byte-identical. |
| 5. Judge | sufficient (0.9): "complete 135-line vulnerable processor with all 13 issues annotated inline", plus the fixtures. |
| 6. Single-WS | Chosen from 5 candidates: harden `ConfigProcessor.process_file` so the resolved path must stay inside `uploads_dir` before anything is checked or opened, keep valid behaviour identical, and add a stdlib `unittest` module. |
| 7. Verifier | 7 tests. Among them, `test_traversal_is_rejected_before_existence_check_or_open` patches `os.path.exists` and `open` to fail if the escaping path is touched. The escape paths are computed at test time, and a `pathlib` variant is tested too. |
| 8. Teacher | 4 turns: read the code and fixture, patch `process_file`, write `tests/test_path_traversal.py`, and run it. Suite: 8/8 passed (reward 1). |

**Why it works.** The environment carries the real vulnerable code, so the new task is grounded in it. The tests check the property itself (rejection before any file access), not a string. A blacklist of `../../etc/passwd` would fail. This is what a verified Single-WS task is supposed to look like.

**Caveat visible here.** The completed `config_processor.py` contains numbered `# VULNERABILITY n:` comments, inherited from the original task's code. The judge counted "13 issues annotated inline". For the R1 audit task, that comment is a large hint. It is not a leak of a deliverable, but it makes R1 easier than the original.

---

## B. Typical case: `data_processing_task_3354__VwvpFDz` (bookstore sales report)

| stage | what happened |
|---|---|
| 1. Trajectory | 12 messages. "Bookstore Sales Data Transformation": turn `sales_data.csv` into a JSON summary with a given schema and sort order. |
| 2. Replay E0 | 1 file: `sales_data.csv`, partial (316 chars, 5 lines; the agent ran `head`). The trajectory's final workspace had 5 files and 356 lines, all visible, so the seed passed the filter on the agent's own outputs. |
| 3. Intent → R1 | "Process the bookstore sales CSV at `/app/sales_data.csv` and generate a structured JSON summary report at `/app/sales_summary.json` … The final report must follow the specified JSON schema …". This refers to a schema the R1 instruction itself does not contain. |
| 4. Completion | 12 turns. It **extended the CSV with more invented rows** (keeping the observed prefix byte-identical), and **wrote a schema file and a README with the processing, rounding and sort rules**, "so the future agent knows the required JSON shape". No output was created. |
| 5. Judge | sufficient (0.96): "a precise JSON Schema, and a README that fully specifies all processing rules". |
| 6. Single-WS | A new CLI, `generate_filtered_summary.py`, with a repeatable `--category`, inclusive `--start-date`/`--end-date`, `--output`, error handling, and unchanged default behaviour. The query also states validation numbers (6 categories, 18 books, 38,450.70 revenue). |
| 7. Verifier | 13 tests on temporary data: exact versus substring category, one-sided date bounds, impossible dates (`02/30/2024`) must not create output, inputs unchanged. |
| 8. Teacher | 8 turns: read the README, schema and CSV, write the script, then check each flag by hand against a recomputation. 13/13 passed. |

**Why it is typical.** This is the common R1 pattern (82 of the 116 insufficient seeds failed on exactly this, outputs undefined; §1.3): the replay gives only a fragment of the input, and the output specification was in the original instruction, not in any file. Here, completion closed the gap by **making up the spec and more data**, and the judge then accepted the made-up spec as "fully specifies". The resulting environment is coherent and the new task is good: the audit scored it 5/5. But it is no longer the original task. The original's rules are replaced by whatever the completion wrote, which is one reason reconstructed environments lose fidelity (§5: on average 41% of original files are byte-identical).

---

## C. Failure: `data_science_task_4805__SKT7gwE` (order-cleaning pipeline)

| stage | what happened |
|---|---|
| 1. Trajectory | 22 messages. Clean `orders.csv` by given rules, then write a cleaned CSV, a summary JSON and a monthly revenue CSV. |
| 2. Replay E0 | 1 file: `orders.csv`, partial (958 chars, 20 lines). 2 of the 8 final-workspace files were never read. |
| 3. Intent → R1 | "Load and clean the customer order data from /app/orders.csv using the specified missing-value handling and type conversions …". The rules are "specified" nowhere in R1. |
| 4. Completion | 26 turns. It completed `orders.csv` to 365 rows and wrote `orders_config.json` (the cleaning rules and output paths), a README and `requirements.txt`. It installed pandas. |
| 5. Judge | sufficient (0.95). |
| 6. Single-WS | "Add a standard-library regression test suite at `/app/test_order_pipeline.py` … that black-box tests the order cleaning/reporting behavior", with config fixtures for each rule. "If `/app/pipeline.py` does not already exist, create the minimum necessary implementation". It does not exist. |
| 7. Verifier | 11 tests. **None of them runs the requested test file.** Instead, 9 of them call `python /app/pipeline.py <config_path>` with a temporary config, so `pipeline.py` must take a config path as `argv[1]`. The instruction and README never state that interface. Verified anyway: the suite fails on the untouched workspace and is well formed. |
| 8. Teacher | 18 turns: wrote `pipeline.py` (reads the fixed `/app/orders_config.json`) and `test_order_pipeline.py`. Its own 9 unittest tests pass. Suite: 2 passed and 9 failed ("pipeline did not create monthly revenue CSV" in the temp dir), so reward 0. The row is not exported. |

**What went wrong.** The verifier graded a hidden interface instead of the stated deliverable. "Verified" here means only "the suite fails at the start and is well formed". Nothing checks that the suite tests what the instruction asks. The R1+ filter dropped this row, so the harm here is wasted cost, not bad training data. The same blind spot works the other way, though. In the audit's "write a test suite" tasks 22 and 27, the deliverable is checked only for literals and a passing `unittest discover`, so lax suites pass weak solutions into R1+ (§6.2).

---

## What the three show

- **Completion writes the specification.** A replay of the inputs is often a fragment. When the output spec lived only in the original instruction, completion invents a spec file and the judge accepts it (B, C). The environment is then self-consistent but differs from the original task.
- **Verified ≠ strict ≠ consistent.** A good suite tests the property itself (A). A bad one tests a hidden interface (C) or only surface literals (audit 22 and 27). The 86.8% teacher pass rate on new tasks mixes both (§6).
- **The R1 instruction is thinner than the recovered intent.** `core_objective` drops the paths and schemas that `success_criteria` and `specified_output_format` keep (A). That matches the coverage gap (§4: 21.9% vs 80.5%).
