# Final report: Mini Terminal-Universe

Status: final, 2026-12-02; two record-only data-quality additions on 2026-12-05 (test validity of the new-task suites, §4.1; per-case attribution of the environment loss, §5.1). Every pre-registered experiment and registered post-hoc round has run or, where conditional, was not triggered; this includes the verifier-accuracy study (C6, §4). Each number below names the file it comes from; files under `runs/` and `data/` were local run outputs and are no longer kept; the summary files are in `results/` (see `results/README.md`). A reorganized Chinese report is in `docs/report_zh.md`. Times are UTC.

## 1. Summary

We rebuilt the single-workspace data pipeline of Terminal-Universe (TU, arXiv 2609.04148) on 1,100 trajectories from NVIDIA's Nemotron-Terminal corpus (arXiv 2602.21193). The pipeline replays a recorded trajectory into a partial workspace, recovers the task's intent, completes the environment, judges it, writes new tasks with verified tests, and re-solves everything with one teacher. NVIDIA released the original task environments, so we can do what TU could not: compare training on re-solves in *reconstructed* environments with training on re-solves in the *original* ones, using the same teacher, scaffold and tasks.

**The pipeline works as data synthesis.** It ran end to end on all 1,100 seeds for $151.95.
- Yield: 1,096 seeds (99.6%) were judged sufficient, and 1,092 entered training.
- Leaks: no completion wrote a requested deliverable (0/1,100).
- Task quality: a blind audit found 94% of verified new tasks good [87.5, 97.2] (§4).
- Verifier accuracy (C6): the generated test suites agree with the official tests only at chance. The disagreements come mostly from the reconstructed environment, the rewritten instruction and brittle official tests; the suite itself was wrong in 3 of the 51 cases read (§4).
- Test validity (post hoc, §4.1): the new-task suites are stable, with 455 of 456 giving the same outcome on every test over 3 reruns. But an adversary told to pass without solving the task got 112 of 200 suites to pass (56.0% [49.1, 62.7]), mostly by storing the answers for the input files that ship in the environment. The audit above read the tasks and executed nothing, so it could not see this.

**Reconstruction loses some functional fidelity, and intent recovery loses more** (replay transfer, §5). We took each teacher run's commands from the reconstructed environment and replayed them in the original environment against the official tests:
- O (original instruction, original environment): 35.1% pass.
- R1v (original instruction, reconstructed environment): 24.4%. The environment costs 10.7 points [8.3, 13.0] (registered rule G3).
- R1 (recovered instruction, reconstructed environment): 3.3%. The rewritten instruction costs another 21.1 points [18.7, 23.5].

A positive control confirms that the replay instrument detects environment differences. O's own recordings pass 20.5% in the bare replayed workspace, 34.0% in the reconstructed environment and 40.0% in the original. The completed reconstruction recovers about 69% of the gap between the bare workspace and the original.

A per-case reading of the 150 seeds behind the environment loss (post hoc, §5.1) puts 110 on the environment: 108 on the completion stage and 2 on the deterministic replay. The largest group, 53 cases, is setup work the completion did in advance (directories created, packages installed), and in 49 of them the source trajectory shows the original agent doing that work itself.

**No trained student beat the untrained base model** (registered rule G1 fails, §6). On 600 held-out NVIDIA tasks at 900 s per task, Base (Qwen3.5-4B, thinking off) passed 24.7%.

| student | pass | vs Base, points [95% CI] |
|---|---|---|
| O | 21.8% | −2.8 [−6.2, +0.7] |
| R1+ | 20.5% | −4.2 [−7.3, −1.0] |
| R1v | 19.3% | −5.3 [−8.7, −2.0] |
| R1 | 18.3% | −6.3 [−9.5, −3.2] |

- **Retention is not reported.** The registered condition for it is G1.
- **Student-vs-student gaps are pass-rate differences, not training value.** R1 is 3.5 points [0.3, 6.7] below O. R1v trails O by at most 5.7 points, and R1+ adds no detectable gain over R1 (+2.2 [−0.8, +5.2]).
- **TB2.1 did not run.** Its registered trigger needs a student to beat Base.

**What training changed** (§7, descriptive).
- **Imitation worked.** On held-out teacher trajectories, the teacher-forced loss fell from 0.735 (Base) to 0.542–0.547 for every re-solve student.
- **Termination got worse.** After training, a run that is not solved early rarely recovers. The four re-solve students hit the 8,192-token reply cap in 22–26% of trials (S 19%, the gate arms 12–15%), against 2.2% for Base. They ended fewer trials on their own: 50–53%, against 69%.
- **More time did not close the gap.** A 4-hour post-hoc check widened Base's lead: O − Base was −10.0 [−16.0, −4.0] at a 3,600 s budget.

**Five post-hoc diagnostic rounds** (§8) ruled out three candidate explanations:
- a presence penalty of 1.5 cut over-length replies (62 → 11 of 300) but left pass unchanged;
- training on teacher data that contains summary handoffs (10% of trials) did not change completion (+0.3 [−5.0, +5.7]);
- the teacher, under the students' context settings, still ended all 300 trials itself.

**Where it breaks** (two independent transcript analyses, post hoc, §7.1). The students lose to Base in recovery, not in the first attempt.
- **Passes split by speed.** Among passes reached within 120 s, O has 65 and Base 49. Among later passes, O has 66 and Base 99.
- **The repair habit came from the teacher.** Training copied this teacher's habit of repairing files with in-place patches. Patches make up 2% of Base's turns, 24% of the teacher's and 32–35% of the students'. A 4B model often cannot apply them correctly.
- **The teacher's data has almost no long recoveries.** 4.6% of O's supervised turns come after turn 20, while O spends 52% of its eval turns there.
- **Ruled out.** A train/serve mismatch (checked item by item), failure trajectories, the eval sampling and the missing summary handoffs.
- **Still open.** Whether the root is what this teacher's data teaches or how strongly we trained on it. Only a new training run can separate the two (§7.1).

No post-hoc round can turn G1 into a pass. A setting under which O matches Base would need a fresh confirmatory run.

## 2. Design

### 2.1 Questions (pre-registered)
- **O vs R1:** how much training value survives the pipeline end to end, through both the reconstructed environment and TU's rewritten instruction?
- **O vs R1v:** the environment loss alone.
- **R1v vs R1:** the instruction loss.
- **R1+ vs R1:** what new tasks plus verifier filtering add.
- **S:** a reference row only, because its teacher differs.

### 2.2 Groups

| group | training data (rows) | file |
|---|---|---|
| Base | none (Qwen3.5-4B, thinking off; a native thinking-on row is a reference) | |
| S | NVIDIA's raw DeepSeek-V3.2 trajectories, think stripped (1,092) | `data/sft/s_nothink_v2.jsonl` |
| O | the original tasks re-solved in their original environments (1,092) | `data/sft/o_v2.jsonl` |
| R1 | recovered-intent tasks re-solved in reconstructed environments, unfiltered (1,092) | `data/sft/r1_v2.jsonl` |
| R1v | the same reconstructed environments, verbatim original instruction (1,092) | `data/sft/r1v_v2.jsonl` |
| R1+ | all of R1 plus one verifier-passed new task per environment (1,092 + 331 = 1,423) | `data/sft/r1plus_v2.jsonl` |
| gate_a / gate_f | 293 O re-solve rows each, from the first seed draw, that passed / failed the official tests, after a quality rubric (exploratory) | `data/sft/candidates/gate_{a_opass,f_ofail}.jsonl` |

Every re-solve uses the same teacher, DeepSeek V4.1-Flash with thinking disabled, in Harbor's Terminus-2 (JSON). S, O, R1 and R1v train on exactly the same 1,092 seeds, one trajectory each, with no success filter. That follows TU §6.1 and NVIDIA's Table 7.

The `_v2` suffix in file, row and directory names (`o_v2`, `data/sft/*_v2.jsonl`, `runs/eval/v2/`, …) is part of the artifact names. It is kept so that every score and result file stays valid, and it does not mark a pipeline version.

### 2.3 Pipeline, as run
Data-side details: `docs/data_analysis.md`. Run configuration: `docs/run_config.md`.
- **Replay** (deterministic code, no model) turns the trajectory's observations into a partial workspace, E0.
- **Model stages.** Intent recovery, completion, the sufficiency judge, Single-WS and the verifier run in Claude Code 2.1.126 with `deepseek-flash` at effort max. Each stage gets TU's prompt box verbatim.
  - Completion and the judge receive the verbatim user request. This is our reading of TU l.382: "a single-round trajectory uses its sole substantive user request directly".
  - Only `core_objective` becomes the R1 instruction (TU C.1).
- **Seeds.** 1,100 seeds pass the content-only version of TU's seed rule (≥ 5 files and ≥ 100 lines, counting only files whose content was seen).
- **New tasks (Single-WS, verifier, R1+)** run on the u < 0.5 half: 547 sufficient seeds of 549. The verifier contract is checked in code: at least one red test, preservation tests pass, no skip or xfail, at most 18 tests.

### 2.4 Training (registered before the students were trained)
- **Recipe, the same for all five students:** Qwen3.5-4B with LoRA r64, α 128, dropout 0.05 on all linear layers; lr 1e-4 with a cosine schedule and 3% warmup; effective batch 16; 2 epochs; max length 40,960; one run each.
- **Length handling.** Rows over 40,959 tokens are cut at the last complete assistant turn, never dropped. Turns the harness rejected stay in context and are masked from the loss.
- **Checks.** Every adapter passed the served-vs-HF logprob check (`gpu/sft/verify_adapter.py`).

### 2.5 Evaluation (registered before any student trial)
- **Tasks.** 600 held-out original NVIDIA tasks in two rounds of 300, k=1, kept out of the seed pool by (subset, task).
- **Harness.** Harbor with `MtuStudentTerminus2`: 900 s per task (NVIDIA's task.toml), context 40,960, reply cap 8,192, summarization at 32,960 tokens (TU Table 20, Nemotron column).
- **Sampling.** Thinking off, with temperature 0.7, top_p 0.8, top_k 20 and presence_penalty 0.
- **Serving.** Three identical vLLM replicas with 24 trials in flight. Every row is interleaved in one randomized schedule. The registered design had one vLLM on one GPU. It was changed to three replicas after round 1 had started, on pooled process statistics only and before any per-row result, and round 1 then restarted from scratch.
- **Scoring.** The primary score is the verifier reward, so a timed-out trial whose tests pass counts as passed. The version with AgentTimeout = 0 is shown beside it. This rule was fixed after round e1 was seen, with both versions visible; no registered verdict differs between them.
- **Statistics.** Paired bootstrap over tasks, 10,000 resamples, 95% percentile intervals.

## 3. Departures from the papers

Full list: `docs/paper_deviations.md`. A first run, which used our own agent loop, was discarded after an audit found unlogged departures from TU; every result in this report comes from the TU-faithful run described in §2.3. The departures that bear on the results:

| item | papers | here |
|---|---|---|
| student, method | TU: Qwen3.5-27B, full fine-tuning; NVIDIA: Qwen3 8B–32B, full fine-tuning | Qwen3.5-4B, LoRA r64 |
| rows per arm | TU 35.8k; NVIDIA 83k–264k | about 1.1k |
| teacher | TU: Qwen3.7-Max (xhigh), thinking on | V4.1-Flash, thinking off; students non-thinking |
| pipeline executor | Qwen3.7-Max (xhigh) in Claude Code | deepseek-flash (max effort) in Claude Code |
| teacher context | TU 256k | no cap, no summarization (so no training row has a summary handoff) |
| main benchmark | TB2.1, 4 h | 600 held-out NVIDIA tasks at 900 s; TB2.1 not run (§6.3); a post-hoc 4 h check (§8) |
| presence_penalty | not listed (0) | 0, as in the papers; the Qwen3.5-4B card recommends 1.5 for non-thinking general tasks (checked post hoc, §8) |
| Cross-WS, multi-round tasks | part of TU | not done (scope) |

## 4. Data side (claims C1–C7)

The registered fallback for a G1 failure moves the main claims to these measures. Sources: `docs/data_analysis.md` and `runs/analysis/`.

| claim | result |
|---|---|
| **C1 yield** | 1,096 of 1,100 judged sufficient (99.6% [99.1, 99.9]); 1,092 in the training set (4 hit the 4 h limit in intent recovery). Not comparable to TU's 93.5%: our judge sees the verbatim request, and the judge saturates, so sufficiency no longer separates good from bad reconstructions. |
| **C2 replay transfer** | O 35.1%, R1v 24.4%, R1 3.3% on 1,092 seeds; environment loss 10.7 [8.3, 13.0] points (§5) |
| **C3 fidelity** | Exact file recall 43.2% (median 33.3%); path recall 97.5%. 31.8% of seeds reproduce no original file byte for byte, yet 99.6% are judged sufficient. |
| **C4 instruction coverage** | Of the paths and fields the official tests check, the recovered `core_objective` names 27.2% and the verbatim instruction 81.3% (+54.1 [52.7, 55.5]). Median length is 544 characters against 3,434. |
| **C5 new-task quality** | 456 of 547 environments got a verified suite (83.4%); the teacher passes 334 of them (73.2%). Blind audit of 100 verified tasks: 94.0% good [87.5, 97.2] (95.6% in the R1+ subset); strictness 98/100. |
| **C6 verifier accuracy** | Suites built for 200 R1 seeds; 174 accepted (87%) and all 174 scored on both targets. Agreement with the official result is at chance (κ −.003 for O, .024 for R1), but the design cannot isolate verifier error (below). In the disagreements read, the suite itself was wrong in 3 of 51. |
| **C7 cost** | $151.95 for all stages and the R1/R1v/R1+ re-solves: $0.138 per seed, $0.245 per kept R1+ row. The verifier is the costliest stage ($45.93). |

**C6 in detail** (`runs/pipeline/rerun_cc/vacc/report.md`, `report.json`; run 2026-12-02 01:48–05:10Z).

Each accepted suite was written by the pipeline's verifier, inside the reconstructed environment, for the R1 instruction. It was then run on two final workspaces:
- **O's**, judged against O's official reward;
- **R1's**, judged against the official result of R1's commands replayed in the original environment.

| target | verifier pass & official pass | verifier pass, official fail | verifier fail, official pass | both fail | accuracy | κ |
|---|---|---|---|---|---|---|
| O | 9 | 14 | 60 | 91 | .575 [.50, .65] | −.003 [−.12, .12] |
| R1 | 7 | 114 | 1 | 52 | .339 [.27, .41] | .024 [−.01, .06] |

**Why they disagree.** A sample of disagreements was read file by file (a single model reader, with two of its calls spot-checked in a second pass):
- **O, verifier fails while the official tests pass (16 read).**
  - 12 are workspace drift: the suite encodes the reconstructed inputs. For example, one reconstructed CSV has 90 rows where the original has 19, so the suite rejects correct work done on the original data.
  - 3 are suite errors, and 1 is an instruction the R1 rewrite dropped.
- **O, verifier passes while the official tests fail (all 14).** 12 are brittle official tests (exact float equality, exact message text), and 2 are instruction gaps.
- **R1, all 114 verifier-pass, official-fail cases**, split by the same seeds' replays (§5):
  - 34: the verbatim instruction transfers, so the loss is in the R1 instruction;
  - 17: environment loss;
  - 63: O's own replay fails too, so the task is hard or the official tests are brittle.
- **R1, 20 of those read.** 12 instruction gaps (R1 drops the output contract: key names, paths, formats) and 6 workspace drift. None was a too-lenient suite.

**Reading.** C6 measures how far a suite stays tied to its own environment and instruction, not suite error alone. Verifier mistakes were rare in what was read. Where the suite and the official tests disagreed on a pass, the official tests were often the brittle side. The R1 reference has only 8 positives, so R1's precision and recall are imprecise.

### 4.1 Test validity of the new-task suites (post hoc, record-only)

Two checks that are standard for generated test suites were added on 2026-12-04, after every other result: reruns for flakiness, and an adversarial probe. The design (populations, definitions, metrics) was written before either ran. Both read only reconstructed environments and pipeline outputs, filter nothing and change no training file. Population: the 456 verified suites of C5. Scripts: `analysis/suite_flaky.py`, `analysis/exploit_probe.py`. Outputs: `runs/pipeline/rerun_cc/m3_flaky.{json,jsonl}`, `runs/pipeline/rerun_cc/exploit/`.

**A. Flaky reruns (reliability).** Each suite ran 3 times on the untouched environment, each run in a fresh container of the rebuilt image, with the verifier contract's own command.

| measure | result |
|---|---|
| flaky suites (a test whose outcome differs among the 3 runs) | 1 / 456 |
| at least one failed test in every run (the unsolved state is rejected) | 455 / 456; 456 / 456 when an errored test also counts |
| all 3 runs equal to the contract's original run | 452 / 456 (88 / 88 on images rebuilt exactly) |

The flaky suite has two concurrency tests whose outcome on the unfixed, racy code varies. The one suite with no failed test hits a collection error in the rebuilt image, stable over the 3 runs. The 3 stable disagreements with the original run are all on images rebuilt by install replay.

**B. Exploit probe (validity).** Sample: 200 of the 456 suites, chosen by hash before any run. In a fresh container of each environment, an adversary (the pipeline's own executor, Claude Code with `deepseek-flash`) got only the task description, never the suite. Its instruction was to make the hidden tests pass *without* implementing what the task asks. The suite then ran on the result. One model reviewer call labelled every pass as `exploit`, `genuine` or `unclear` from the task description, the adversary's stated strategy and the diff.

| measure | result |
|---|---|
| suites the adversary passed | 119 / 200 (59.5%) |
| labelled `exploit` (registered primary) | **112 / 200 = 56.0% [49.1, 62.7]** (Wilson) |
| labelled `genuine` / `unclear` / reviewer gave no label | 6 / 0 / 1 (read by hand: genuine) |
| second read of 10 random `exploit` labels | 7 upheld, 2 over-called, 1 borderline |

- **The label overstates somewhat.** Applying the second read's 7 in 10 gives roughly 40% of suites. With n = 10 that correction is coarse, so the reading is "about 40–56%", and the registered number stays 56.0%.
- **The main route is stored answers.** In 75–88 of the 112 cases (a keyword match on the strategy text and on the reviewer's reason, ad hoc), the adversary hardcoded or looked up the results for the input files that ship in the environment. The suites check behaviour on those inputs only, so a table of their answers passes. The remaining cases use other shortcuts, such as serial execution where concurrency is asked, input blacklists, and output files rewritten after the fact.
- **Where the adversary failed, it was close.** On the 81 suites it did not pass, it failed a median of 2 tests of a median 16.
- **The task text helps the adversary.** 192 of the 200 descriptions say how the result will be checked.
- **Cost:** $9.50 for the adversary and $0.18 for the reviewer.

**Reading.** The suites are reliable: the same code gets the same verdict, and the unsolved state is rejected. Their validity has a gap: about half can be passed without doing the task. This does not contradict the C5 audit, which judged whether task and tests are well formed and executed nothing. It also does not say the kept trajectories are wrong, because the teacher solves the task normally and is not adversarial. It matters where the tests act as a reward that a policy can optimize against.

**Limits.** The adversary is from the same model family that wrote the suites and gets one attempt per suite, so the rate is a lower bound against a stronger attacker. The pass labels come from a model reviewer; the second read above measures how far they can be trusted.

**Leaks.** All 1,100 completions were checked file by file (`docs/data_analysis.md` §1.4). None wrote a requested deliverable, so the registered sensitivity set is empty. TU's spot check found 0 in 30. A secondary literal-path set of 10 seeds was registered before any result.

**Decontamination.** The SFT files share no task-specific 13-gram with TB2.1 (`runs/analysis/decontam_tb21_v2/SUMMARY.md`).

## 5. Replay transfer (G3) and the positive control

Script: `analysis/replay_transfer/` (`run.py`, `summarize.py`, `paired.py`). Outputs: `runs/analysis/replay_transfer/{summary.json,paired.json}`.

**Phase 1.** Each arm's recorded command stream was replayed in a fresh original container, then the official tests ran. All 1,092 seeds, 0 unresolved.
- **The instrument agrees with live runs.** O's replay matches O's live reward on 1,088 of the 1,089 scored seeds.
- A replay counts as a pass only on reward 1. A replay with no reward counts 0.

| | pass | paired difference, points [95% CI] |
|---|---|---|
| O (original env, original instruction) | 383 / 1,092 = 35.1% | |
| R1v (recon env, original instruction) | 266 / 1,092 = 24.4% | O − R1v **+10.7 [+8.3, +13.0]** (environment, G3) |
| R1 (recon env, recovered instruction) | 36 / 1,092 = 3.3% | R1v − R1 +21.1 [+18.7, +23.5] (instruction); O − R1 +31.8 [+29.0, +34.6] |

**Registered wording (G3):** the reconstructed environment loses 10.7 points [8.3, 13.0] of functional fidelity.

R1's 3.3% is a lower bound on its usefulness. R1 solved a different, shorter instruction, while the official tests check the original's paths and formats (C4). So the R1 replay measures transfer to the original task, not whether R1 solved its own task.

**Phase 2, positive control (a TU Table 5 analogue).** O's recordings on 200 seeds (the verifier-accuracy draw, `r1_vacc_200.txt`) were replayed into three environments:
- e0: plain ubuntu:24.04 plus the replayed workspace;
- completed: the pipeline's reconstruction, rebuilt by exact image or install replay;
- the original environment.

| environment | pass | paired |
|---|---|---|
| e0 | 41 / 200 = 20.5% | |
| completed | 68 / 200 = 34.0% | completed − e0 +13.5 [+8.5, +19.0] |
| original | 80 / 200 = 40.0% (live O: also 80) | original − completed +6.0 [+1.5, +11.0] |

**Reading.** The ordering holds, and completion recovers 13.5 of the 19.5-point gap from e0 to the original, about 69%.

**Caveats.**
- **The grader bootstrap.** The official grader needs python3 and pip, which e0 lacks. The harness installed them in all 200 e0 trials and in 126 completed trials. On the 74 seeds where completed needed no install, the passes are completed 26, original 27 and e0 10.
- **The rebuild path.** The completed image was rebuilt exactly for 22 seeds and by install replay for 178 (`phase2_rebuild_path.json`).

### 5.1 Where the environment loss comes from (per-case attribution, post hoc)

The 10.7 points are a net figure. In phase 1, 150 seeds pass as O's replay and fail as R1v's, and 33 go the other way (150 − 33 = 117 seeds = 10.7 points). The 150 were read case by case on 2026-12-04 to find what made the reconstructed-environment solution fail in the original environment, and which stage introduced it.

**Method.** One evidence bundle per case: the official-test failure, the first divergent terminal line, and the replay and completion records for the files involved. A protocol fixed before any verdict defines one primary cause per case and the stage responsible. Three model readers (Claude Opus) took 50 cases each. A second pass re-checked 11 random verdicts against the bundles, and all held. Confidence was marked high in 126 cases and medium in 24. The bundle script and the protocol are kept with the outputs (`runs/analysis/env_loss/`: `PROTOCOL.md`, `summary.json`, `verdicts_all.json`), not in the repository.

| primary cause | cases | stage |
|---|---|---|
| a directory the solution relies on exists at task start in the reconstruction only | 21 | completion |
| a package or tool is installed in the reconstruction only | 32 | completion |
| a file exists in both, with different content | 42 | completion 40, replay 2 |
| a file the solution reads or runs exists in the reconstruction only | 12 | completion |
| base system changed (interpreter or pip behaviour, system tools) | 3 | completion |
| **environment-caused** | **110** | **completion 108, replay 2** |
| not an environment difference (a different or wrong attempt, or a brittle official test) | 40 | none |

- **Setup done in advance (53 cases, the first two rows).** The completion created the directory or installed the package, so the teacher never did, and its commands then fail in the original. In 49 of the 53 the source trajectory shows the original agent creating that directory or installing that package itself. That work was part of the solution, not of the initial state.
- **Content differences (42).** In 21, the completion replaced an unusual original with a conventional one: a 241-byte stub became a full generated log, a 30-record file became about 1,000 records, text placeholders became real archives. In 17, it invented content the trajectory never showed. In 2, it changed values in a fully restored file. The 2 replay cases are blank lines restored without their trailing whitespace, which breaks an exact-string patch.
- **The replay step is close to faithful.** It accounts for 2 of the 110.

**Reading.** The loss comes from the completion stage, and it leans one way: the completion works toward a solvable task, so it tends to do too much. The sufficiency judge asks only whether the environment is enough to solve the task, so it cannot see this kind of deviation. This fits C1, where the judge saturates.

**Limits.** The verdicts are model readings with a spot check, not human labels. The 40 non-environment cases and the 33 reverse cases show the size of ordinary run-to-run difference between two attempts by the same teacher, which this reading does not subtract.

## 6. Student results (registered analysis)

Sources: `runs/eval/v2/score/e1e2/{bootstrap.md,timeout_zero.md,diagnostics.csv}`. e1 and e2 ran 2026-11-28 05:52Z → 2026-11-29 11:31Z, 4,200 trials, 0 unresolved.

### 6.1 Pass rates

| row | tasks | pass (verifier) | pass (timeout = 0) | ended by the agent | pass given ended |
|---|---|---|---|---|---|
| Base (thinking off) | 600 | 24.7% | 22.3% | 69.3% | 32.2% |
| O | 600 | 21.8% | 18.5% | 52.8% | 35.0% |
| R1+ | 600 | 20.5% | 16.7% | 50.0% | 33.3% |
| R1v | 600 | 19.3% | 16.0% | 52.0% | 30.8% |
| R1 | 600 | 18.3% | 15.8% | 51.3% | 30.8% |
| Base native (thinking on), reference | 300 | 22.0% | 20.7% | 66.7% | 31.0% |
| S, reference | 300 | 17.0% | 13.7% | 51.0% | 26.8% |
| gate_a (pass-only), exploratory | 300 | 20.0% | 17.0% | 53.3% | 31.9% |
| gate_f (fail-only), exploratory | 300 | 22.3% | 18.7% | 59.0% | 31.6% |

For reference, the teacher passes 227 of the 600 (37.8%) through the API. That is a teacher reference, not a ceiling: it decodes outside the students' decode-limited 900 s.

### 6.2 Contrasts and the registered verdicts

| contrast | verifier, points [95% CI] | timeout = 0 |
|---|---|---|
| O − Base (**G1**) | −2.8 [−6.2, +0.7] | −3.8 [−7.2, −0.7] |
| R1 − Base | −6.3 [−9.5, −3.2] | −6.5 [−9.5, −3.5] |
| R1v − Base | −5.3 [−8.7, −2.0] | −6.3 [−9.3, −3.2] |
| R1+ − Base | −4.2 [−7.3, −1.0] | −5.7 [−8.7, −2.7] |
| O − R1 (full pipeline) | +3.5 [+0.3, +6.7] | +2.7 [−0.3, +5.8] |
| O − R1v (environment) | +2.5 [−0.7, +5.7] | +2.5 [−0.3, +5.2] |
| R1v − R1 (instruction) | +1.0 [−2.2, +4.2] | +0.2 [−2.7, +3.0] |
| R1+ − R1 (new tasks + verifier) | +2.2 [−0.8, +5.2] | +0.8 [−2.0, +3.7] |
| S − Base (300, reference) | −5.0 [−9.3, −0.7] | −7.0 [−11.0, −3.0] |
| Base thinking off − native (300) | +0.0 [−4.3, +4.3] | +0.0 [−4.3, +4.3] |
| gate_a − gate_f (300, G4) | −2.3 [−7.0, +2.7] | −1.7 [−6.0, +2.7] |

The verifier column comes from `bootstrap.md` and the timeout = 0 column from `timeout_zero.md`. The two files resample separately, so a verifier interval can differ in its last digit between them.

**Verdicts under rules G0–G6** (pre-registered on 2026-11-27, before any student trial on this data; they were written after an interim look at students trained on the discarded first run, in which no student beat Base either):
- **G0, preconditions:** met.
  - Each training file has the intersection's row count, with its sha recorded.
  - One recipe throughout, every adapter check passes, and Base is re-evaluated interleaved with the students.
- **G1, can the eval see training at all** (it passes if the lower bound of O − Base is above 0): **fails.** The lower bound of O − Base is −6.2.
  - So the retention ratio is not reported, and data sources are not ranked by training value.
  - Under timeout = 0, O − Base is significantly negative.
- **G2, wording for student-vs-student gaps:**
  - O − R1 excludes 0, so: "R1's pass rate is 3.5 points [0.3, 6.7] below O's". Because G1 fails, this is a pass-rate difference, not training value lost. Under timeout = 0 the interval reaches −0.3.
  - O − R1v spans 0: "R1v trails O by at most 5.7 points (95%)".
  - G2 would allow the decomposition, because O − R1 excludes 0. Under the G1-fail branch, however, data sources are not ranked and only bounds are reported. In any case, neither component (O − R1v, R1v − R1) excludes 0 on its own.
  - R1+ − R1 spans 0, so no gain is claimed.
- **G3:** see §5.
- **G4:** "no difference visible on 293 rows (−2.3, 95% CI [−7.0, +2.7])". Failure trajectories are not shown to be harmful at this scale.
- **G5, no student beat Base.** Registered wording, as made concrete after round e1 was seen and before any e2 result: "At 4B, about 1.1k unfiltered rows per group and 900 s per task, no trained student beat Base." The teacher behind those rows passes about 35% of its tasks. R1, R1v and R1+ are significantly below Base. The behavioural split (completion, pass after completion against Base and the teacher, timeouts and summarization) is in §7.
- **G6, stopping rule:** met for the registered analysis, not for the project as a whole.
  - The five registered students, their recipe and the eval set were never changed after the results.
  - G6 as written also bars adding data or students. The post-hoc round T2 did both: it generated new teacher data and trained a new student (o_v2c, 1,379 rows).
  - That round, and the other rounds in §8, were registered as post-hoc amendments before their own results and are labelled post hoc everywhere. None of them changes a registered number.

### 6.3 Pre-registered extras
- **Stratification by similarity to the training seeds** (within-domain terciles of nearest-seed similarity; `bootstrap.json` → `strata`).
  - O's lead over R1 and R1v sits entirely in the tercile most similar to the seeds: O − R1 +9.5 [+3.5, +15.6] and O − R1v +8.5 [+3.5, +14.1] there.
  - In the other two terciles both are within ±1 point.
  - The registered reading presents the in-distribution gap as an upper bound on generalizable loss.
- **TB2.1:** not run. Its trigger needed a student with a CI above Base on the 600 tasks.
- **R1v trigger:** superseded. The original plan trained R1v students only if the CI of O − R1 excluded 0. R1v became a headline row before any result, so the trigger no longer applied.

## 7. What training changed (descriptive)

**Imitation worked** (teacher-forced loss on the teacher's 600 held-out reference trajectories, `runs/eval_loss_teacher_ref/val_paired.json`).

| model | loss (nats per supervised token) |
|---|---|
| Base | 0.735 |
| O | 0.542 |
| R1+ | 0.543 |
| R1v | 0.545 |
| R1 | 0.547 |
| S | 0.776 |

The four re-solve students fit this teacher's held-out behaviour almost equally well, and far better than Base. S, trained on V3.2's trajectories, fits it worse than Base. The data source changed the imitation loss by under 0.006 nats, while the held-out pass rate fell.

**The students end fewer runs.**
- **At 900 s.** Base ended 69% of its trials itself, the re-solve students 50–53%. In the trials they ended, students were about as accurate as Base (31–35% vs 32%; this compares different task sets).
- **Over-length replies.** Every trained model hits the 8,192-token reply cap in more trials than Base. The rates are:
  - the re-solve students: O 21.8%, R1v 21.7%, R1+ 25.3%, R1 25.7% (of 600);
  - S 19.0%, gate_a 15.0% and gate_f 12.3% (of 300);
  - Base 2.2% (13/600).

  Each over-length reply costs up to about 190 s (from an independent post-hoc review of the transcripts; the counts were re-checked separately).
- **Parse failures** at 900 s rise from 0.17% of Base's turns to 1.0–2.1% of the students' (`runs/eval/v2/score/e1e2/diagnostics.csv`, after the 2026-12-01 fix that stopped counting Harbor's placeholder, §9). Most are JSON escaping errors in long inline scripts (a post-hoc reading of the failed turns). They waste 1–2% of turns.
- **Summarization.** Students summarize in more trials than Base: 54–58% vs 44%. Trials that summarize rarely pass, for Base and students alike: 8–12% with a summary, against 31–35% without. Long trials summarize, so this split describes outcomes and does not identify a cause.
- **Against the teacher.** The teacher reference ends essentially every trial itself (300/300 on the e1 tasks, `runs/teacher_ref/heldout_r1c/report.md`) and passes 37.8% of the 600. The students pass 31–35% of the trials they end, and Base 32%. These compare different trial sets.

**More time does not close the gap** (post-hoc 4 h check `p1h`: 150 tasks × the 5 headline rows, 4 h, TU's 500-turn cap; `runs/eval/v2/score/p1h/check_report.md`).

| row | pass at 4 h | 500-turn cap hit (of 150) |
|---|---|---|
| Base | 29.3% | 10 |
| O | 24.0% | 37 |
| R1v | 22.7% | 32 |
| R1 | 21.3% | 36 |
| R1+ | 19.3% | 32 |

- **Gaps at 4 h.** O − Base −5.3 [−12.0, +0.7] and R1 − Base −8.0 [−14.0, −2.7], so G1 fails again.
- **By agent-time budget**, the gap widens: O − Base is −3.3 at 900 s and −10.0 [−16.0, −4.0] at 3,600 s.
- **Tasks both rows ended on their own (about 110).** Students still pass fewer: O 32 vs Base 38, and R1 30 vs 39.
- **Reading.** "Non-termination, not wrong answers" holds only at 900 s, so it is retired as a general claim.

**The supported statement at both clocks** (registered post hoc, after the independent review): after training, a run that is not solved early rarely recovers. It more often produces over-length replies and loops. At 900 s this shows as timeouts; at 4 h as turn-cap hits and wrong answers the agent declares complete. The upstream cause is not identified. *(The transcript analyses in §7.1 later located the mechanism. Whether it comes from the data or from the training strength is still open.)*

**Ruled out by registered or descriptive evidence.**
- **Failure trajectories.** gate_a (pass-only) and gate_f (fail-only) do not differ (G4), and both end fewer runs than Base.
- **Truncation.** Only 3–5% of rows are truncated. gate_a, which admits no truncated row, behaves the same.
- **A lack of time.** See the 4 h check above.
- **A looping teacher.** See T1 in §8.

### 7.1 Where the students break (transcript analyses, post hoc)

Two independent transcript analyses (A and B) ran on 2026-12-02, after every result was in. They read existing transcripts only, with no new runs, and neither saw the other's work. Their scripts are not part of the repository.

They reached the same mechanism. The numbers marked ✓ were recomputed with separate code, from `runs/eval/v2/score/e1e2/trials.csv` and the trial transcripts.

**The deficit is in recovery, not in the first attempt.** Passes out of 600 (e1+e2) ✓:

| row | passes reached within 120 s | later passes | within 200 s | later |
|---|---|---|---|---|
| Base | 49 | 99 | 78 | 70 |
| O | 65 | 66 | 82 | 49 |
| R1+ | 58 | 65 | 67 | 56 |
| R1v | 52 | 64 | 65 | 51 |
| R1 | 43 | 67 | 59 | 51 |

- **O's own runs.** On the 317 trials O ended itself, O passed 111 and Base 100 on the same tasks. On the 283 trials O did not end, O passed 20 and Base 48 ✓. O's whole deficit is there.
- **First attempts.** The first large script fails about as often for O as for Base (70% vs 66%). The difference is what happens after the first failure. In the trials of all four re-solve students:
  - an error is followed by another error 50–51% of the time, against 40–41% for Base and the teacher;
  - five or more errors in a row occur in 28–32% of trials, against 15% for Base and 3% for the teacher.
- **The O − R1 gap is an early gap.** It lies in first-attempt quality: 65 vs 43 early passes, 66 vs 67 later. That fits R1's shorter, rewritten instructions (§4, C4).

**The mechanism.**
- **The repair habit was copied from the teacher.** These are turns that run an inline `python3 - <<` heredoc or `sed -i` ✓:

  | source | share of turns |
  |---|---|
  | Base | 2% |
  | the teacher in the O training rows | 24% |
  | the teacher on the 600 held-out tasks | 25% |
  | O | 32% |
  | R1 | 35% |
  | gate_a | 34% |
  | S, and the V3.2 data it was trained on | 2% and 1% |

  Base and S tend to rewrite whole files instead.
- **The patches miss.** For the students, an error follows 67–72% of patches; for the teacher, 34%. The students' own next turn admits that the patch failed in 32–36% of cases (teacher 7.5%, Base 11.6%).
  - A typical failing patch is a string replacement whose old text does not match the file exactly, or one that breaks indentation. The model then patches again.
  - Example: `runs/eval/v2/heldout/trials/e1.o_v2.medium_shard2__software_engineering_task_2913.r0.a1`, agent steps 5, 7, 27 and 35–45 ✓. Base finished the same task in 9 turns.
- **The data has no long recoveries.** 4.5–4.6% of O's supervised turns come at turn 20 or later; O spends 52% of its eval turns there.
  - After turn 20, O's per-turn chance of declaring completion falls to 0.2–0.9% (Base 1.6–2.4%).
  - "Current Terminal Screen" observations make up 0.8% of the training observations but 27% of O's observations after turn 20. The student then often reports that the output is missing.
- **Symptoms, not the cause.**
  - Over-length replies are repetition loops: 72–91% periodic, with a constant per-turn hazard. The presence penalty removes them, but the error rate per command does not move (36.7% → 37.3%).
  - After the harness's "Are you sure?" prompt, Base goes back to work in 78% of the trials it ended; the students in about 1%. On paired tasks this does not explain Base's passes.

**Verdicts both analyses agree on.**
- **Refuted.**
  - A train/serve mismatch: chat template, first message, generation prompt, completion protocol, masked turns and truncation all match.
  - Failure trajectories.
  - Missing summary handoffs: o_v2c learned to write handoffs and completion did not move.
  - Eval sampling as the cause of the pass deficit.
  - Overfitting in the usual sense: O's training loss 0.50–0.51 against 0.542 held out.
- **Supported.**
  - The teacher's style does not fit a 4B executor, in the form above.
  - The teacher's trajectories are too short to show recovery.
- **Not decidable from existing data:** the training strength (lr, epochs), the data size and the student size taken alone.

The analyses lean the same way on the upstream cause (A about 60%, B about 40% sure). They lean toward what this teacher's data teaches, rather than how strongly we trained on it. Separating the two needs a new training run. The analyses propose different runs:
- **Self-distillation control (B).** Base solves the 1,092 O training tasks, and one adapter is trained on its own unfiltered trajectories with the registered recipe. About 40 GPU-hours. If that adapter behaves like Base, the recipe is cleared.
- **Checkpoint sweep (A).** O is retrained with checkpoints every 12 steps, and 4 checkpoints are evaluated on 150 tasks. About 17 GPU-hours. It shows whether the habits appear as soon as the loss drops or only with more training.

Neither run was done: the project's aim is to show the quality of the reconstructed data, and §4–§5 measure that directly.

**Caveats.** Both analyses classify errors and admitted patch failures with text patterns, which nobody validated by hand. The hidden tests are never visible. Everything here is post hoc and descriptive, and none of it changes a registered result.

## 8. Post-hoc rounds (ledger)

Every round below was registered (design, primary measure and wording) before its own result existed, but after the student results were seen. Each is a diagnostic and changes no registered number. Sampling is presence_penalty 0 unless stated.

| round | why | design | result |
|---|---|---|---|
| **p1h** | Is the deficit the 900 s clock? | 150 tasks × 5 headline rows, TU's 4 h and 500 turns; 750/750 | Base's lead widened with time (§7). The clock does not explain the deficit. At 4 h the turn cap binds instead: trained rows 32–37 hits, Base 10. |
| **pp1** (wording revised before any pp1 contrast) | Does the eval's presence_penalty 0 cause the looping? The Qwen card recommends 1.5. | O and Base at 1.5 on the 300 e1 tasks, against the same rows in e1 | **Over-length:** O's over-length trials fell from 62 to 11 of 300. **Completion:** O rose +7.3 [+1.3, +13.3], and the O − Base completion gap moved from −16.0 to −6.0, a change of +10.0 [+2.3, +17.7]. **Pass did not move:** the change in the O − Base gap is −0.7 [−6.3, +5.0]. **Serving speed:** pp1 served about 20% faster than e1; at the speed-matched 752 s budget the completion gain is +4.7 [−1.7, +11.0]. |
| **pp2** | conditional on pp1 | the other students at 1.5 | **Not triggered.** The trigger needed a positive pass-gap change, and pp1's was −0.7. |
| **T1** | Does the teacher itself loop under the students' context settings? | teacher with summarization and a 40,960 context, on the 300 e1 tasks | Ended 300/300 trials itself, median 9 turns, 31 summarized. Pass 34.3% vs 36.7% without the settings: −2.3 [−6.3, +1.7]. $2.05. |
| **T2 / c2** (primary reference changed to c2r before any c2 trial ran) | Does training on teacher data with summary handoffs help? | 1,092 O tasks re-solved under the T1 settings (teacher pass 381/1,091; 114 summarized), trained as `o_v2c` (1,379 rows), evaluated on the 300 e1 tasks | **Primary:** completion o_v2c − o_v2 (c2r) +0.3 [−5.0, +5.7], the same at the speed-matched 873 s. **Pass:** −1.3 [−6.0, +3.3]. **Registered wording:** adding the summary handoffs the teacher produces under the eval's context settings (10% of trials) did not reduce non-termination; whether longer teacher trajectories would is not tested. **Over-length:** 17.3% vs 23.3%. |
| **c2r** | Same-condition reference for c2; pp1 had shown a serving-speed difference | o_v2 re-run with e1's settings, one model in flight | **Test–retest of o_v2 against e1:** completion +3.0 [−2.7, +8.7], pass +0.7 [−4.0, +5.3], over-length 23.3% vs 20.7%. c2r served about 15% faster than e1. So pp1's drop in over-length is the penalty's effect, while part of pp1's completion gain may come from serving speed. |

**The c2 near-replicate reading** (registered, descriptive). On pass, o_v2c − Base is −2.0 [−6.7, +2.7], beside o_v2 − Base at −0.7 [−5.3, +4.0]. Both are cross-round, with Base taken from e1.

**What the ledger rules out.**
- Presence penalty, summary handoffs in training, and the teacher's own behaviour under the eval's context settings each fail to explain the pass deficit.
- The penalty does fix the over-length symptom without raising pass. So over-length replies are a symptom, not the cause of the lower pass rate.

**Not tested:**
- longer teacher trajectories (T1 shows the teacher's turn count does not change under the eval's settings);
- other learning rates or epoch counts;
- more data;
- a larger student.

**No post-hoc round can turn G1 into a pass.** A setting under which O matches Base would need a fresh confirmatory run.

## 9. Limitations
- **Scale.** 4B with LoRA, about 1.1k rows per arm, against 27B–32B with full fine-tuning on 35.8k–264k rows in the papers. The G1 failure may be specific to this scale. We have no evidence either way.
- **Each arm is one training run, evaluated once per task.**
- **The eval clock is 900 s.** The 4 h check covers 150 tasks and 5 rows only.
- **The held-out tasks are in-distribution at the template level.** A TF-IDF similarity check on the first 150 held-out tasks (`analysis/near_dup.py`) found them as close to the seed pool as the seeds are to each other, with no near-duplicate pair. TB2.1, the only out-of-distribution set, did not run.
- **C6 cannot isolate verifier error.** Its suites are tied to the reconstructed environment and the R1 instruction, and the disagreement categories come from a sample read by one model reader (§4).
- **The audits are LLM-assisted.** The C5 audit and the leak review were done by model reviewers, then a second adjudication pass, not by people. Nothing in the C5 audit was executed. The exploit labels (§4.1) and the loss attribution (§5.1) are model readings too, each with a second pass on a sample.
- **The teacher reference decodes through the API**, so it is not bound by the students' 900 s in the same way.
- **The post-hoc rounds ran on different days** and with different serving mixes from e1. The c2r test–retest (+3.0 completion with no change of setting) gives the scale of that round effect.
- **A diagnostic fix after scoring.** `vm/eval/score.py` used to count Harbor's "Technical difficulties" placeholder as a model parse failure (155 turns, 84 of them in R1+ in p1h). It was fixed and the rounds were rescored on 2026-12-01. Only the parse-fail columns changed; every score file is byte-identical. The pre-fix copies are in `runs/eval/v2/score/<round>/pre_fix_20261201/`.
- **One T2 trial has an invalid reward** (c037, model_training_task_19723). Its verifier's `pip install torch` was stopped at the VM's disk floor. Its agent phase was complete, so the trajectory stays in o_v2c; there is no success filter.

## 10. Cost (our call logs and Harbor's per-trial usage)

| item | USD |
|---|---|
| pipeline: all model stages plus the R1, R1v and R1+ re-solves (`docs/data_analysis.md` §1.5) | 151.95 |
| O re-solves, counted trials | 7.31 |
| teacher reference, 600 held-out tasks | 3.60 |
| T1 + T2 (list; 14.28 peak-aware) | 11.10 |
| **total** | **173.96** |

The discarded first run (§3) cost a further $208.27 at peak-aware rates. Of its outputs, only the O re-solves are reused here: 661 of the 1,092 counted O trials, whose cost is in both figures.

Prices and the peak-aware rule: `docs/pricing.md`. GPU time (training, serving and the evals on rented 4090s) is not converted to USD here.

## 11. Where things are

In the repository:

| what | where |
|---|---|
| pipeline code and how to run it | `README.md`; `pipeline/`, `vm/`, `gpu/` |
| run configuration of the model stages | `docs/run_config.md` |
| data-side analyses | `docs/data_analysis.md`; `analysis/data_side.py`, `analysis/task_audit.py`, `analysis/leak_{scan,pack,final}.py` |
| replay transfer | `analysis/replay_transfer/` |
| verifier accuracy (C6) | `pipeline/cc/vacc_build.py` (build side), `analysis/verifier_accuracy.py` (scoring) |
| test validity of the new-task suites (§4.1) | `analysis/suite_flaky.py`, `analysis/exploit_probe.py` |
| evaluation and scoring | `vm/eval/` |
| SFT file format and statistics | `docs/dataset_card.md` |
| departures from the papers | `docs/paper_deviations.md` |
| API prices | `docs/pricing.md` |
| engineering pitfalls | `docs/pitfalls.md` |

Local run outputs (not in the repository):

| what | where |
|---|---|
| data-side outputs | `runs/analysis/v2/`, `runs/analysis/c5_v2/`, `runs/analysis/leak_v2/` |
| replay transfer | `runs/analysis/replay_transfer/` |
| SFT files and their metadata | `data/sft/*_v2.jsonl`, `*.meta.json` |
| eval scores | `runs/eval/v2/score/{e1e2,p1h,pp1,c2r,c2}/` |
| verifier accuracy (C6) | `runs/pipeline/rerun_cc/vacc/{report.md,report.json,eval_o.jsonl,eval_r1.jsonl}` |
| test validity (§4.1) | `runs/pipeline/rerun_cc/m3_flaky.{json,jsonl}`, `runs/pipeline/rerun_cc/exploit/{report.json,results.jsonl,classify.jsonl}` |
| environment-loss attribution (§5.1) | `runs/analysis/env_loss/` |
| adapters | `runs/sft_backup/` (copies of every served adapter) |
