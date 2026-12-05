# Pre-registered analysis plan

Written 2026-11-24, **before any student result exists**. Changes after that point are appended at the bottom with a date and a reason; earlier text is never edited. Inputs to this plan: the lead's draft and the Fable consult of 2026-11-24.

## 1. What each comparison is allowed to claim
| Comparison | Name in the report | Why |
|---|---|---|
| O vs R1 | **end-to-end pipeline loss** (environment + intent recovery) | R1 uses TU's `core_objective`, which by design moves output format and constraints out of the instruction (C.1). O uses the full original instruction. |
| O vs R1v | **environment loss** | R1v uses the same reconstructed environments as R1, with the verbatim original instruction taken from the trajectory. Only claimed if R1v is trained (see §4). |
| R1v vs R1 | instruction-recovery loss | Same condition as above. |
| R1+ vs R1 | gain from same-environment Single-WS tasks plus verifier filtering | Expected ≈ 0 (TU Table 10, query expansion 53.2→53.8, sd 3.3–4.1). |
| S | reference row only | Its teacher is V3.2, not V4.1-Flash. |

TU-faithful intent recovery: only `core_objective` becomes the R1 instruction. TU C.1 has no released code; it says "a single-round trajectory uses its sole substantive user request directly". We read that sentence as describing the input to recovery, not as permission to skip it. This is our interpretation and is stated as such.

## 2. Task set and data
- **Seed population.** Trajectories whose *final* workspace passes TU's seed filter (≥5 files, ≥100 lines). Every result is conditional on "reconstructable trajectories", and the report says so.
- **Held-out exclusion.** The 150 held-out original tasks and all their trajectories are removed from the seed pool, keyed by (subset, task). Near-duplicates between seeds and held-out tasks are measured with instruction similarity. The O-vs-R1 gap is also reported stratified by each held-out task's nearest-seed similarity. The in-distribution gap is presented as an upper bound on generalizable loss.
- **Same tasks in every group.** The final training task set is the *intersection* of tasks that survive replay, completion, the sufficiency judge, and a successful re-solve run in every group (a run that executed, regardless of pass or fail). S, O, R1 and R1v all train on exactly this set, one trajectory per task. Pipeline yield is reported separately as a funnel.
- **No success filtering** for S, O, R1 or R1v. The teacher's official pass rate on O, and its replay-transfer rate on R1 and R1v, are reported only as context. R1+ adds verifier-passed Single-WS trajectories on top of all of R1, following TU.

## 3. Training and evaluation protocol (fixed in advance)
- **Training.** Qwen3.5-4B LoRA, r=64 on all linear layers, a learning rate chosen once in the pilot and then frozen, **2 epochs** over each group's set, maximum length 32k, the same chat template, 2 seeds. Epochs are fixed rather than steps or tokens; the token and turn counts per group are reported so a reader can judge the budget difference.
- **Evaluation.** 150 held-out original tasks × 3 runs, through Harbor with `MtuStudentTerminus2`: summarization off, history think inline, a 40,960 context, official tests. *[Correction 2026-12-02: superseded; the student evals ran with summarization on at 32,960 (user decision 2026-11-26 ~16:30Z in `docs/decisions.md`; amendment of 2026-11-27 ~17:30Z).]* TB2.1 × 3 runs serves as an out-of-distribution reference. Base runs in its native setup (official template, no history think); the pilot also measures Base under our harness.
- **Failed trials.** A trial that ends in an agent exception or timeout counts as a failure, with score 0. This includes context overflow at 40,960, since summarization is off and Terminus-2 then raises instead of trimming history. Counts are reported per group.
- **Sampling.** vLLM serves with `temperature=0.6, top_p=0.95, top_k=20`. These are the Qwen3.5 model card's thinking-mode settings for precise coding tasks, set server-side so every group uses the same values.
- **Unit of analysis.** The task. A task's score is its mean pass over 3 runs × 2 seeds.
- **Statistics.**
  - Paired bootstrap over tasks, 10,000 resamples, 95% CI.
  - Lead with absolute differences in pass rate.
  - The retention ratio (R1−Base)/(O−Base) is reported only with its bootstrap CI, and only if the CI of O−Base excludes 0.
  - Two seeds cannot estimate seed variance, and the report says so.

## 4. Trigger rule for training R1v
- R1v *re-solve data* is collected in stage 3 regardless of results: about 1,000 V4.1-Flash runs in the same environments, with no new reconstruction. It costs no training.
- R1v *students* (2 seeds plus evals) are trained **if and only if** the lower bound of the paired 95% CI of (O − R1) is above 0. Otherwise the report states "the O–R1 gap is within noise and cannot be decomposed".
- If the rule triggers, the order of R1v relative to R1+ (M3) needs the user's sign-off.

## 5. Diagnostics (no training needed)
1. **Replay transfer.** Run each re-solve's command stream in a fresh original container, then the official tests. Done for R1 and R1v, giving a data-side split of instruction vs environment.
2. **Noise floor.** Replay O's own command streams in fresh original containers. Failures there measure replay brittleness itself.
3. **Test-anchored instruction coverage.** For each task, find which paths, field names and formats asserted by the official tests appear in `core_objective` (string match, no judge), and compare against the verbatim instruction.
4. **Student-side test split.** Split each held-out task's test functions into format/path/schema vs content/logic. If R1's deficit vs O is concentrated in the first group, the instruction is implicated.
5. **Dose-response.** Report the transfer rate and the student gap by tercile of per-task reconstruction fidelity, using exact-content recall from replay plus completion. A monotone trend is the strongest causal evidence that the environment matters.

## Amendments (appended; dated; all made before any student result exists)

### 2026-11-24 — length handling, after pilot measurements and the second Fable consult
- **Over-length trajectories are truncated, not dropped.** A trajectory longer than the training max length is cut at the last complete assistant turn that fits, and its task stays in the set. This is what NVIDIA does: "a nontrivial subset exceeds this limit and is truncated by SFT" (2602.21193 §5.5). Dropping by length would be outcome-related: long trajectories mean hard tasks or troubled environments, so dropping them would pull O−R1 toward 0. The intersection rule in §2 is unchanged.
- **Reported per group:** the over-length rate, the truncated-token share, think chars per trajectory, and the turn-cap overflow rate. A group with more than about 10% truncated is a gate failure for that design, not a footnote.
- **Reference configs** (TU Table 20):
  - Nemotron-Terminal eval: context 40,960, turn max 8,192, summarization threshold 32,960, thinking on, interleaved off.
  - TU's own eval: context 262,144, turn max 65,536, interleaved on.
  - Our original design combined TU's history think with NVIDIA's 4B budgets. That only works with a short-thinking teacher. The teacher choice, and with it the thinking format, is pending the user's decision; see docs/decisions.md.
- Base context overflow at 40,960 (40% in the pilot) may partly be a harness effect: NVIDIA summarizes at 32,960, while we have summarization off. *[Correction 2026-12-02: superseded; student evals run with summarization on at 32,960.]* The overflow rate is reported for every group and counted as a fail uniformly. A Base row with NVIDIA's settings may be added as a reference.

### 2026-11-25 — non-thinking teacher and students (follows the teacher decision in docs/decisions.md)
- **Thinking format.** All re-solve groups (O, R1, R1v, R1+) use V4.1-Flash with thinking disabled, so their students are non-thinking. Training renders assistant turns without think; evaluation uses the chat template with `enable_thinking=False`. "History think inline" in §3 now applies only to thinking-mode rows (Base native, `s_think`).
- **Rows.**
  - Base native: official template, thinking on, as first registered.
  - Base thinking-off: the same harness and settings as the students. This is the comparison row for every trained group.
  - S: trained with think stripped, evaluated thinking-off. This is the reference row.
  - `s_think`: trained with think, evaluated thinking-on. This is a calibration of the format change, not a headline comparison.
- **Sampling (replaces §3 "Sampling" for thinking-off rows).** `temperature=0.7, top_p=0.8, top_k=20, min_p=0`, which is the Qwen3.5 model card's "non-thinking mode for general tasks" setting. Exception: `presence_penalty=0` instead of the card's 1.5. Every Terminus-2 turn must repeat the same JSON keys (`analysis`, `plan`, `commands`, `keystrokes`, `duration`), a presence penalty works directly against that format, and the card itself describes the penalty as adjustable between 0 and 2. Thinking-on rows keep `temperature=0.6, top_p=0.95, top_k=20, presence_penalty=0`. All values are identical across the compared groups, and they are fixed now, before any student result exists.
- **Near-duplicate stratification (§2), defined after measuring similarity and before any student result.** The near-dup check (`analysis/near_dup.py`, `docs/near_dup_report.md`) found no duplicates. Every held-out task has a same-template sibling among the seeds, and held-out tasks are as close to the seeds as seeds are to each other. Raw word-TF-IDF cosine depends strongly on domain: file_operations sits low, security high. The primary stratifier is therefore the tercile of nearest-seed cosine ranked *within each domain* (`tercile_within_domain`). Raw-cosine terciles are secondary and always shown with their domain mix. No regression.
- **Verifier infrastructure failures (all evals, held-out and TB2.1).** A failed network install in the verifier shows up as reward 0 with no exception, and the verifier cannot be re-run alone because it runs inside the agent's container. A trial is *suspect* if it has reward 0 AND (no `verifier/ctrf.json` OR its test output matches the fetch-error regex in `vm/tb21/PLAN.md`), or if it has a verifier exception. A suspect trial is re-run once, whole, and the second result is kept. If the re-run is suspect again it scores 0. Agent exceptions and timeouts are never re-run. The rule is identical for every model, and the re-run counts are reported per model.
  - *Amendment 2026-11-25 ~22:30Z (lead):* the "reward 0 AND" condition is dropped, so the suspect rule never looks at the outcome: suspect = verifier exception, OR (no exception AND (no `verifier/ctrf.json` OR fetch-error signature)). Exact rule in `vm/eval/README.md`. On the 330 finished pilot trials it flags the same trials as before. Infra failures (vLLM/API errors, environment-start failures, cancelled) are re-run up to 3 times; a (task, run) still unresolved is excluded from every row, and the count is reported.
  - *Amendment 2026-11-25 ~23:00Z (lead):* `TerminalLost` (the agent's tmux shell disappears mid-trial) scores 0 like an agent exception, but only with positive evidence that the agent caused it: (a) the tmux socket dir is gone ("error connecting to /tmp/tmux-0/default"), which only a process inside the container can do, or (b) the saved pane ends in the shell's "logout" (the agent ran `exit`). A send-keys failure without (a) or (b) is infra and re-run. Seen in 1/330 pilot trials (`rm -rf *` in /tmp) and 1 dry-run trial (`exit` from a broken heredoc). Rule in `vm/eval/README.md`; per-row counts in rows.csv.
- **Rejected assistant turns are kept in context but excluded from the loss (all groups, both S variants).** An assistant turn counts as rejected when Terminus-2's next message is its parse/format error reply. In main_c000 these were output-limit overflows: about 8k-token turns cut off mid-JSON, in 4 of 60 trials. Training on them would teach unterminated JSON. Keeping them in context preserves the teacher's recovery turns that follow. Turns accepted with only the lenient "extra text" warning stay trained. The teacher's per-turn output limit stays equal to the eval turn limit. The count of rejected turns and their masked-token share are reported per group.
- **Training max length raised from 32,768 to 40,960, the eval context. This replaces "maximum length 32k" in §3.** Training on sequences up to the eval context covers exactly the regime the student faces, and anything longer is unusable at eval. Truncation at 32k was asymmetric: R1's truncated-token share in main_c000 was 4.2% against O's 1.8%. It removes the endings of the hardest trajectories, which would bias O−R1. The over-length rule (truncate at the last complete assistant turn) is unchanged. NVIDIA trains at 32,768 and evaluates at 40,960; we state this departure in the report.
- **Per-turn output cap at eval: `max_tokens=8192` for every row.** This is NVIDIA's eval turn max. It is also the teacher's effective cap: no max_tokens is sent, so DeepSeek's non-thinking default of 8K applies. Teacher turns that hit it were rejected by Terminus-2, then recovered from, and are masked from the loss. vLLM clamps max_tokens against the remaining context, so the 40,960 context is fully usable. Base row 1 was started without the cap. A cap changes a trial only if some completion exceeds 8,192 tokens, so exactly those row-1 trials are re-run once with the cap. (Correction to an earlier note: the teacher's cap comes from the API default, not from a setting of ours. The "exceeded 393216 tokens" text in Terminus-2's error reply is litellm's registry maximum, not the cap that applied.)
- **One training run per student, with a fixed seed. This replaces "2 seeds" in §3 and §4.** (user decision, budget) Each student (S, O, R1, R1+, `s_think`; R1v if triggered) is trained once with a fixed, recorded seed. A task's score is its mean pass over the 3 eval runs. The paired bootstrap covers task sampling and eval sampling, but training-run variance is not estimated. The report states this as a limitation and treats a small gap as suggestive, not conclusive. The R1v trigger rule (§4) is unchanged apart from "2 seeds".
- **Eval design (decided after a Fable consult, before any student result).**
  - Held-out: k=3 runs per model for Base thinking-off and every student. Base native, a reference row, gets k=1. Going from k=3 to k=6 narrows the 95% half-width of a paired difference by only about 0.5 points at 150 tasks, for double the cost: the floor is set by the number of tasks, not by repeats. Expanding the held-out set (e.g. 300 × 2) is being checked for feasibility and would be logged as its own amendment.
  - TB2.1: k=3 for Base thinking-off, O and R1 only. R1+ is added only if it separates from R1 on held-out. This deviates from TU's 6 runs: TU uses its runs to rank ablation arms of a 27B model at about 50% pass, while ours yields a descriptive OOD number. Reported both as mean ± std over runs (the papers' format) and as a task-bootstrap CI.
  - All compared models (Base thinking-off and students) are evaluated interleaved in time from one vLLM serving all adapters, so that shared-VM load cannot become a group difference. The Base thinking-off row started on 2026-11-25 during the main run counts only as a pilot (noise estimate, harness check); Base is re-evaluated together with the students.
  - Infrastructure failures are retried, not scored 0, per the existing rules, with counts reported per model. The per-task pass matrix is kept, so reliable O-vs-R1 flips can be shown as examples.
  - Wording: a non-significant gap is stated as a bound ("R1 is within X points of O, 95%"), never as "no loss".
- **Held-out set expanded from 150 to 300 tasks; repeats set per row.** Decided after the Fable consult and a feasibility check; no student result exists yet.
  - The extra 150 come from the same eligibility rules and stratified draw as `pipeline/select_sets.py` (RNG 20261124+1), with the same per-cell allocation as the first 150. They have the same near-duplicate profile against the seeds (median word cosine 0.176 vs 0.173, 0 pairs over 0.8) and the same build/verify profile (all FROM mtu-base, about 2/3 need PyPI at verify time). The candidate list is `runs/heldout_expand/candidates_150.csv`.
  - Repeats: k=2 for the rows in the headline comparisons (Base thinking-off, O, R1, R1+, and R1v if triggered); k=1 for the reference rows (s_nothink, s_think, Base native).
  - Rationale: the Base pilot measured within-task variance v = 0.043, with only 8.5% of tasks showing mixed outcomes, so repeats buy little, and the CI floor is set by the number of tasks. With v = 0.043, the 95% half-width of a paired difference is about ±4.1 points at 300×2 vs ±5.5 at 150×3, for +33% trials on the headline rows. Total eval trials are about 10% above the previous plan.
  - Near-duplicate strata (within-domain terciles) are recomputed on all 300. The original 150 stay identifiable (`batch` column).
- **`s_think` is now conditional (after a Fable first-principles review).** It is trained only if a reported claim depends on "S is clearly below O", to rule out that stripping think caused the gap. S is a reference row only: its teacher (V3.2, thinking on) differs from O/R1, so S vs O is not a clean comparison. The headline needs only Base, O and R1. The reconstruction yield (seeds judged sufficient, about 89% here vs TU's 93.5%) is reported next to O−R1, since the intersection rule drops insufficient seeds from every group.
- **Completion leaks (pre-registered before any student result).** The primary analysis keeps leak-flagged seeds: it measures the pipeline as built. The sensitivity analysis drops, from all groups, every seed whose completion pre-created a non-empty file the task asks the solver to produce ("deliverable written"); the list is in docs/main_run_progress.md with severity tags. The leak rate is reported against TU's spot check (0 leaks in 30).

### 2026-11-26 ~11:00Z — made AFTER an interim look at b1 (post-peek; disclosed)
Unlike every amendment above, this one was written after student results existed. At ~10:15Z the lead and the user saw interim per-row b1 results (~25% of items), including O−R1. The consultant who advised on these changes (Fable) saw only pooled students vs Base. Rationale and evidence: `docs/decisions.md` 2026-11-26 "Direction review" and `runs/analysis/direction_review_20261126/`.
- **The primary analysis is unchanged and reported first.** Sections 1–3 and the amendments above stand as written: rows, k, timeout, sampling, n=24, metric, bootstrap, and the retention-ratio condition. Nothing registered is dropped from b1.
- **Added rows and conditions (post-peek, labelled as such wherever reported):**
  - **R1v** is evaluated at k=1 in b2 as a reference row. It is no longer gated on §4's trigger. It is reported against R1 within b2, and makes the result robust to the alternative reading of TU C.1.
  - **R1+−R1 estimator, fixed before b2 starts.** Primary: paired over tasks, R1+'s 2 b2 runs against all 3 R1 runs (2 in b1, 1 b2 anchor), with R1's b1→b2 drift reported. Sensitivity: R1+ against the b2 anchor only. Reported as a 95% CI bound, with no non-inferiority test.
  - **Exploratory summarization-on probe.** Base thinking-off and O, 100 held-out tasks drawn with seed 20261127, k=1, Terminus-2 summarization at NVIDIA's threshold of 32,960, same server and n. Its task list and config hash are recorded in `vm/eval/PLAN.md` before the first probe trial. It is reported whatever it shows and is never substituted for the primary.
  - **TB2.1** runs Base thinking-off and R1 at k=3. O is dropped from TB2.1. No TB2.1 number is reported before a 13-gram decontamination check of all SFT rows against TB2.1.
- **Not evaluated:** R1_half+ and s_think (s_think's training is cancelled).
  - The R1_half gate in `docs/decisions.md` is declared moot: its question was whether the eval can see more data, and students ≈ Base already answers it.
  - R1_half stays in b1 as registered and is reported.
- **Descriptive analyses (no inference claimed):**
  - per row, and paired per headline pair, the finished share (no overflow, timeout or agent exception) × pass-given-finished;
  - harness-warning and parse-failure rates per turn;
  - pooled students − Base, split by whether the teacher solved the task's nearest training sibling;
  - teacher-forced loss of Base and each adapter on the excluded seeds' O trajectories (`data/sft/val_o_excluded.jsonl`).
- **Wording rule.** O≈R1 is never stated as "training value preserved". The eval may not be able to see environment quality: TU Table 5 puts replay-only and completed environments within their sds. Pipeline value is reported from data-side evidence first:
  - replay transfer as functional fidelity, with O's own replay as the noise floor;
  - verifier accuracy;
  - task-quality audit;
  - instruction coverage;
  - funnel and cost.

### 2026-11-26 ~12:10Z — Filtered-data gate (exploratory, post-interim; written BEFORE any filtered arm is built or trained)
Requested by the user (stop-loss: no new data generation and no larger model, but curated data may make SFT effective at this scale). Designed with a Fable consult (`runs/analysis/direction_review_20261126/`). The registered analysis is unchanged and reported first. These arms are labelled exploratory and post-interim wherever reported.
- **Arms.** All are built from existing data, with no new API calls. Seed lists, selection rules and sha256 go in `data/sft/candidates/*.meta.json`.
  - **A, O-pass:** O rows whose own trial has official reward exactly 1.0 (363 before the rubric). This is the instrument check.
  - **B, SWS-verified:** verified Single-WS rows (the 388 new R1+ rows) that also pass the frozen static gate (`analysis/m3_static_check.py`, sha256 prefix 44417c96e780fdb2). This is the pipeline claim: verifier-filtered synthetic data produced in reconstructed environments.
  - **F, O-fail:** O rows with official reward exactly 0.0. Trained now; evaluated only if A wins.
  - The 3 O rows with no official reward (verifier timeouts) are in no arm.
- **Admission rubric.** The same for every arm and blind to tests. A row is admitted only if:
  - it ends in a confirmed `task_complete`;
  - it was not truncated;
  - it has no harness-rejected turn;
  - no assistant turn exceeds 16,000 characters;
  - it has at most 28,000 tokens.
  The rubric targets the long-turn degeneration seen in 16–20% of student trials (v1 interim eval: per-turn max_tokens overflows, `analysis/degeneration.py`; its output file was not kept. *Reference corrected 2026-12-01: the earlier citation `runs/analysis/degeneration.md` never existed.*)
- **Matching.** Every arm has the same number of rows: the size of the smallest arm after all filters, drawn by seeded random subsample (seed 20261127). Supervised tokens, optimizer steps, and the task-tier and domain mix are reported per arm. No re-weighting.
- **Recipe.** One config for A, B and F: Qwen3.5-4B, LoRA r64 on all linear layers, lr 1e-4 cosine, seed 1, max length 40,960. Epochs and grad_accum follow a rule fixed now, applied to the current adapters' loss on `data/sft/val_o_excluded.jsonl`:
  - if (Base − adapter) val-loss reduction is ≥ half of the (Base − adapter) train-sample reduction, averaged over o and r1: **3 epochs, grad_accum 8**;
  - otherwise: **2 epochs, grad_accum 5**.
  Per-epoch adapters are saved, and only the final adapter is evaluated. Val loss is recorded as a diagnostic, never used to select.
- **Gate batch.** Runs after b1 and before b2, on the same server at n=24.
  - Run 1: A, B and a Base thinking-off anchor, all 300 tasks (900 trials).
  - Futility look after run 1: an arm whose paired mean difference from Base (all Base runs) is ≤ 0 gets no run 2. The look can only stop an arm, never declare a win.
  - Run 2 for the surviving arms.
- **Estimator.** Paired bootstrap over the 300 tasks, 10,000 resamples: the arm (all its gate runs) against all 3 Base thinking-off runs (2 from b1, 1 gate anchor). Base's b1→gate drift is reported, and the anchor-only contrast is a sensitivity analysis.
- **Outcomes**, fixed now:
  - CI lower bound > 0: **beats Base**;
  - point estimate ≥ +3 with a CI crossing 0: **suggestive**, reported as such, with no further spending;
  - otherwise: **null**.
  - Two arms, no multiplicity correction, both reported.
- **Readings.**
  - B − Base is the pipeline claim.
  - A − Base is the instrument check: can this recipe at this size beat Base with oracle-filtered, in-distribution data?
  - A − B is descriptive only, because task source (held-out tasks are original NVIDIA tasks), filter precision (official tests vs a verifier) and length all differ.
  - A null on A means this instrument cannot rank data arms. The write-up then leads with the data-side evidence.
- **Branches**, fixed now. No new arms after the gate result.
  - **If A wins:**
    - evaluate F at k=2, a size-matched success-vs-failure comparison;
    - build C from R1v rows whose replay transfer passes in the original environment (same rubric, matched size), then train and evaluate it. C is an oracle filter: an analysis arm, not a pipeline capability.
  - **If B wins:** TB2.1 with Base thinking-off and B at k=3. It replaces the Base + R1 TB2.1.
  - **If B doesn't win:** no TB2.1.
  - **b2 runs after the gate:**
    - if neither A nor B wins, b2 is reduced to R1+ k=1, R1 anchor k=1 and R1v k=1 (900 trials), a futility reduction declared now;
    - otherwise b2 runs as registered (1,200 trials).
- **Dropped now:** the exploratory summarization-on probe and the low-load sensitivity check, on cost (the user's stop-loss instruction). Neither ran.
- **Data-side companion (no training):** the R1v replay-transfer pass count over 984, against O's 363/984 official passes. It's the data half of C, and comes from the replay bulk run.
- *Clarification ~12:40Z, before any gate arm is trained:* if A wins, F runs in its own batch: gate_f at k=2 plus a gate_a anchor at k=1, at the same n.
  - Primary pair: **A − F**, paired over tasks, using all of A's runs against all of F's runs. This is size-matched success-only vs failure-only data.
  - Sensitivity: the in-batch gate_a anchor against F.
  - Descriptive: F − Base, using all Base runs.

### 2026-11-27 ~17:00Z — training recipe (after b1, post-peek; it records the recipe b1 already used and changes nothing)
- Replaces §3's "a learning rate chosen once in the pilot and then frozen": the lr is 1e-4, the plan's starting value, and is not tuned. The aim is the papers' method, not tuned hyperparameters (user decision; docs/decisions.md 2026-11-27).
- Registered in full, for all five students (S, O, R1, R1v, R1+): LoRA r64, α 128, dropout 0.05, all linear layers; lr 1e-4, cosine, 3% warmup; AdamW at library defaults; batch 1 × grad_accum 16 (effective 16, the script default used by b1); 2 epochs; max length 40,960; seed 1; one run each.

### 2026-11-27 ~17:30Z — stage-4 eval design for the re-run students (after b1, post-peek; before any re-run student trial)
Approved by the user ("之前那几个决定就按照建议的来…换成新题也行"). Source: Sonnet's plan (`runs/analysis/direction_review_20261127/sonnet_training_review.md`, D1–D6 and G0–G6) with Fable's changes (`fable_review_D1-D6.md`). It replaces the b1/b2/gate batch structure of the 2026-11-26 amendments for the re-run students. b1 (old pipeline, summarization off) stays void.
- **600 held-out tasks, k=1 each, in two rounds.** This replaces "300 tasks, k=2 for the headline rows".
  - Round 1 is the existing 300.
  - Round 2 is 300 new tasks, drawn before any re-run student trial. They follow the eligibility rules and per-cell stratified draw of `pipeline/select_sets.py` and the 150→300 expansion (RNG 20261124+2). Every (subset, task) of the seed pool and the existing 300 is excluded. The near-duplicate and build/verify checks are the same as before. The round-2 list and its sha are recorded in `vm/eval/PLAN.md` before its first trial.
  - Rationale: at the same trials per row, 600×1 gives about ±2.9 on a paired difference against ±3.4 at 300×2 (Fable's corrected variance), so G1 has more power.
  - Fallback: if the new tasks aren't ready, or fail their checks, round 2 repeats the 300 (the previous 300×2 design). The report says which one ran.
- **Rows.** All rows run on one vLLM on one GPU, at the registered settings: summarization on at 32,960, thinking off, 0.7/0.8/20, 900 s, n=24, the existing infra-retry rules.
  - Headline rows run both rounds: Base thinking-off, O, R1, R1v, R1+. R1v is a headline row (D1).
  - Reference rows run round 1 only: S (s_nothink), Base native, gate_a, gate_f.
- **Order (D2).** Within each round, every row is interleaved, with the (row, task) order randomized under a recorded seed. Round 1 completes before round 2 starts. Every headline row runs each task in the same round, so drift between rounds cancels in the paired differences. Base round 1 vs round 2 compares different tasks and is reported descriptively only. Reference rows are compared with Base round 1.
- **Contrasts.** All are paired over tasks, with 10,000 bootstrap resamples:
  - O − R1v: environment loss;
  - O − R1: full-pipeline loss;
  - R1v − R1: instruction-recovery loss;
  - R1+ − R1: new tasks plus verifier filtering;
  - each student − Base.
  The retention ratio (R − Base)/(O − Base) is reported only if G1 passes. Every difference is shown next to the eval's minimum detectable gap, recomputed after round 1.
- **Decision rules G0–G6** are Sonnet's §6, with Fable's addition: if O − Base fails G1 while O − R is significant, the result is worded as a pass-rate difference, not as training value lost.
- **Per-row diagnostics** (descriptive): completion rate × pass rate given completion, format-warning rate, summarization count, and pass rate split by "at least one summarization" vs none. The students never saw a summary handoff in training.
- **gate_a / gate_f (D6).** Descriptive only: A − F, and each against Base. Never compared with the main O, because data, recipe and size all differ.
- **Teacher reference (D4).** The re-solve teacher (`vm/harbor_run.sh teacher-nothink`, the O re-solve config) runs all 600 held-out tasks at k=1.
  - It is called a teacher reference, not a ceiling: the teacher decodes through the API, so it isn't bound by the students' decode-limited 900 s.
  - Its trajectories stay outside `data/sft/`.
  - They replace the retired `val_o_excluded.jsonl` (82 of its 116 seeds are in `train_seeds_v2.txt`) for the teacher-forced loss sanity check only, and are never used to select anything.
- **TB2.1 (D3).** It runs only if at least one of O, R1, R1v, R1+ has a 95% CI lower bound above 0 against Base on the 600 held-out tasks.
  - It then runs Base thinking-off and R1 at k=3, plus the passing row with the largest point estimate if that isn't R1.
  - A 13-gram decontamination of all v2 SFT rows against TB2.1 comes first.
  - This replaces the gate_b branch. If TB2.1 isn't triggered, the report carries no TB2.1 number and says why.
- **Replay transfer (D5).** O and R1v run on all 1,092 seeds.
  - R1's first tranche is 300 seeds, fixed now by the verifier-accuracy study's own selection rule (`docs/verifier_accuracy_study.md`) with n=300. The study's 200 seeds are a subset of it.
  - The rest of R1 runs after the eval. Replay pauses while the eval runs.
- **Near-duplicate strata** (within-domain terciles) are recomputed on all 600 tasks against the 1,092 v2 seeds before any result.
- **Completion leak sets for the re-run (fixed ~18:30Z, before any re-run student result; `runs/analysis/leak_v2/`).** The v1 drop set no longer applies.
  - All 1,100 re-run completions were reviewed with the v1 method. 0 wrote a deliverable, so the registered sensitivity set (`drop_set_v2.txt`, sha e3b0c442…) is empty and that analysis equals the primary. The leak rate is 0/1,100 against TU's 0/30.
  - Ten seeds are ambiguous; all 10 are in the intersection. The lead tags them benign under the registered definition ("a working requested output"):
    - 3 completions created the unfixed input the task says to fix in place;
    - 7 changed only Makefile spaces to tabs, with every listed bug left in place.
  - These 10 form a secondary "literal-path reading" sensitivity set: `drop_set_v2_alt_*`, B+C, sha 70712faf….

### 2026-11-28 ~05:30Z — eval serving: three vLLM replicas, round 1 restarted (after the e1 start; decided from pooled process statistics only, before any per-row e1 result was computed)
Approved by the user ("按B方案来"). An independent reviewer agreed with this option and with a full restart of round 1; its conditions are folded in below. Rationale and numbers: `docs/decisions.md` 2026-11-28.
- **Why.** At 3 h into e1 (375 trials, pooled over rows), 56% of trials ended in AgentTimeout, LLM-bound (median LLM time 772 s of 900 s). 169 of the 209 timeouts had started a summarization, at a median 33,685 context tokens and 659 s elapsed, and only 3 of 172 summarized trials finished. At ~25 tok/s per stream, the registered summarization at 32,960 was practically inert. *(Note 2026-12-01: ~25 tok/s held for the single-replica run at the time: output tokens per agent-second were 22.1 before the 05:52Z switch against 34.6 after it, median over e1 trials. On three replicas, output tokens per LLM-second are about 42–44 for every row. Source: `runs/analysis/sft_attribution_check_20261201/critic.md` (median n_output_tokens/llm_secs over e1 trials; per-round serving tables in `runs/eval/v2/score/pp1/contrasts/contrasts.md` and `runs/eval/v2/score/c2/contrasts/contrasts.md`).)*
- **Replaces** "All rows run on one vLLM on one GPU" in the 2026-11-27 ~17:30Z amendment, and the no-second-replica rationale in `docs/decisions.md` 2026-11-26 ("Eval serving load is a controlled condition").
- **New condition**, for every row and both rounds:
  - three identical vLLM replicas on GPUs 0–2 of the same server, each with the same vLLM, flags, chat template and 7 adapters;
  - the same total n=24 concurrent trials;
  - everything else unchanged: summarization at 32,960, thinking off, 0.7/0.8/20, 900 s, the infra-retry rules.
- **Routing ignores the row.** Each trial goes, at its start, to the replica with the fewest in-flight trials (ties go to the lowest index). All of its requests, summary sub-calls included, go to that replica. The replica id is logged for every trial.
- **Verification before the first trial.** For each replica: the template sha, the flags, and every adapter's logprob against its check_adapter value, as for GPU 0.
- **Replica failure.** Trials in flight on a replica that dies count as infrastructure failures and are re-run.
- **Round 1 restarts from scratch.**
  - Every e1 trial started before the switch is superseded by its start time, never by its outcome. Its (row, task) is re-run under the new condition with a new attempt name.
  - The superseded trials are archived, not deleted. They form a descriptive serving-speed sensitivity set: per row, one GPU vs three replicas, paired on the same items. They are never pooled with the primary.
- **No further serving changes** after this one, whatever timeout share the new condition produces.
- **Unaffected:** the teacher reference, replay, and every other registered analysis.

### 2026-11-28 ~07:50Z — post-hoc longer-time-limit check (registered before any per-row e1 result)
Approved by the user ("保持，事后补测"). Rationale: `docs/decisions.md` 2026-11-28.
- **The primary eval is unchanged** at the registered 900 s. This check is post hoc and is labelled as such wherever it is reported.
- **Why.** About 1.5 h into the restarted e1 (pooled over rows), about 48% of trials end in AgentTimeout. With summarization on, nothing but the wall clock ends a trial. Most timed-out trials are still issuing new commands in their last 8 turns (93 of 120 used 6–8 distinct command sets; 9 repeated a single one). The question is whether the registered gaps depend on the 900 s budget at this serving speed.
- **Tasks.** 150 fixed held-out tasks, 75 per round: `data/sets/heldout_posthoc1h_150.csv` (sha256 d117d313…50a8). Each round's list is sorted by clean_dir, shuffled under `Random("20261128:posthoc_1h:<round>")`, and the first 75 are kept. Drawn 2026-11-28 ~07:50Z.
- **Rows.** The 5 headline rows (base_nothink, o_v2, r1_v2, r1v_v2, r1plus_v2), k=1: 750 trials, in an order shuffled under `Random("20261128:heldout:p1h")`.
- **Condition.** Identical to e1/e2 except the agent wall clock, which is 3,600 s: three replicas, n=24, row-blind routing, summarization at 32,960, thinking off, 0.7/0.8/20, the infra-retry rules. The verifier timeout stays at the task's value.
- **When.** After e2 ends, before the paused VM jobs resume. About 13 h (a rough extrapolation).
- **Analysis, descriptive only.**
  - Per row: pass rate and timeout share at 3,600 s.
  - Per headline pair: the gap at 3,600 s, next to the gap on the same 150 tasks in the primary 900 s run, paired on tasks, with a bootstrap CI over tasks.
  - The headline stays the 900 s primary. The report shows both gaps side by side.
- **Scoring.** Timed-out trials whose tests pass are scored by the same rule at both limits; that rule is a pending user decision (`docs/decisions.md`).

### 2026-11-29 ~02:35Z — post-hoc check at TU's 4 h; scoring rule; headline wording (after all e1 rows were seen, before any e2 result)
Approved by the user ("按 Fable 建议，先补测后回放"). Source: Fable's consult reply (`runs/analysis/e1_review_20261129/fable_timeouts.md`). Rationale: `docs/decisions.md` 2026-11-29. Every change below was made after e1's per-row results were visible and is labelled so.
- **Amends the 2026-11-28 ~07:50Z post-hoc check.** Everything stays except the following.
  - Agent wall clock: TU's 4 h (14,400 s) with TU's 500-turn cap, in place of 3,600 s. Source: TU l.484 and Table 20 ("TB wall clock 4 h", shared across all reproductions, including the Nemotron-Terminal-32B column whose 32,960 summarization threshold the eval uses).
  - Why not 3,600 s: at the observed finish rate near 900 s (about 1.7% of still-running trials per minute), 3,600 s would still cut about a quarter of student trials, unequally across rows.
  - Item ids carry their own round label, so they never collide with e1/e2 items. The order seed string stays `Random("20261128:heldout:p1h")`.
  - It runs right after e2 ends. The paused VM jobs resume after it, replay first.
    - *Changed 2026-11-29 ~12:55Z (user: "同时跑"):* replay resumes alongside the check, which started 11:38Z, from about 13:00Z, with concurrency 4 and `--load1-max 8`. The other paused VM jobs still wait for the check. The check's report states that replay shared the VM, and gives the VM load over the run. The 900 s budget point is compared with e1/e2 with that caveat. Replay's report states the same.
  - Expected cost: about 20–30 h (rough).
- **Added analysis, descriptive: pass by time budget.** From the check's own trials, for each row, the pass rate at agent-time budgets of 900, 1,800, 3,600, 7,200 and 14,400 s.
  - At budget B, a trial counts as passed only if the agent ended on its own within B seconds of agent execution time and the reward is 1. All other trials count 0 at B.
  - Each budget also reports the share of trials still running.
  - For each headline pair, the paired gap at each budget, with a bootstrap CI over the 150 tasks.
  - The primary 900 s gap on the same 150 tasks from e1/e2 is shown beside them.
- **Scoring rule (replaces the score in §1 "Failed trials").** A trial is scored by its verifier reward, Harbor's default, so a timed-out trial whose tests pass counts as passed. Every table also shows the version with AgentTimeout = 0.
  - Both versions of e1 were visible when this was chosen. No registered verdict differs between them: G1 fails both ways, and R1 − Base excludes 0 both ways.
  - One result differs and is always shown: under timeout = 0, R1v − Base also excludes 0 (e1: −5.3 [−9.7, −1.0]).
- **Headline wording if G1 fails on the 600 tasks** (G5, made concrete):
  - The student eval is reported as an acceptance check that was not met, with the main claims on the data-side measures C1–C7.
  - Wording: "At 4B, about 1.1k unfiltered rows per group and 900 s per task, no trained student beat Base (differences and intervals)." Any row below Base is reported as such.
  - The behavioural split is reported too: training lengthened trajectories, and the clock cut 48–52% of student trials against 32% of Base's (e1 figures; recomputed on 600).
  - The clock is said to explain the deficit only if the 4 h check shows it. Otherwise the wording is "consistent with".
  - Student-vs-student gaps stay bounds under G2, with no "training value" wording.

### 2026-11-30 ~15:40Z — C5 blind audit of re-run Single-WS tasks (made after the student results, before any C5 verdict)
Approved by the user ("补做盲评"). It measures the precision of the pipeline's accepted tasks: the share of verified re-run Single-WS tasks that are good. Until now the only rubric-based number for this harness is the harness A/B v2 arm, 24/25 (`docs/data_analysis.md` §A7), from v1-draw seeds and not the final run. Student results exist; no task in this sample has been read, and no verdict exists.
- **Population.** The 456 seeds with `m3 == "verified"` in `runs/pipeline/rerun_cc/final_results.jsonl` (the input of `docs/data_analysis.md` §5), sha256 33d29f15…c802 over the sorted key list.
- **Sample.** The 100 keys with the smallest `sha256(key + "mtu-c5-v2")` hex digest. No other selection or stratification. List: `runs/analysis/c5_v2/sample.txt`, sha256 60bf0df2…67a3. Code: `analysis/c5_v2.py draw`.
- **Blinding.** The tasks are packed under ids shuffled with `Random(20261130)`. Each pack holds only the instruction (the task's `instruction.md`), `test_outputs.py`, `setup.sh` and the initial `/app`. The map to keys stays outside the pack and is joined only after every verdict exists. Reviewers do not see the teacher outcome, the domain key, the original NVIDIA task, the probes or the pipeline transcripts.
- **Rubric.** §A6.2's five criteria, unchanged: grounded, solvable as written, tests consistent with the instruction (no hidden requirement), strict (an obviously wrong or partial solution fails), no answer leaked in the environment. Each is pass, fail or unclear. The §A6.4 adjudication rule is stated in the reviewer prompt up front: answer values spelled out in the instruction count under *strict*; *no leak* concerns the environment only. The prompt is the one used for the harness A/B (§A7), with paths changed.
- **Reviewers.** 4 independent LLM reviewer agents, 25 tasks each, read only, executing nothing.
- **Adjudication.** I re-read every task with any non-pass verdict, plus 10 reviewer-good tasks drawn with `Random(20261201)` from the reviewer-good set. Where my call differs from the reviewer's, it overrides, and both are kept in `audit.csv`. The good share is also reported on reviewer verdicts only.
- **Primary.** The good share (all five criteria pass; unclear counts as fail) over the 100, with a Wilson 95% CI.
- **Secondary.**
  - The same share with unclear counted as pass.
  - The pass rate per criterion.
  - The good share in the subset that is in `r1plus_v2` (teacher passed, seed in the 1,092 training set).
  - The good share among teacher-passed vs teacher-failed tasks (descriptive).
  - Failure patterns, in the style of §A6.2.
- **Output.** `runs/analysis/c5_v2/` (`summary.json`, `audit.csv`, `verdicts/`, `adjudication.json`) and `docs/data_analysis.md` §6.

### 2026-11-30 ~19:05Z — sampling check: presence penalty (post-hoc; made after every student result was seen)
Approved by the user (two 4090 48 GB GPUs opened for it; "开始"). It tests one candidate cause of the students' non-termination found in the attribution check (`runs/analysis/sft_attribution_check_20261201/critic.md`): the eval's presence_penalty of 0 (`docs/decisions.md`, eval sampling; the Qwen3.5-4B model card recommends 1.5). It is a diagnostic, labelled post-hoc everywhere, and changes no registered result.
- **Rows.** `base_nothink_pp` and `o_v2_pp`. Each is identical to `base_nothink` / `o_v2` (same weights and served adapter, MTU template, MtuStudentTerminus2, 900 s, context 40,960, summarization at 32,960, max_tokens 8,192, temperature 0.7, top_p 0.8, top_k 20, min_p 0), except presence_penalty 1.5.
- **Tasks.** The 300 e1 tasks, k=1. The round is labelled `pp1`, with its own order string `Random("20261201:heldout:pp1")`.
- **Hardware.** 2x RTX 4090 48 GB with one replica per GPU and 8 trials per GPU, the same per-GPU load as e1. 16 trials run at once (e1: 24), and replay shares the VM.
- **Comparison.** Each `_pp` row against the same row's e1 run, paired over the 300 tasks (10,000 bootstrap resamples).
- **Primary.** The completion rate: the share of trials the agent ended itself, not by AgentTimeout or the turn cap. The contrast is `o_v2_pp` − `o_v2`.
- **Secondary.**
  - `base_nothink_pp` − `base_nothink` on completion.
  - The change in the completion gap to Base: (O_pp − Base_pp) − (O − Base).
  - The same contrasts on pass rate, by verifier reward and with timeout = 0.
  - Parse-fail turns per turn, because a presence penalty can work against the fixed JSON keys.
- **Wording.**
  - If the primary CI's lower bound is above 0: "a presence penalty of 1.5 reduces the trained model's non-termination by X".
  - If, in addition, the O − Base completion gap shrinks by at least half: "eval sampling explains a substantial part of the completion deficit".
  - Otherwise: "not explained by the eval's sampling settings".
  - Pass-rate differences stay bounds.
- **Caveats, always reported.** It runs on a different day from e1 (load, network), with 16 rather than 24 trials in flight, beside replay.
- **Rules.** e1's infra and suspect re-run rules apply unchanged.
- **Output.** `runs/eval/v2/score/pp1/`. The lead shuts the GPU server down once the results and logs are on the VM.

### 2026-11-30 ~19:30Z — training-distribution check and teacher under student conditions (post-hoc; made after every student result was seen)
Approved by the user ("都做", ~19:25Z). It tests the other two candidate causes of the students' non-termination in `runs/analysis/sft_attribution_check_20261201/critic.md` §4:
- (1) the training data has no summary handoff: the teacher re-solves ran with summarization off;
- (3) the teacher's trajectories are short (median 9 turns), so the student never sees recovery in long states.

Both are diagnostics, labelled post-hoc everywhere, and change no registered result. They run alongside `pp1`.
- **T1, teacher under the student's eval conditions (descriptive).**
  - The teacher reference configuration (V4.1-Flash, thinking disabled, MtuTeacherTerminus2, store_all_messages, the task's 900 s) is run on the 300 e1 tasks, k=1. The only changes are the student eval's context settings: `enable_summarize=True`, `proactive_summarization_threshold=8000`, `qwen_token_count=True`, max input 40,960 and max_tokens 8,192.
  - Comparison: the teacher reference round 1 on the same tasks (`runs/teacher_ref/heldout_r1`, no context cap, no summarization), paired over tasks.
  - Reported: completion rate (ended by the agent itself), pass rate, turns, the share of trials that summarize, and pass with vs without summarization.
  - Caveat: the teacher decodes through the API, so its speed under the 900 s clock differs from the students'.
- **T2, O re-solved under the student's eval conditions → `o_v2c`.**
  - The 1,092 O tasks (the o_v2 seeds, original environments, verbatim instructions) are re-solved by the same teacher configuration with the T1 context settings, k=1.
  - Export: the o_v2 exporter's rules (counted trial, rejected turns masked, ≤ 40,959 tokens, no success filter). The one change is that summary handoffs are kept as they occur. sft-data documents how a summarized trial becomes training rows before training.
  - Training: the o_v2 recipe unchanged (Qwen3.5-4B, LoRA r64, lr 1e-4 cosine, 2 epochs, grad_accum 16, seed 1). Then adapter conversion and the adapter check.
  - Eval: row `o_v2c` on the 300 e1 tasks, k=1, with e1's settings (presence_penalty 0) on the 2x 4090 48 GB replicas at 8 per GPU.
- **Primary (T2).** Completion rate `o_v2c` − `o_v2` (e1), paired over the 300 tasks, 10,000 bootstrap resamples.
- **Secondary.**
  - Pass rate (verifier reward and timeout = 0).
  - The completion and pass gaps to `base_nothink` (e1).
  - Descriptive: the share of o_v2c rows with ≥ 1 handoff, the row turn distribution against o_v2, and o_v2c's teacher pass rate against o_v2's 35.2%.
- **Wording.**
  - If the primary CI's lower bound is above 0: "training on teacher data generated under the eval's context and summarization conditions reduces non-termination by X".
  - Otherwise: "not explained by the training data's context conditions".
  - Causes (1) and (3) are not separated by this design, and the report says so. Pass-rate differences stay bounds.
- **Cost.** About $10 DeepSeek (1,392 teacher trials, from Harbor per-trial usage), about 3.5 GPU-h of training and about 3.5 h of eval.
- **Output.**
  - T1: `runs/teacher_ref/heldout_r1c/` and a short report.
  - T2: `data/sft/o_v2c.jsonl`, `runs/sft/o_v2c_s1/`, `runs/eval/v2/score/c2/`.
  - The lead shuts the GPU server down after `pp1` and T2 are done and their logs are on the VM.

### 2026-12-01 ~01:15Z — conditional follow-up under the model card's sampling, round `pp2` (post-hoc; written before any pp1 contrast was computed)
Approved by the user ("现在写", 2026-12-01 ~01:12Z). It is written while `pp1` is running: 71 of its 600 trials had ended, and no pp1 contrast or summary had been computed or seen by anyone.
- **Why.** Eval sampling uses presence_penalty 0 instead of the Qwen3.5-4B card's 1.5 (`docs/decisions.md`, eval sampling; corrected entry of 2026-12-01). Presence penalty is a decoding setting only. It plays no part in teacher data, export or training, so if it matters, the existing adapters are re-evaluated, not retrained.
- **Trigger.** The `pp1` primary result, completion `o_v2_pp` − `o_v2` (e1), with a 95% CI lower bound above 0. That is the same threshold as the pp1 wording rule. Nothing else triggers it, and it is evaluated once, when pp1 is scored.
- **If triggered, round `pp2`.**
  - Rows `r1_v2_pp`, `r1v_v2_pp` and `r1plus_v2_pp`. Each is identical to its e1 row except presence_penalty 1.5, as in pp1.
  - If `o_v2c` has been trained, row `o_v2c_pp` as well.
  - The 300 e1 tasks, k=1, order `Random("20261201:heldout:pp2")`.
  - 3x RTX 4090 48 GB, one replica per GPU, 8 per GPU, the same serve args as e1. pp2 may run on the replicas not used for o_v2c training.
  - S (`s_nothink_v2`) is not re-run: it is a reference row with a different teacher.
- **Analysis (if triggered).** A second, full headline set on the 300 e1 tasks at presence_penalty 1.5: `base_nothink_pp` and `o_v2_pp` from pp1, and the pp2 rows. It reports the same contrasts as the registered e1 analysis: O − R1, R1+ − R1, O − R1v, R1v − R1, and each row − Base. The verifier reward is primary, with timeout = 0 beside it, paired, 10,000 bootstrap resamples. Completion rate and parse-fail turns per turn are reported beside it. If `o_v2c_pp` ran: `o_v2c_pp` − `o_v2_pp`, and `o_v2c_pp` − `o_v2c`.
- **Status of the two settings.** The registered presence_penalty 0 results stay the primary results and are not withdrawn. The 1.5 set is reported beside them as "the model card's recommended sampling", with the same prominence in every summary of the student results. Neither replaces the other after the fact.
- **Wording.** Each contrast is stated with its setting. Where the two settings disagree in sign or in whether the CI excludes 0, the summary says so and draws no conclusion that holds under only one setting. Pass-rate differences stay bounds.
- **Caveats, always reported.** The pp=1.5 rows come from two rounds (pp1 and pp2) on different hours, while the pp=0 rows all ran interleaved in e1. pp1 itself moved to the original 3-GPU server at 24 in flight (the same per-GPU and total load as e1), not the 2-GPU setup in the pp1 amendment.
- **If not triggered.** No further rows run, and pp1 is reported as it stands.
- **Cost.** About 900 trials (1,200 with `o_v2c_pp`), about 9–12 h on three GPUs, and no DeepSeek spend.
- **Output.** `runs/eval/v2/score/pp2/`. The lead shuts the GPU server down after pp1, c2 and, if triggered, pp2 are done and their logs are on the VM.

### 2026-12-01 ~02:30Z — changes from the independent review, before pp1 is scored (post-hoc rounds; no pp1, pp2 or c2 contrast computed)
Approved by the user ("全部照改", ~02:25Z), from `runs/reviews/fable_review_20261201.md` (Fable, read-only; it opened no pp1 or c2 result). When this was written, 246 of 600 pp1 trials had ended, no `score/pp1`, `score/pp2` or `score/c2` existed, and nobody had computed a pp1 contrast. The lead re-checked the review's key numbers: over-length trials in e1e2 (Base 13/600, O 131/600, R1 154/600); the p1h both-ended passes (O 32 vs Base 38, R1 30 vs 39); the model card text; and vLLM's `presence_penalty` docstring ("whether they appear in the generated text so far").

**Model card wording (Qwen3.5-4B README, copied on the GPU server).**
- Our thinking-off sampling is the card's "Instruct (or non-thinking) mode for general tasks" (`temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0`), except presence_penalty 0.
- The card's only coding setting is "Thinking mode for precise coding tasks (e.g. WebDev)", with presence_penalty 0.0.
- The card adds: "you can adjust the `presence_penalty` parameter between 0 and 2 to reduce endless repetitions. However, using a higher value may occasionally result in language mixing and a slight decrease in model performance."
- The papers (TU Table 20, NVIDIA) list no penalty. So 0 follows the papers and departs from the card's non-thinking settings, and every report states both sides. Reports call the 1.5 rows "the card's non-thinking general-task setting".

**pp1 (replaces the pp1 wording rules; adds two checks).**
- Serving check, computed pooled over both pp1 rows before any contrast:
  - median output tokens per LLM-second and median request duration, against e1's base_nothink and o_v2 on the same tasks;
  - tolerance ±5%;
  - outside it, every pp1 contrast is also reported at a speed-matched budget, with the faster round's 900 s budget shortened by the speed ratio, using `agent_secs` and the trial timeline; both versions are reported.
- Mechanism measure (descriptive), per row: the share of trials with at least one over-length reply (the `trial.log` line "Output length exceeded"), against e1 on the same tasks. If completion rises while this share does not fall, the report says the gain did not come by the expected route.
- Wording:
  - Primary CI lower bound above 0: "a presence penalty of 1.5 mitigates the trained model's non-termination by X [CI]". Never "the eval's sampling caused".
  - "Eval sampling mitigates a substantial part of the completion deficit" additionally requires the 95% CI of (O_pp − Base_pp) − (O − Base) on completion to exclude 0. The size is reported with its interval. Between two pp=0 rounds this quantity moved +12.0 [+1.3, +22.7] at n=150 with no change of setting.
  - Otherwise: "not changed by a presence penalty of 1.5, which in vLLM penalises repetition inside one reply only". Not "not explained by the eval's sampling settings".
  - Completion is always read beside pass and pass-given-completion, because completion also rises if the agent declares completion earlier.

**pp2 (replaces the pp2 trigger and row list).**
- Trigger: both conditions must hold.
  - (a) The pp1 primary CI lower bound is above 0, unchanged.
  - (b) The point estimate of (O_pp − Base_pp) − (O − Base) on verifier pass is above 0.
  Evaluated once, when pp1 is scored.
- If triggered, pp2 adds row `o_v2_pp`, so pp2 = `o_v2_pp`, `r1_v2_pp`, `r1v_v2_pp`, `r1plus_v2_pp`, and `o_v2c_pp` if trained. The schedule is regenerated with the same order string; its sha is recorded before launch.
- Student-vs-student contrasts at 1.5 (O − R1, O − R1v, R1v − R1, R1+ − R1) use pp2 rows only. Row − Base at 1.5 uses `base_nothink_pp` from pp1 and is labelled cross-round.
- The two `o_v2_pp` runs (pp1, pp2) are reported as a test–retest of the round effect at 1.5.
- Cost if triggered: about 1,200–1,500 trials, 12–15 h on three GPUs.

**c2 (replaces the c2 wording; adds a second reading).**
- Wording:
  - Positive: "training on teacher data generated under the eval's context settings reduced non-termination by X; o_v2c also differs from o_v2 by a new teacher sample and a new training run".
  - Null: "adding the summary handoffs the teacher produces under the eval's context settings (X% of trials) did not reduce non-termination. Whether longer teacher trajectories would is not tested". T1 shows the teacher's turn count does not change (median 9 → 9), so cause (3) is not manipulated.
- Second reading, registered now (descriptive): o_v2c is a near-replicate of O. Report o_v2c − Base beside o_v2 − Base on the e1 tasks, and o_v2c − o_v2 on pass, as the project's first look at how far an arm moves across a data redraw plus a training run.
- Also report:
  - o_v2c vs o_v2 rows and optimizer steps;
  - completion and pass split by whether the trial summarized;
  - the over-length measure and the serving check, as for pp1.

**Characterisation of the student deficit.** "Non-termination, not wrong answers" is retired as a general statement; it holds only at 900 s. The supported statement at both clocks: after training, a run that is not solved early rarely recovers. It more often produces over-length replies and loops. At 900 s this shows as timeouts; at 4 h as turn-cap hits and wrong answers the agent declares complete. The upstream cause is not identified.

**Final report.** It includes a ledger of every round run after the registered analysis (p1h, pp1, T1, T2/c2, pp2): why it ran, what it found, in either direction. It also states that no post-hoc round can turn G1 into a pass; a setting under which O matches Base would need a fresh confirmatory run.

### 2026-12-01 ~07:30Z — same-condition re-run of O for c2, round `c2r` (post-hoc; written before any c2 trial ran)
Approved by the user ("重测", ~07:28Z). No c2 trial had started: o_v2c was training on GPU 2 and c2 was parked.
- **Why.** pp1 served about 20% faster than e1 (46.98 vs 39.24 output tok per LLM-second). The likely cause is that pp1's batches mixed 2 models while e1's mixed 9. c2 serves one model, so its primary contrast against e1's o_v2 would carry the same serving difference.
- **Row and round.** Row `o_v2`, identical to e1 (same adapter, presence_penalty 0, every other setting as e1). The 300 e1 tasks, k=1, round `c2r`, order `Random("20261201:heldout:c2r")`. It runs on replicas 0 and 1 (8 per GPU, the same serve args as e1) while o_v2c trains on GPU 2. Only `o_v2` requests are sent, so each batch holds one adapter, as in c2. If c2r is not complete when o_v2c is ready, the replicas restart only after it completes.
- **c2 primary (replaces the T2 amendment's primary).** Completion `o_v2c` (c2) − `o_v2` (c2r), paired over the 300 tasks, 10,000 bootstrap resamples. Both rows are served one model at a time at 8 per GPU. The e1-based contrast `o_v2c` − `o_v2` (e1) is reported beside it. The wording rules of the 2026-12-01 ~02:30Z amendment apply unchanged.
- **Serving checks.** As in the ~02:30Z amendment: c2 against c2r is the check for the primary, and c2 against e1 for the e1-based contrast. Each is ±5%, with the speed-matched budget reported when outside.
- **Near-replicate reading.** `o_v2c` − `o_v2` on pass uses c2r. `o_v2c` − Base and `o_v2` − Base use e1's `base_nothink` and are labelled cross-round.
- **Test–retest (descriptive).** `o_v2` c2r − `o_v2` e1 on completion, pass and the over-length share, with the serving ratio. This is the project's first same-model, same-setting repeat across rounds and serving configurations.
- **Cost.** 300 trials, about 4.5 h on the two GPUs otherwise idle during training. No DeepSeek spend. It does not delay c2 unless the re-run overruns.
- **Output.** `runs/eval/v2/score/c2r/` and the c2 report.
