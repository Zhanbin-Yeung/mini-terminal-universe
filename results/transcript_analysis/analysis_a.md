# Root cause of the trained students' deficit against Base

Fable, 2026-12-02. Read-only analysis of existing data: no runs, no API, no GPU. Scripts and outputs are in `runs/reviews/rootcause_20261202/` (list in §7). It builds on `runs/reviews/fable_review_20261201.md`.

Terms used below:
- **turn**: the 0-based index of an agent step in `agent/trajectory.json` (rejected replies count as turns; over-length replies do not appear there).
- **command turn**: a turn whose reply ran at least one shell command.
- **error output**: the terminal output of a command turn matches a fixed list of error markers (Traceback, SyntaxError, "command not found", "No such file or directory", `error:` and similar; the regex is in `reject.py`). It is a proxy, applied identically to every row and to the teacher.
- **teacher on the same tasks**: the 600 held-out reference trajectories in `data/val/teacher_ref.jsonl`.

## 1. Bottom line

**Position.** The students lose to Base in recovery, not in the first attempt. Training cloned the teacher's working habits into a 4B model without the teacher's precision. The first attempt got no worse (for O it got slightly better), but once that attempt fails the student repairs less effectively than Base did before training. Two things in the data produce this:
- the teacher's trajectories contain almost no long recoveries, while the student spends most of its turns in one;
- the habits the student copied for repair (targeted in-place patches, long think-aloud diagnosis, asserting success and confirming at once) only work with the teacher's accuracy.

In the lead's candidate list this is **(d) and (e) together**, with (e) in a different form from the one proposed. The mechanism is measured directly and I hold it at about 85%. That its upstream cause is the data (what this teacher's trajectories teach at this scale) and not the strength of our recipe I hold at about 60%; existing data cannot separate the two, and §5 names the one experiment that would.

**What is refuted:** overfitting in the usual sense (a), failure trajectories (f), a train/serve mismatch (g), eval sampling as the cause of the pass deficit (h), missing summary handoffs (i). Details in §4.

**Two symptoms that are real but are not the cause of the pass deficit:**
- Over-length replies are runaway repetition with a constant per-turn hazard. They cost time, and the presence penalty removes them, but the error rate per command does not move (§3.4).
- Base's second look after the "Are you sure?" prompt disappeared in the students (78% → 1%), but on paired tasks it does not explain Base's passes (§3.5).

## 2. Where the deficit is

All counts are passes out of 600 tasks (e1+e2, 900 s), from `runs/eval/v2/score/e1e2/trials.csv`.

| row | total | trial ended by the agent within 120 s | later (incl. passes after a timeout) | within 200 s | later |
|---|---|---|---|---|---|
| Base | 148 | 49 | 99 | 78 | 70 |
| O | 131 | 65 | 66 | 82 | 49 |
| R1+ | 123 | 58 | 65 | 67 | 56 |
| R1v | 116 | 52 | 64 | 65 | 51 |
| R1 | 110 | 43 | 67 | 59 | 51 |

Paired differences from Base (bootstrap over tasks, 4,000 resamples):

| row | early, 120 s cut | late, 120 s cut | early, 200 s cut | late, 200 s cut |
|---|---|---|---|---|
| O | +16 [+4, +29] | −33 [−53, −14] | +4 [−10, +19] | −21 [−38, −3] |
| R1+ | +9 [−3, +21] | −34 [−54, −14] | −11 [−24, +3] | −14 [−33, +4] |
| R1v | +3 [−10, +15] | −35 [−55, −16] | −13 [−27, +1] | −19 [−36, −2] |
| R1 | −6 [−18, +6] | −32 [−52, −13] | −19 [−33, −5] | −19 [−36, −2] |

- **Every student has the same late deficit**, whatever its data source: 32–35 passes with the 120 s cut.
- **O's whole deficit is late.** In the first two to three minutes O is at or above Base.
- **The cut matters.** Base signs off more slowly (its first completion mark comes at a median 154 s against the student's 117 s on tasks both ended), so the 120 s cut flatters the students' early count. The 200 s cut is the conservative reading.
- **The O-against-R1 gap is an early gap.** O 65 against R1 43 within 120 s, and 66 against 67 after. So the data source changed the quality of the first attempt, and the late deficit is common to all four. This is relevant to the project's first question.
- **At 4 h the same shape holds** (p1h, 150 tasks): passes within 900 s are Base 29, O 24, R1 26; passes after 900 s are Base 15, O 12, R1 6, R1v 15, R1+ 6. Base's late passes come from long runs (median 127 turns).
- **Churn calibration.** Of Base's 29 early passes in p1h, Base's own earlier run passed 20 and the students' 4 h runs passed 19–22. So the students show no deficit on the tasks Base solves quickly.

## 3. Mechanism

### 3.1 Per-step evidence: the student's commands fail more, and failures persist more

e1+e2, all trials (`errors.py`, `persist.py`, `early.py`).

| | Base | O | R1v | R1 | R1+ | S | teacher, same tasks |
|---|---|---|---|---|---|---|---|
| command turns with an error output | 26.7% | 35.8% | 37.8% | 37.8% | 38.8% | 42.4% | 26.4% |
| error next, given an error now | 40.2% | 50.2% | 50.6% | 51.3% | 51.4% | 67.5% | 40.9% |
| error next, given no error now | 22.5% | 28.5% | 30.8% | 30.4% | 31.6% | 26.6% | 22.0% |
| trials with ≥ 5 error outputs in a row | 15.0% | 28.3% | 30.7% | 31.2% | 32.0% | 32.3% | 3.3% |

By position in the trial (error rate of command turns at that index; all trials that reach it):

| command-turn index | 0–1 | 2–3 | 4–5 | 6–7 | 8–9 | 10–14 | 20–29 |
|---|---|---|---|---|---|---|---|
| Base | 22.3% | 41.6% | 39.2% | 36.7% | 33.3% | 29.0% | 22.2% |
| O | 31.5% | 48.0% | 46.0% | 46.5% | 48.4% | 40.5% | 36.0% |
| teacher | 30.4% | 33.5% | 29.5% | 23.7% | 18.8% | 16.7% | 10.3% |

- Base and the teacher work their error rate down as a run proceeds. The students stay near 45% through turn 9 and near 40% after.
- The first large script fails about equally often for everyone: an error follows the first large write in 66% of Base's trials and 70% of O's. The difference is in what comes next.
- The presence penalty does not change this: O's error rate per command turn is 36.7% in e1 and 37.3% in pp1.

### 3.2 The student copied its teacher's way of repairing, and cannot carry it out

How files are changed (`repair.py`): an in-place patch is a `.replace(` / `re.sub(` / `sed -i` edit; a rewrite is `cat > file <<EOF`.

| | in-place patch, share of file-changing turns | patch turns per trial | error shown after a patch | trials with ≥ 5 patch turns |
|---|---|---|---|---|
| teacher (o_v2 training rows) | 32.9% | 0.77 | 34.0% | 1.7% |
| Base | 15.7% | 0.94 | 42.4% | 6.7% |
| O | 67.4% | 5.79 | 67.1% | 45.2% |
| R1 | 73.7% | 7.36 | 67.8% | 52.7% |
| R1+ | 77.5% | 8.27 | 72.0% | 52.8% |
| gate_f | 72.4% | 7.25 | 73.2% | 48.0% |
| S's teacher (training rows) | 1.6% | 0.04 | – | 0.0% |
| S | 4.7% | 0.38 | 62.8% | 2.0% |

- Base repairs by rewriting the whole file (84% of its file changes). The V4.1 teacher patches in place a third of the time and its patches work. The re-solve students patch in place two times in three, and an error follows two patches in three.
- **The habit follows the teacher.** S's teacher almost never patches, and neither does S. S fails through a different surface: the same reply repeated three or more times in 19.7% of trials (Base 0.3%), and the highest error persistence of any row (67.5%). So the common factor is not patching as such. It is cloned repair behaviour that the student cannot execute.
- Other copied habits (`shape.py`, `ending.py`):
  - question marks per analysis: Base 0.01, teacher 0.19, O 0.49;
  - completion marks per ended trial: Base 2.96, students 2.00;
  - the teacher confirms at once in its training rows (1,059 confirmation prompts in 1,092 rows), and so do the students.
- **"Large inline scripts" is not the problem.** Base's are larger (keystrokes per turn at the 90th percentile: Base 5,327 characters, O 2,006, teacher 3,458), and Base's replies are rejected for JSON errors in 0.10% of turns.

### 3.3 The training data hardly covers where the student spends its time

| | o_v2 training rows | O in eval (e1+e2) |
|---|---|---|
| supervised or generated turns at index ≥ 20 | 4.5% | 52.3% |
| at index ≥ 30 | 0.7% | 36.3% |
| trajectories with ≥ 5 error outputs in a row | 4.2% | 28.3% |

Only 11 of the 1,092 rows have more than 30 turns (median 9, 90th percentile 20). The other training sets are the same or shorter (`gate_a` 0.3% of supervised turns at index ≥ 20, S 0.2%).

### 3.4 Degenerate repetition: frequent, state-independent, and mostly a cost in time

A trial is "degenerate" here if it has an over-length reply, three rejected replies in a row, or the same reply three times in a row (`modes.py`).

| | Base | O | R1v | R1 | R1+ | S | gate_a | gate_f |
|---|---|---|---|---|---|---|---|---|
| degenerate trials, 900 s | 2.8% | 24.3% | 23.7% | 28.7% | 28.2% | 36.0% | 16.3% | 13.7% |
| of trials that did not end | 7.1% | 42.8% | 43.4% | 48.6% | 47.0% | 68.7% | 28.6% | 23.6% |
| degenerate trials, 4 h | 9.3% | 44.0% | 48.0% | 42.7% | 47.3% | | | |

- **What an over-length reply contains** (`overlen_content.py`; only replies still in `all_messages`, 33–52 per student). They are repetition loops, not long scripts: 72–91% end in a periodic tail, and 60–82% compress to under a tenth of their size. For the re-solve students about 60% of the loops are inside the `analysis` field (O 25 of 40), as self-questioning that never settles ("Could use … ? No. Could use … ? No."). For S half are inside command strings. This closes the "content not verified" item of the 2026-12-01 review.
- **The hazard is constant.** Located over-length replies per turn (`hazard.py`, `persist.py`): O 0.34% at turns 0–4, 0.9–1.3% at turns 5–19, 0.4–0.7% later; Base 0.04–0.09% throughout. By the number of error outputs already seen, O's hazard is 0.50% with none and 0.54% with more than ten. So the loops are not triggered by being stuck. Long, stuck runs simply have more turns in which to hit one.
- **After a rejected reply the student often sends it again unchanged** (`reject.py`). The next reply is identical in 12% (O), 39% (R1), 58% (R1v), 25% (R1+) of cases, and rejected again in 22–62%. For the teacher (256 cases in the training rows) and Base (10 cases) both figures are 0%. The teacher's own replies are rejected in 2.1% of turns (the same JSON-escaping errors in long inline scripts), and it always recovers with a different, usually much shorter reply.
- **Paired by task.** On the 146 tasks where O's trial was degenerate, O passes 10.3% and Base 22.6% (−12.3 [−19.2, −5.5]); on the other 454, 25.6% against 25.3%. That looks like the whole deficit, but the pp1 round shows the reading is too strong. On the 71 e1 tasks where O was degenerate, the penalty cut O's degenerate share from 100% to 8.5% and raised its completion from 15.5% to 40.8%, while passes went from 5 to 9 against Base's 9 and 10. The numbers are too small to settle it either way. What is firm: degenerate episodes take about 86 s of an average O trial (over-length 67 s, rejected replies 12 s, repeats 7 s; Base 8 s), and removing them did not change the error rate of the commands.

### 3.5 Base's second look: gone, but not shown to matter

- After its first completion mark Base keeps working in 78.1% of the trials it ends (87.0% at 4 h). The students do so in about 1%.
- On tasks both Base and O ended (276), where Base edited files after its first mark (88 tasks) Base passes 26.1% and O 33.0%; where Base did not (188), 40.4% and 38.3%.
- In the 30 transcripts read where Base passed, Base changed its solution after the prompt in three, and the change plausibly decided the result in one.

### 3.6 What the transcripts show

Thirty-four task files were read in full, each with the student's, Base's and the teacher's run on the same task (seeded random sample; `dump.py`, `transcripts/`). Six reading agents used a fixed rubric without being given a hypothesis. I checked every turn cited below against `agent/trajectory.json`.

| sample | n | primary finding |
|---|---|---|
| Base passed, student timed out (8 O, 4 R1) | 12 | stuck debugging a real problem 9; re-reading loop after a summary 1; terminal blocked by its own endless loop 1; over-length replies as the main loss 1. Over-length replies present in 5, a rejected-reply loop in 1. |
| Base passed, student ended with a wrong answer (8 O, 4 R1, and 3 of the 4 h sample) | 15 | the discrepancy was on screen, or the student named it, and it ended anyway 7; never checked the point it got wrong 3; deciding difference not visible 5 (the teacher also failed 4 of these tasks). |
| 4 h, Base passed, student hit the 500-turn cap | 3 | lost track after summarizations and re-sent the same viewing commands 2; still debugging 1. 15–25 summarizations each. |
| O passed, Base failed | 4 | Base stuck after misdiagnosing its own bug 3; Base misread the task 1. |

- **The started-by error is the student's own code or its diagnosis, never a misread task**: a code bug in 7 of the 12 timeouts, a wrong diagnosis in 5.
- **Base on the same 12 tasks**: met the same errors and recovered in 4, took a simpler route in 5, wrote correct code first time in 2.
- **The failure kinds are Base's own kinds.** In the reverse sample Base fails the same way. The students do it more often.
- **Recurring patterns:** patches that do not apply; a diagnosis that overrides what is on screen ("stale output", "cached bytecode"); a restart after each context summarization ("The previous agent…").

Examples (path under `runs/eval/v2/heldout/trials/`):

1. `e1.o_v2.medium_shard2__software_engineering_task_2913.r0.a1`, turns 3–15. Thirteen turns on one line that builds a file path: `[:-7]` becomes `[:-8]` at turn 9, and at turn 11 the script "is still using an old or cached line". Base's first script ran and it finished in 91 s (`e1.base_nothink.…_2913.r0.a1`); the teacher took 8 turns.
2. `e2.o_v2.medium_shard1__software_engineering_task_6992.r0.a0`, turn 4. The patch replaces a string with itself, so the same `ValueError` returns. At turn 18 it rewrites the whole file with the same bug.
3. `e1.o_v2.medium_shard2__debugging_task_1523.r0.a1`. The outputs differ between runs because of Python's per-process hash randomization. Turn 5 blames the race it had already fixed; turn 16 (a rejected reply) says "`hash` may not be deterministic, but Python's hash should be"; an over-length reply takes 197 s between turns 36 and 37. Base names hash randomization at turn 7 and passes (`e1.base_nothink.…_1523.r0.a0`); the teacher does the same at its turn 7.
4. `e2.o_v2.medium_shard1__file_operations_task_6501.r0.a0`. Turns 2–5 are rejected for one bad escape in a 3.8k-character inline script; an over-length reply takes 181 s between turns 5 and 6; turns 12–25 are the same rejected reply sent fourteen times (879 tokens each). Base wrote a 5.3k-character script in one reply at turn 2 and passed in 172 s.
5. `e1.o_v2.easy__security_task_4741.r0.a1`, turns 5–7. Its pattern matches no session ID; it concludes "so the zero session count is correct" and confirms. The teacher starts from the same pattern and treats the zero as a bug at its turn 2.
6. `p1h.o_v2.medium_shard2__debugging_task_4245.r0.a0`. 500 turns, 25 summarizations, 24 over-length replies; turns 492–498 re-send the same two file-viewing commands.

## 4. Verdict on each candidate

| candidate | verdict | deciding evidence |
|---|---|---|
| (a) the recipe overfits the teacher's surface style | **Overfitting: refuted. Recipe strength: not decidable.** | O's training loss ends at 0.514 and its held-out teacher loss is 0.542, a gap of 0.03 (`runs/sft_backup/o_v2_s1/log_history.json`, `runs/eval_loss_teacher_ref/`). The gate arms are more overfit (training 0.34–0.37, held-out 0.58–0.59, rising in their third epoch: `runs/eval_loss/gate_*__checkpoint-*.val.json`) and have fewer degenerate trials (13.7–16.3% against 24–29%). Surface style was adopted (§3.2), but no run varies learning rate, rank or steps on fixed data. |
| (b) too little data | **Not decidable.** | Within the range we have, more is not better: 293 rows (gate), 1,092 (O), 1,379 (o_v2c) give completion 53–59%, 53%, 55% and pass 20–22%, 22%, 20%. The NVIDIA paper's scale curve starts at 1% of its synthetic data and gives the numbers only in a figure. |
| (c) student capacity | **Not decidable alone; supported as a condition.** | The same habit gives an error after 34% of the teacher's patches and 67% of the student's. No larger student was trained. |
| (d) short teacher trajectories, no recovery over a long run | **Supported, as one half.** | Coverage in §3.3; the deficit is entirely late (§2). It is not the whole cause: the students' commands already fail more at command turns 2–9, inside the depth the data covers. T1 and c2 do not test this candidate. The held-out loss does not show it either (O improves on Base by 0.18 nats even on teacher rows over 20 turns), but that is measured on the teacher's states, not the student's. |
| (e) the teacher's style does not fit a 4B executor | **Supported, in a different form.** | Not large inline scripts (Base's are larger and parse). The misfit is targeted in-place patching, think-aloud diagnosis and asserting success (§3.2, §3.6). S copies a different repair style from its own teacher and fails in its own way, so the cause is cloning repair behaviour, not one particular habit. |
| (f) unfiltered failure trajectories | **Refuted.** | gate_a against gate_f (G4), and on every behaviour measure here the fail-only arm is no worse: degenerate 13.7% against 16.3%, completion 59.0% against 53.3%. Their rows have the same error content (1.8 against 1.6 error outputs per row). |
| (g) train/serve mismatch | **Refuted for every item checked.** | Same prompt scaffold in training rows and eval requests (identical 2,834-character prefix); no system message in either; one template file for training, adapter and serving (sha `fdd20198…`), with the generation prompt equal to the training render; the confirmation exchange is in 1,059 of 1,092 rows; 317 rejected turns masked; 42 rows truncated. One cosmetic difference: the over-length error text names 40,960 tokens in eval (the cap is 8,192) and 393,216 in training; the reply after it overflows again in at most 10% of cases (`g_mismatch.py`, `overlen_content.py`). |
| (h) eval sampling | **Refuted as the cause of the pass deficit; it does trigger the over-length symptom.** | pp1: over-length trials 62 → 11, pass against Base unchanged; error rate per command turn 36.7% → 37.3%. The over-length hazard is state-independent (§3.4), which is why a decoding penalty removes it. |
| (i) no summary handoffs in training | **Refuted as tested.** | c2: completion +0.3 [−5.0, +5.7]. Restarts after a summary are a visible cost in long runs for Base and students alike. |

No cause outside the list is needed. The mechanism in §1 is (d) and (e) acting together.

## 5. Position, what would change it, and one experiment

**Most likely cause.** Cloning a much stronger teacher at this scale transfers its habits and not its skill, and the teacher's data shows the easy path almost exclusively. The student therefore starts like the teacher and recovers worse than Base.

**How sure.**
- That the deficit is a recovery deficit, with the per-step measurements of §3.1–3.2: about 85%.
- That the upstream cause is data-side and not recipe strength: about 60%.

**What in the data would change my mind.**
- If an intermediate checkpoint kept Base's recovery (error persistence near 40%, late passes at Base's level) while already imitating the teacher, the cause would be the recipe.
- If a properly powered comparison at presence penalty 1.5 brought the students' late passes up to Base's, degenerate repetition would be the cause, not recovery. pp1 could not show this for O (a difference of −0.7 [−6.3, +5.0]) and the R1 rows were never run.
- If the error-output proxy turned out to count the students' patch scripts differently from Base's rewrites, §3.1 would weaken. The streak and persistence figures use the same regex for all rows, but I did not hand-validate it.

**The single most decisive experiment: a checkpoint sweep of one O run.**
- **Train:** `o_v2` again with the registered recipe and seed, plus `--save_steps 12` (already supported by `gpu/sft/train.py`). About 4 h on one GPU.
- **Evaluate:** the adapters at steps 12, 24, 48 and 96 on 150 of the e1 tasks with e1's settings; Base and step 138 come from e1, re-anchored by c2r. About 600 trials, 4–5 h on three GPUs. Add the teacher-forced loss per checkpoint (minutes each).
- **Total:** about 17 GPU-hours, no API cost.
- **Primary readouts**, registered before the run: error persistence per command turn, the share of in-place patches, degenerate trials, and passes before and after 200 s, each against the held-out loss of that checkpoint.
- **How it decides.**
  - If some checkpoint is at least half-way down in loss (≤ 0.64) with error persistence still at Base's level, a lighter recipe is the fix and the cause is recipe strength.
  - If persistence and patching rise in step with the loss from the first checkpoint, no dose of this data helps a 4B student, and the cause is what the data teaches.
- **Limit:** it does not separate (d) from (e). That needs new teacher data (recoveries from the student's own failure states), which is a larger project.

## 6. Not verified

- The error-output regex was not validated by hand against a labelled sample.
- Over-length replies were located in the turn sequence by prompt growth, which finds about 60% of the ones counted in `trial.log`. The per-turn hazards are therefore lower bounds with the same bias for every row.
- The content analysis of over-length replies covers only those still present in `all_messages`; replies before a summarization are lost.
- The 34 transcripts were read by subagents. I checked the cited turns, not every label. In 5 of the 15 wrong-answer files the deciding difference is not visible, and the hidden tests are never shown.
- For the three 500-turn trials only turns 0–29 and the last 8 were read.
- Numbers quoted from other reports and not recomputed: the pp1, c2 and c2r contrasts, T1, and the loss table.
- Whether more data or a larger student would transfer skill: nothing in the repo tests it.

## 7. Scripts (`runs/reviews/rootcause_20261202/`, all run with `python3 -I`)

| file | what it does |
|---|---|
| `lib.py` | loaders for `trials.csv`, `result.json`, `agent/trajectory.json`, the teacher reference |
| `build_cache.py` | per-turn features for every trial of a round → `cache_<round>.jsonl` (e1e2, p1h, pp1, c2, c2r) |
| `modes.py`, `paired_flag.py`, `pp1_paired.py` | degenerate-trial rates; paired split by task; the pp1 split |
| `errors.py`, `persist.py`, `early.py` | error outputs, streaks, persistence, error rate by position, students against Base and teacher |
| `repair.py` | in-place patches against whole-file rewrites |
| `shape.py` | reply shape: analysis length, question marks, command sizes |
| `reject.py` | what follows a rejected reply |
| `overlen_content.py`, `hazard.py` | content and timing of over-length replies (`overlen_examples.json`) |
| `ending.py`, `secondlook.py`, `latepass.py` | how trials end; Base's second look; the 4 h split by when Base passed |
| `g_mismatch.py` | prompt scaffold and protocol, training rows against eval requests |
| `dump.py`, `transcripts/` | the 34 side-by-side transcript files and their manifest |
