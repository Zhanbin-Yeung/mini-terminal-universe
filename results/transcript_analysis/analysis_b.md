# Root-cause review B: why the fine-tuned students fall below Base

Independent review, 2026-12-02. Read-only on the project. No API, Docker, GPU or network use.
Scripts and caches: `runs/reviews/rootcause_20261202_b/` (script names are given per finding).
I did not read `runs/reviews/rootcause_20261202/` or `runs/reviews/fable_rootcause_20261202.md`.

## 1. Position

**The students copied the teacher's way of working without gaining the teacher's skill, and that way of working breaks down in a 4B model once its first attempt fails.**

- Training taught a process: write the whole solution in one reply, repair it with small programmatic patches, confirm completion at once.
- It did not teach better solutions. On trials that go smoothly the students pass exactly as often as Base.
- When the first attempt fails, the students' patches miss about a third of the time. The trial then drifts into states the 1,092 short teacher rows almost never show, and there the students loop.
- Base keeps its own cruder routine (rewrite the whole file, re-check when asked "are you sure?") and recovers more often.

Confidence: about 70% that this workflow shift is the proximal mechanism of the deficit. About 40% on the upstream split between "what was imitated" (candidates d, e) and "how it was trained" (candidate a): every student used one recipe, so the existing data cannot separate them. Section 6 names the one experiment that would.

One caution on the size of the thing being explained. For O at 900 s the pass deficit is small and not significant (−2.8 [−6.2, +0.7]); on the e1 half it is 62 vs 66 of 300. What is robust is: no student gains over Base, all students end fewer runs, R1/R1v/R1+ are significantly below Base, and the gap widens at 4 h.

## 2. Where the deficit sits

All counts are from `runs/eval/v2/score/e1e2/trials.csv` and the per-trial `agent/trajectory.json`, 600 tasks.

**It sits in trials the student does not end** (`a18_early.py`, `a11_ended.py`).

| O student's trial | tasks | O pass | Base pass, same tasks |
|---|---|---|---|
| ended in ≤ 8 turns | 133 | 60 | 60 |
| ended in 9–20 turns | 119 | 30 | 24 |
| ended in > 20 turns | 65 | 21 | 16 |
| not ended (timeout) | 283 | 20 | 48 |

- Where O ends the trial it is 11 passes ahead of Base. Where it does not, it is 28 behind. Net −17, the whole deficit.
- On tasks both rows ended, O 101 vs Base 99 of 276.
- Paired flips, Base pass → O fail: 35 timeouts and 26 wrong completions. O pass → Base fail: 14 and 30. The asymmetry is all in the timeouts (`a3_paired.py`).

**Symmetry check.** Conditioning on the student's own outcome favours Base by selection. Conditioning on Base instead gives the same picture: tasks Base finished in ≤ 12 turns, Base 62 vs O 63; tasks where Base needed > 30 turns, Base 33 vs O 27 (`a19_patch_paired.py`). So the gap is on tasks that need iterative repair.

**At 4 h** (`p1h`, 150 tasks; `a17_p1h.py`). Of 16 Base-pass / O-fail tasks, 10 are early wrong completions by O (5–30 turns, where Base worked 10–136 turns and passed), 4 are O hitting the 500-turn cap, and 2 are long O runs that ended wrong. Of O's 37 turn-capped trials, 31 have ≥ 20 patch turns and ≥ 10 acknowledged patch failures (R1: 34 of 36; Base: 6 of 10).

## 3. Mechanism, from the transcripts

I read about 22 transcripts (10 in full, the rest turn by turn at reduced width), plus 40 raw over-length replies by script.

### 3.1 The repair workflow changed (main finding)

`a13_edit.py`, share of agent turns, 600 trials per row (300 for S and the gate arms). The patch column adds the Python-patch and `sed -i` shares, and the last column is the share of turns that follow a patch turn:

| row | rewrites a file it already wrote | patches in place (`python3 - <<'PY'` read/replace/write, or `sed -i`) | next turn admits the patch failed |
|---|---|---|---|
| Base | 11.0% | 3.4% (Python patch 0.8%) | 11.6% |
| teacher, same 600 tasks | 1.8% | 8.2% | 7.5% |
| O | 4.1% | 17.7% | 34.1% |
| R1 / R1v / R1+ | 2.6–3.5% | 21–23% | 32–36% |
| gate_a / gate_f (293 rows) | 3.9–4.4% | 22–24% | 32–34% |
| S (V3.2 teacher) | 11.3% | 2.5% | 10.9% |

- The teacher repairs by exact string replacement and it works for the teacher (7.5% admitted failures).
- The students adopt it completely, even from 293 rows, and it fails a third of the time: the old string is misremembered, indentation is wrong, a line is duplicated.
- S, trained on a teacher that rewrites files, does not patch. The habit comes from this teacher's data.
- Trials with ≥ 3 patch turns: Base 13%, students 55–65%, teacher 9%.

Paired cost (`a19_patch_paired.py`): on tasks where the student has ≥ 3 turns admitting a failed patch (57–61% of tasks), every student is about 7 points below Base on the same tasks, and all four intervals exclude 0.

| student | tasks | student pass | Base pass | difference [95% CI] |
|---|---|---|---|---|
| O | 339 | 10.9% | 18.0% | −7.1 [−11.2, −2.9] |
| R1 | 369 | 11.4% | 19.2% | −7.9 [−11.9, −3.8] |
| R1v | 344 | 12.2% | 19.2% | −7.0 [−11.3, −2.9] |
| R1+ | 358 | 13.1% | 19.8% | −6.7 [−11.2, −2.2] |

On tasks with no such turn, O is +2.1 and R1+ +1.3 against Base. This split is conditioned on student behaviour, so read it with the symmetry check in section 2.

**Failure-mode counts for trials that did not end** (`a22_taxonomy.py`; flags overlap):

| flag | O, 283 trials | Base, 184 trials |
|---|---|---|
| patch thrash (≥ 6 patch turns and ≥ 3 admitted failures) | 191 (67%) | 17 (9%) |
| ≥ 1 over-length reply | 107 (38%) | 10 (5%) |
| action loop (≥ 10 turns repeating an earlier command set) | 104 (37%) | 46 (25%) |
| rewrite churn (≥ 5 rewrites of a file) | 45 (16%) | 116 (63%) |
| ≥ 3 parse errors | 12 (4%) | 1 |
| none of these | 9 | 40 |

The students' stuck mode is patch thrash; Base's is rewrite churn, and Base passes more often out of it.

### 3.2 Examples (path under `runs/eval/v2/heldout/trials/`, turn numbers count agent steps in `agent/trajectory.json`)

1. **`e1.o_v2.medium_shard2__software_engineering_task_2913.r0.a1`** (timeout, reward 0).
   - T3: one 4,245-character script, with a `Path + str` bug and a tuple bug.
   - T4–T8: "The patch did not apply correctly", "The sed replacement did not apply", then a patch that leaves two versions of the line.
   - T26–T27, T35–T42: more misses, then indentation errors introduced by the patches. T53–T60: duplicate code blocks. 77 turns, never a rewrite.
   - Base on the same task (`e1.base_nothink.…2913.r0.a1`): one 5,799-character script at T3 that works, checks, done at T9, reward 1. Teacher: one 6,437-character script at T3, done at T8, reward 1.
2. **`e2.o_v2.medium_shard1__software_engineering_task_7162.r0.a0`** (timeout). T34–T36 "The replacement likely failed because … the old string did not match"; T37–T39 a `sed` leaves the shell at a quote prompt; T41–T46 indentation; T48 "the previous rewrite … accidentally removed the … parsing block". Base ended in 20 turns and passed.
3. **`e2.o_v2.medium_shard1__file_operations_task_6501.r0.a0`** (timeout). T3–T6: invalid JSON escapes from a regex inside a heredoc. T13–T26: the same 879-token reply 14 times in a row at temperature 0.7, each rejected. T28–T35: the same again after the handoff. Base ended in 14 turns and passed.
4. **`e2.o_v2.medium_shard1__debugging_task_13723.r0.a0`** (ended, reward 0). T4: "The patch script failed because the exact pattern … did not match". T5: "The pipeline has been patched with a threading.Lock … The task is complete." T6 confirms. Base took 18 turns and passed.
5. **`e2.o_v2.medium_shard2__software_engineering_task_2664.r0.a0`** (ended, reward 0). T2 writes all four deliverables in one reply (setup.py 1,305 characters), T4–T5 complete. Base writes one file per turn (6,228 and 9,398 characters), finds two syntax errors at T7, fixes them, passes at T13. The teacher takes the same 4-turn route as the student and also fails.
6. **`e2.o_v2.medium_shard2__debugging_task_0738.r0.a0`** (timeout). T7–T81: "the terminal is still blocked", with Ctrl-C variants for 75 turns. Trials with ≥ 5 such turns: O 54, R1 34, R1v 43, R1+ 39, Base 2.
7. **Over-length reply**, `e1.o_v2.easy__data_querying_task_1433.r0.a0`, `result.json` all_messages index 29: "Alternative: Use a FILTER with a subquery … No." repeated to the 8,192-token cap.

### 3.3 Completion is rubber-stamped (real, but small)

`a21_confirm.py`. After the harness asks "Are you sure you want to mark the task as complete?":

- Base confirms at once in 91 of 432 trials and goes back to work in 338.
- O confirms at once in 313 of 319; R1 307 of 310. The teacher does in 573 of 581.
- Base's second look is read-only in 308 of the 338; it changes files in 30, and 7 of those pass. So this habit is worth at most about 1 point at 900 s and about 3 at 4 h (5 of 150).

### 3.4 Over-length replies are a symptom

- Of the 40 recoverable O over-length replies, 33 (82%) are repetition loops. 24 of the 40 run away inside `analysis` and 16 inside a command (`a16_ovtype.py`).
- They occur from the first turns on: 9.7 per 1,000 turns in turns 1–5, against 2.0 for Base (`a15_ovpos.py`). So they are not only a long-context effect.
- They are mostly chance events: of the 300 e1 tasks, 62 had one in e1 and 70 in the c2r re-run, with 25 in both (`a8_pp1.py`).
- On the 62 e1 tasks, O passed 5 in e1, 9 in c2r and 9 under the presence penalty; Base passed 9. A re-run without the penalty recovers as much as the penalty does. I agree with the project: the loops cost time, not passes.

### 3.5 No gain where things go smoothly

On the 133 tasks O ends within 8 turns, O 60 and Base 60. The teacher-forced loss is equal for O, R1, R1v and R1+ (0.542–0.547) although their instructions and environments differ, and S's loss on this teacher is worse than Base's (0.776 vs 0.735) while its own training loss fell 0.41 → 0.26. The loss measures fit to one teacher's manner, not task skill.

## 4. Verdict on each candidate

| | candidate | verdict | deciding evidence |
|---|---|---|---|
| a | recipe overfits surface style | **not decidable** | No overfit in the loss: O train 0.574 (epoch 1) → 0.504 (epoch 2), held-out 0.542 (`runs/sft_backup/o_v2_s1/log_history.json`). But the style is taken over wholesale, and one recipe was used throughout. Gate arms (293 rows × 3 epochs, 40% of O's row-passes) show the same patch habit, half the over-length rate (12–15%) and the same pass. |
| b | too little data | **not decidable**; no trend in range | 293 rows (gate 20.0 / 22.3%), 1,092 (O 20.7% on the same 300 tasks), 1,379 (o_v2c), 1,423 (R1+) all sit at or under Base 22.0%. Nothing here speaks to 35k rows. |
| c | 4B capacity | **not decidable** alone; supported as half of (e) | Same strategy, teacher fails 7.5% of patches, students 32–36%. No larger student was trained. |
| d | short teacher trajectories | **supported, indirect** | 4.6% of O's supervised turns are past turn 20 and 0.8% past turn 30; O spends 52% and 36% of its eval turns there (`a14_shift.py`). O's hazard of first declaring completion falls from 2.3–3.6% per turn before turn 20 to 0.2–0.9% after (the other students are alike); Base holds 1.6–2.4%, the teacher 14% (`a5_dyn.py`). The deficit is on tasks where Base needs > 12 turns. |
| e | teacher style unfit for a 4B executor | **supported, direct** | Section 3.1: patch share 3.4% → 18–23%, admitted failures 34%, −7 points paired on patch-failure tasks in all four students, 31 of 37 turn-cap trials at 4 h. |
| f | unfiltered failure trajectories | **refuted** | gate_f (fail-only) is not worse than gate_a (22.3 vs 20.0%) and ends more runs (59.0 vs 53.3%); its late completion hazard stays at Base's level while gate_a's collapses. |
| g | train/serve mismatch | **refuted for the listed items; one gap found** | See below. |
| h | eval sampling | **refuted** for the presence penalty; other knobs untested and unlikely | pp1: over-length 62 → 11, pass unchanged. Base thinking on vs off: +0.0. The 14 identical replies in example 3 show distributions too peaked for temperature to matter. |
| i | no summary handoffs in training | **refuted**, more firmly than reported | o_v2c did learn the handoff: 157 of 158 summaries are prose with a median 5,404 characters, against 1,253 characters of command-format JSON for o_v2 (`a10_summ.py`). Completion still did not move (+0.3). |

**Detail for (g)** (`a20_mismatch.py`, `peek.py`):
- Chat template: one file, sha `fdd20198…`, in every `*.meta.json`, in `gpu/restart_eval_vllm.sh` and in `gpu/serve_vllm.sh`. The generation prompt (`<think>\n\n</think>\n\n`) equals the training render.
- First user message: the text before "Task Description:" has one hash across 2,184 training rows and 400 sampled eval trials. Teacher and student classes share Harbor's prompt.
- History turns: with thinking off there is no reasoning field, so the student class sends content unchanged.
- Confirmation protocol: identical; the students follow it (section 3.3).
- Masked turns: 317 in O. Students' parse-error rate (1.0–2.1% of turns) is near the teacher's (2.1–2.3%); ≥ 3 in a trial happens in 2–4% of trials. Minor.
- Truncated rows: 42 of 1,092 in O. Minor.
- **Gap: screen-mode observations.** When Harbor cannot diff the terminal buffer it sends "Current Terminal Screen" (the last screenful) instead of "New Terminal Output". That is 0.8% of observations in O's training rows, 15% in O's eval trials, and 27% from turn 21 on (Base 19%). After such an observation the student's next analysis says the output is missing or cut off in 23% (O) and 31% (R1) of cases, against 1.2% for Base and S. This is a concrete case of (d), not a rendering bug.
- Cosmetic: the over-length error tells the model it "exceeded 40960 tokens" (from `model_info`), while the cap is 8,192. Same for every row.

**Outside the list.** R1's extra gap to O is partly a separate effect: on tasks R1 ends within 8 turns it passes 37 against Base's 49 (O 60 vs 60, R1v 49 vs 50, R1+ 45 vs 46). That fits training on the short recovered instructions.

## 5. What would change my mind

- A student trained with this recipe on trajectories that do not use the teacher's workflow still loops and stops ending runs. Then the recipe (a) is the cause, not (d)/(e).
- A blind re-label shows the "patch failed" phrases do not track real patch failures. My 34% rate rests on the students' own statements.
- A paired analysis conditioned only on pre-treatment task features removes the −7 points.

## 6. The one experiment

**Self-distillation control: train the same recipe on Base's own trajectories.**

- Data: run Base (thinking off, eval settings) once on the 1,092 O training tasks. Export all 1,092 trajectories unfiltered, exactly as O was exported.
- Train: one adapter, the registered recipe unchanged.
- Evaluate: the 300 e1 tasks, interleaved with a fresh Base row.
- Reading:
  - The control behaves like Base (over-length near 2%, ends near 69%, patch share near 3%, pass within noise): the recipe is innocent, and the cause is what was imitated (d, e). The remedy is then on the data side: teacher data that shows recovery, or a teacher constrained to a workflow the student can execute.
  - The control degrades like the students (over-length near 20%, ends near 50%): the recipe or small-data SFT itself is the cause (a), and a recipe sweep is the next step.
- Cost: about 40 GPU-hours on the 3 × 4090 server. Rollouts 1,092 trials ≈ 23 (at e1/e2's rate of about 142 trials per hour on 3 GPUs), training ≈ 4, eval 600 trials ≈ 13. No API cost; Docker on the VM for the rollouts.

## 7. Limits of this review

- Conditioning on student behaviour (patch failures, non-ending) is post-treatment. The symmetry check in section 2 is the guard, not a proof.
- Patch-failure rates come from a regex over the students' analysis text. Command types come from regexes over keystrokes.
- No logits were available, so nothing here measures per-token or per-turn loss.
- k = 1 per task. The c2r re-run of O moves completion by 3 points with no change of setting.
