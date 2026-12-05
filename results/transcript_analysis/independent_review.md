# Independent review: attribution, running tests, decisions ahead

Fable, 2026-12-01 ~01:34Z, at the user's request through the lead session. Read-only: nothing was run on the GPU server or the DeepSeek API, and this file is the only repo file written.

**What I read.** `runs/eval/v2/score/{e1e2,p1h}/` (tables and `trials.csv`), `runs/analysis/replay_transfer/summary.json`, `runs/eval_loss_teacher_ref/val_paired.md`, `runs/analysis/c5_v2/summary.json`, `runs/analysis/sft_attribution_check_20261201/critic.md`, `runs/resume/sft_attribution_verified_20261201.md`, `runs/teacher_ref/heldout_r1c/report.md`, `docs/analysis_plan.md` (amendments 2026-11-29 → 2026-12-01), `docs/decisions.md` (2026-12-01), `pipeline/export_o_v2c.py` (header), `data/sft/{o_v2,r1_v2,s_nothink_v2}.jsonl`.

**What I did not open.** No pp1 or c2 trial directory, score or contrast. Two of my scripts touch shared logs, and both filter before reading any value: the request-log script drops every line with `presence_penalty != 0` or a timestamp at or after 2026-11-30T13:30Z; the trial-log script reads only the final attempts listed in the e1e2 and p1h `trials.csv` (it asserts the `e1.`, `e2.`, `p1h.` prefixes).

**Numbers.** Every number below was recomputed by me from `trials.csv`, trial logs or the request log unless it is marked *(report)*, meaning I copied it from the named report without recomputing. Intervals are 95% paired bootstrap over tasks (4,000 resamples in my scripts, so the last digit can differ from the lead's 10,000).

---

## 1. Bottom line

| Question | Verdict | Confidence |
|---|---|---|
| 1. Why are the students below Base? | After training, runs that are not solved quickly go bad: over-length replies, loops, and few passes. The upstream cause is not identified. It is not specific to the TU pipeline: O and S show the same. | High on the description, low on any single cause |
| 1b. "Non-termination, not wrong answers" | Holds as arithmetic at 900 s. It does not hold at 4 h, and it should not be stated as the general characterisation. | High |
| 2. pp1 | Well aimed, more than the attribution check knew: it targets a failure I measured (over-length replies). Two wording rules need narrowing before it is scored. | Medium-high |
| 2. T2 → o_v2c → c2 | Worth finishing, but it tests less than its wording says. A null says little about "short teacher trajectories". Its best use is as a near-replicate of O. | Medium-high |
| 2. pp2 | The trigger can fire in a case where pp2 cannot change any conclusion. If it runs, O must be in the same round as R1. | Medium |
| 3. Claims | Q1: report the data-side loss (replay transfer) as the answer and the student gaps as bounds. Q2: no detectable effect, with bounds. No "training value retained" number. | High |
| 3. More GPU experiments | None beyond what is approved, except one extra row if pp2 runs. | Medium |
| 4. Process | Honest. Four fixes: narrower null wordings, a ledger of post-hoc rounds, the card label, and one sentence in the resume summary that the 4 h data contradict. | High |

One correction to my own earlier advice: on 2026-11-29 I inferred that more time would move the students toward Base. The 4 h check showed the opposite. That inference was wrong.

---

## 2. Question 1: attribution

### 2.1 What the eval shows

**At 900 s, 600 tasks (e1+e2).** Pass, row − Base: O −2.8 [−6.2, +0.3], R1v −5.3 [−8.5, −2.0], R1 −6.3 [−9.7, −3.0], R1+ −4.2 [−7.5, −0.8]. Share of trials the agent ended itself, row − Base: O −16.5 [−20.7, −12.3], R1v −17.3, R1 −18.0, R1+ −19.3; every interval is far from 0.

Paired split of the 600 tasks by who ended the trial itself (passes: Base, row):

| row | both ended | Base ended, row cut | row ended, Base cut | both cut |
|---|---|---|---|---|
| O | 276 (99, 101) | 140 (35, 12) | 41 (1, 10) | 143 (13, 8) |
| R1v | 278 (100, 90) | 138 (34, 10) | 34 (1, 6) | 150 (13, 10) |
| R1 | 267 (95, 87) | 149 (39, 11) | 41 (5, 8) | 143 (9, 4) |
| R1+ | 266 (95, 94) | 150 (39, 16) | 34 (0, 6) | 150 (14, 7) |

**At 4 h / 500 turns, 150 tasks (p1h).** Pass, row − Base: O −5.3 [−12.0, +1.3], R1v −6.7 [−13.3, +0.0], R1 −8.0 [−14.0, −2.7], R1+ −10.0 [−16.7, −3.3]. The same split:

| row | both ended | Base ended, row not | row ended, Base not | neither |
|---|---|---|---|---|
| O | 109 (38, 32) | 29 (5, 3) | 3 (0, 0) | 9 (1, 1) |
| R1v | 114 (40, 31) | 24 (3, 2) | 2 (0, 0) | 10 (1, 1) |
| R1 | 111 (39, 30) | 27 (4, 0) | 1 (0, 0) | 11 (1, 2) |
| R1+ | 109 (38, 28) | 29 (5, 0) | 3 (0, 0) | 9 (1, 1) |

Passes by the row's own agent time in p1h (no conditioning on what the other row did):

| row | passed within 900 s | 900–3,600 s | later or at a forced stop | total |
|---|---|---|---|---|
| Base | 29 | 13 | 2 | 44 |
| O | 24 | 3 | 9 | 36 |
| R1v | 19 | 7 | 8 | 34 |
| R1 | 26 | 4 | 2 | 32 |
| R1+ | 23 | 3 | 3 | 29 |

What happens to trials still running at 900 s in p1h:

| row | still running at 900 s | of those: pass | ended itself, wrong | hit the 500-turn cap |
|---|---|---|---|---|
| Base | 57 of 150 | 15 (26%) | 31 | 10 |
| O | 70 | 12 (17%) | 24 | 37 |
| R1v | 82 | 15 (18%) | 36 | 32 |
| R1 | 77 | 6 (8%) | 35 | 36 |
| R1+ | 84 | 6 (7%) | 41 | 32 |

So Base gains 15 passes after 900 s and the students gain 6 to 15 from more long runs. That is why the gap widened with time: the 900 s clock had been hiding Base's long successes as well as the students' long failures.

### 2.2 Is "non-termination, not wrong answers" sound?

**Partly, and not as the general statement.**

- **How "finished" is defined.** `finished` means the agent declared `task_complete` itself: no AgentTimeout and no turn cap. It is a choice the model makes, so it is an outcome of training, not a neutral filter.
- **Pooled pass-given-finished compares different tasks.** "Base 32.2%, O 35.0%" divides by 416 tasks for Base and 317 for O. The like-for-like version is the "both ended" column above.
  - At 900 s it supports the claim for O (101 vs 99) and R1+ (94 vs 95). R1 and R1v are 8 and 10 passes lower on about 270 tasks, so even at 900 s the R1 family has a small finished-but-wrong component.
  - At 4 h it contradicts the claim for every row: on the tasks both ended, the students have 6 to 10 fewer passes out of about 110. Pass given finished is 25–29% for students against 31% for Base *(report, finished.csv)*.
- **The 900 s result is partly where the clock put the failures.** A student that stops early with a wrong answer and a Base trial that is cut at 900 s both score 0, so that loss is invisible at 900 s. At 4 h the Base trial often passes and the loss appears as "student finished, wrong".
- **The critic's loss/win table conditions on Base passing.** With k=1 that selects tasks where Base was lucky, so it overstates student "finished-wrong" losses. I use the unconditional tables above for that reason.
- **Non-termination itself is real at both clocks.** Students hit the 500-turn cap 32–37 times against Base's 10, and time out 47–50% against 31% at 900 s.

A statement the data support at both clocks: *after training, a run that is not solved in the first minutes rarely recovers. It more often produces over-length replies and loops (2.3), and it ends in a pass 7–18% of the time against Base's 26%. At 900 s this shows as timeouts. At 4 h it shows as turn-cap hits and as wrong answers the agent declares complete.*

### 2.3 New evidence: over-length replies

The attribution check counted over-length replies only to refute a claim about a 4,096 cap. Counted per trial, they are the largest behavioural difference I found. Source: the Harbor line "Output length exceeded … hit max_tokens limit" in each final attempt's `trial.log`. One such reply is up to 8,192 tokens, about 190 s at 43 tok/s, which is a fifth of the 900 s clock.

| round, row | trials with ≥ 1 over-length reply | among self-ended trials | among trials not self-ended | pass: affected vs unaffected | paired difference to Base |
|---|---|---|---|---|---|
| e1e2 Base | 13/600 (2.2%) | 1% | 5% | 2/13 vs 146/587 | |
| e1e2 O | 131/600 (21.8%) | 8% | 38% | 15/131 vs 116/469 | +19.7 [+16.2, +23.0] |
| e1e2 R1v | 130/600 (21.7%) | 5% | 40% | 9/130 vs 107/470 | +19.5 [+16.2, +23.2] |
| e1e2 R1 | 154/600 (25.7%) | 9% | 43% | 18/154 vs 92/446 | +23.5 [+20.0, +27.2] |
| e1e2 R1+ | 152/600 (25.3%) | 8% | 42% | 11/152 vs 112/448 | +23.2 [+19.3, +27.0] |
| e1 S | 57/300 (19.0%) | 3% | 36% | 6/57 vs 45/243 | +16.7 [+12.0, +21.7] |
| e1 gate_a | 45/300 (15.0%) | 6% | 26% | 6/45 vs 54/255 | +12.7 [+8.3, +17.0] |
| e1 gate_f | 37/300 (12.3%) | 6% | 21% | 7/37 vs 60/263 | +10.0 [+6.0, +14.0] |
| e1 Base native | 15/300 (5.0%) | 3% | 9% | 2/15 vs 64/285 | +2.7 [−0.3, +5.7] |
| p1h Base | 11/150 (7.3%) | 4% | 6 of 12 | 2/11 vs 42/139 | |
| p1h O | 60/150 (40.0%) | 23% | 34 of 38 | 12/60 vs 24/90 | +32.7 [+24.7, +40.7] |
| p1h R1v | 61/150 (40.7%) | 32% | 24 of 34 | 9/61 vs 25/89 | +33.3 [+25.3, +41.3] |
| p1h R1 | 56/150 (37.3%) | 21% | 32 of 38 | 3/56 vs 29/94 | +30.0 [+22.0, +37.3] |
| p1h R1+ | 68/150 (45.3%) | 31% | 33 of 38 | 5/68 vs 24/82 | +38.0 [+30.0, +46.0] |

Further facts:
- **Share of decode time.** In the request log, replies that stopped on length take 15–17% of all decode time for the four v2 students in e1e2 and 10–24% in p1h, against 2–3% for Base.
- **It is a tail, not longer replies in general.** Median completion tokens per request are 307–312 for students and 243 for Base, and Base has more replies of 2,000 tokens or more (10.0% against 3.4–4.2%). The students' 99th percentile is 6,837–8,192 (the cap); Base's is 4,131.
- **Association with the completion gap.** Among e1e2 trials without any over-length reply, the not-self-ended share is 37–39% for students and 29.6% for Base. Over all trials it is 47–50% against 30.7%. So trials with an over-length reply carry about half of the completion gap. This is an association: those trials may also be the harder tasks.
- **All seven trained adapters show it**, including S (NVIDIA's own data, a different teacher) and the two gate arms (v1 data, a different recipe).
- **The training data teach long single replies.** In `o_v2`, 41.5% of rows have at least one supervised assistant turn of 8,000 characters or more (5.1% of supervised turns; maximum 32,731 characters). `r1_v2`: 41.0%. `s_nothink_v2`: 44.7%. The teacher itself went over length in 15 of 300 reference trials *(report, T1)*.

Not checked: what the over-length replies contain. They are re-asked inside the turn and are stored nowhere I could find, so I cannot say whether they are repetition or a file that is simply too long.

### 2.4 Explanations: supported, ruled out, untested

**Supported by direct measurement (proximate behaviour).**
- Over-length replies, about 10 times Base's rate (2.3).
- Loops to the turn cap: 32–37 of 150 against 10 (p1h).
- Long runs that seldom pass: 7–18% against 26% (2.1).
- JSON-escape parse failures in python-heredoc turns. Real, but a small direct cost: about 1–2% of turns *(report, critic)*.

**Ruled out or contradicted.**
- *The clock is too short.* More time widened Base's lead (p1h).
- *Something specific to the TU pipeline's data.* O (original environments) and S (NVIDIA's raw trajectories) have the same timeouts and over-length replies as R1.
- *Truncation of training rows.* The gate arms had none and still show it *(report)*.
- *Training on failed trajectories.* gate_f is not below gate_a: +2.3 [−2.3, +7.0] *(report)*. Weak evidence: 293 rows each, v1 data.
- *Serving speed differs between rows.* Tokens per LLM-second: 41–44 for every row in every round.
- *A chat-template mismatch.* Checked earlier *(report, decisions.md)*.
- *The eval's context settings make any model loop.* T1: the teacher ended 300/300 trials itself under them, pass −2.3 [−6.3, +1.7] *(report)*.
- *Collapse is triggered by summarization.* Half of O's 4 h deficit is on tasks O never summarized *(report)*; students summarize more because they run long. Summarization may still make long runs worse; that part is open.

**Untested. These are the candidate upstream causes, and nothing so far separates them.**
1. **Recipe strength.** LoRA r64 on all linear layers, lr 1e-4 (never tuned), 2 epochs over about 1.1k rows. No sweep, no intermediate checkpoint in the VM backup, one run per arm. It is the one factor shared by all seven adapters besides the harness.
2. **Teacher style without teacher ability.** The teacher solves in a median of 9 turns and about 50 s, with long inline scripts. A 4B model can copy the form (long replies, several commands per turn, early `task_complete`) without the ability that makes it work. T2 does not test this: T1 shows the teacher's turn count does not change under the student's context settings (median 9 → 9).
3. **Decoding.** presence_penalty 0 at temperature 0.7. Base runs at the same setting with a 2% over-length rate, so this can only be an interaction with training. pp1 tests it.
4. **No summary handoff in training.** T2 tests a mild version (3.2).
5. **Scale and headroom.** About 1.1k rows on a Base that already passes 22–25%. Under like-for-like settings the teacher passes 34.3% on the e1 tasks *(report, T1)* against Base's 22.0%, so perfect imitation is worth about 12 points and a realistic gain from 1.1k rows is a few points. The eval's minimum detectable gap is 4.7 at 600 tasks. The experiment had little room to show a gain even if training worked.
6. **Thinking off in training and eval, LoRA instead of full fine-tuning.** Project-scope deviations, untested.

### 2.5 My reading

Training taught a 4B model the surface of a much stronger teacher's behaviour and made its generation less stable in long runs. The measurable part is a tenfold rise in over-length replies and a three-to-fourfold rise in loops to the cap. Quick solves are about unchanged for O and slightly fewer for the R1 family; almost all the damage is in runs that go long. I cannot say whether the recipe, the teacher's style or the decoding setting is responsible, and a single one need not be. The finding says little about the pipeline's data quality, because the original data (O) and NVIDIA's own data (S) do the same thing to this student.

---

## 3. Question 2: the running tests

### 3.1 pp1 (Base and O at presence_penalty 1.5, 300 e1 tasks)

**Does it answer its question?** Yes for a narrower question than the amendment states. vLLM's presence penalty acts inside one reply only (the lead's correction entry says so; I did not re-read the vLLM source). That is exactly the over-length-reply failure in 2.3, so pp1 is better aimed than the attribution check knew. It cannot act on loops across turns, which the same penalty never sees.

**Primary and trigger.** Completion, `o_v2_pp − o_v2` on the e1 tasks, CI lower bound above 0. Workable. What it can detect: the paired half-width for a completion difference on 300 tasks is about ±6 points (O − R1v ±5.7, O − R1 ±6.2 in e1), so it needs an observed gain of about 6 points and a true gain of about 8 for 80% power. The O − Base completion gap in e1 is −15.7.

**Confounds.**
- *Cross-round comparison with no pp=0 row in pp1.* I measured how much the same row moves between two pp=0 rounds on the same tasks, using e1/e2 against the 900 s point of p1h (150 tasks): completion changed by −5.3 (Base), +6.7 (O), −0.7 (R1v), +4.0 (R1), −0.7 (R1+); pooled +0.8. That is what k=1 sampling noise predicts at n=150 (SE about 3.8), with no sign of a systematic round shift. Decode speed was 41–44 tok/s in all three rounds. So the paired CI is an honest yardstick **if pp1's serving speed matches e1's**. That is not guaranteed: pp1 serves 2 adapters per replica where e1 served 9.
- *Completion can rise without anything getting better.* It also rises if the agent declares completion earlier. Pass and pass-given-completion must be read beside it.
- *The gap-to-Base rule is noisy.* "The O − Base completion gap shrinks by at least half" is a point-estimate rule on a difference of differences. Between the two pp=0 rounds above, with no change of setting, that gap moved from −20.7 to −8.7: +12.0 [+1.3, +22.7] at n=150, a shrink of 58%. At n=300 the half-width of this quantity is about ±7.6, and "half" is 7.9.
- *A null does not clear decoding in general.* The penalty cannot reach cross-turn repetition, and temperature is untouched.

**Changes, all text or scoring, none needs a new run. They should be made before pp1 is scored.**
1. Negative wording: replace "not explained by the eval's sampling settings" with "not changed by a presence penalty of 1.5, which in vLLM penalises repetition inside one reply only".
2. "Explains a substantial part of the completion deficit" additionally requires the CI of (O_pp − Base_pp) − (O − Base) to exclude 0. Report the size with its interval.
3. Positive wording: "a presence penalty of 1.5 mitigates …", not "the eval's sampling caused …". Base at penalty 0 has a 2% over-length rate, so the cause is training and the penalty is a mitigation.
4. Add a mechanism measure, descriptive: per row, the share of trials with at least one over-length reply (the `trial.log` line), against the e1 values above for the same tasks. If completion rises and this share does not fall, the gain did not come by the expected route and the round comparison deserves suspicion.
5. Add a serving check, computed pooled over both rows before any contrast: median output tokens per LLM-second and median request duration, against e1. State a tolerance now (I suggest ±5%). Outside it, compare at a speed-matched budget from `agent_secs` (shorten the faster round's budget by the speed ratio) and report both.

### 3.2 T2 → o_v2c → c2

**Does it answer its question?** Only a narrow version.
- *Dose.* Under these settings the teacher summarized in 31 of 300 trials (10.3%) and still took a median of 9 turns *(report, T1)*. So about a tenth of T2 trials will carry a handoff, and the rest are a fresh draw of the same kind of trajectory as o_v2.
- *Cause (3) is not manipulated.* The amendment says causes (1) and (3) "are not separated". T1 shows more: the teacher's trajectories are no longer than before, so "the student never sees recovery in long states" is not tested at all.
- *o_v2c differs from o_v2 in three ways at once:* the handoff rows, a new teacher sample for all 1,092 tasks, and a new training run. Run-to-run variation has never been measured in this project. The four v2 arms, trained on different data, span 0.500–0.528 in completion at 600 tasks, which is the only yardstick available.
- *Row count.* A handoff trial exports as several rows, so o_v2c has more rows and optimizer steps than o_v2. Report both.

**Interpretability.**
- A positive result (CI above 0, so about +6 points) could be the handoffs, the redraw or the training run. With a 10% dose I would not attribute it to handoffs without the next two checks.
- A negative result says only that the handoffs the teacher naturally produces, in about 10% of rows, did not reduce non-termination.

**Changes, text only, before c2 is scored.**
1. Negative wording: "adding the summary handoffs the teacher produces under the eval's context settings (X% of trials) did not reduce non-termination. Whether longer teacher trajectories would is not tested."
2. Positive wording adds: "o_v2c also differs from o_v2 by a new teacher sample and a new training run."
3. Register a second reading now, descriptive: **o_v2c is a near-replicate of O.** Report `o_v2c − Base` on the e1 tasks beside `o_v2 − Base`, and `o_v2c − o_v2` on pass, as the project's first look at how far an arm moves across a data redraw plus a training run. This matters for every 1–3.5 point gap in the headline table, and it costs nothing.
4. Add the over-length measure of 3.1(4) and the serving check of 3.1(5).
5. Split completion and pass by whether the trial summarized, o_v2c against o_v2. If handoffs help, the gain should sit in the trials that summarize.

Optional, about 3 GPU-server hours: run `o_v2` at penalty 0 again inside c2, interleaved with `o_v2c`. That makes the primary a same-round contrast. I rate it low: the round-to-round evidence in 3.1 shows no systematic shift.

### 3.3 pp2 (conditional)

**Is the trigger right?** It is pre-specified and was written before any pp1 contrast, which is the important part. Two problems with what it buys:

1. **It can fire when pp2 cannot change any conclusion.** The trigger looks only at O's completion. If completion rises but O_pp is still below Base_pp on pass by about the same margin, pp1 has already answered "sampling does not explain why students are below Base", and pp2 spends 9–12 h to produce three more rows below Base. pp2 earns its cost only if the penalty moves the trained model's pass rate relative to Base.
   - *Option for the user:* add a second condition, "and the pass-rate difference of differences, (O_pp − Base_pp) − (O − Base) on verifier reward, has a positive point estimate". It is a mild screen (it passes half the time under no effect), and it removes the clearly pointless case.
   - *If the user wants the 1.5 set for completeness regardless,* keep the trigger as written. Both are defensible. It is a cost decision and it must be made before pp1 is scored.
2. **O and R1 would come from different rounds.** O − R1 and O − R1v are the project's first question, and as designed `o_v2_pp` is from pp1 while the R1 family is from pp2. The caveat is written down, but the fix is cheap: **add `o_v2_pp` to pp2** (300 trials, about 3 h). Then every student-vs-student contrast at 1.5 is interleaved, and the two `o_v2_pp` runs give a direct test–retest of a round effect at this setting. Row − Base contrasts would still cross rounds; I would accept that and say so.

**What pp2 cannot do.** With 300 tasks the half-width of row − Base is about ±4.4, so G1 at penalty 1.5 could pass only on an effect of 5 points or more. If O_pp ends near or above Base_pp, the honest statement is "under the card's general-task sampling the students are not distinguishable from Base on 300 tasks". A claim that training helps would need the e2 tasks at 1.5 as a fresh confirmatory run, which is a separate decision.

### 3.4 Deadlines

| Change | Where | Must be fixed before |
|---|---|---|
| Narrow the pp1 null wording; CI on the gap rule; "mitigates" wording | analysis_plan, pp1 amendment | pp1 is scored |
| Over-length measure and serving check, with a stated tolerance | pp1, c2, pp2 scoring | pp1 is scored |
| pp2: decide on the pass condition; add `o_v2_pp` | pp2 amendment (user) | pp1 is scored |
| c2 wordings, the replicate reading, row and step counts, split by summarization | T2 amendment | c2 is scored |

Nothing requires stopping or restarting pp1 or T2.

---

## 4. Question 3: decisions ahead

### 4.1 What to claim on the two questions

**Q-A, O vs R1: how much training value survives the pipeline?**
- **The student eval cannot answer it, and the report should say so plainly.** Training on the original data did not beat Base (O − Base −2.8 [−6.2, +0.3] at 900 s; −5.3 [−12.0, +1.3] at 4 h), so there is no positive training value to retain a share of. G1 failed and the retention ratio is not reported. That rule was registered in advance and it worked as intended.
- **The answer the project does have is on the data side, by replay transfer** *(report, summary.json)*:
  - O 35.1%, R1v 24.4%, R1 3.3% of trajectories pass the original tests when replayed in the original container.
  - Environment loss 10.7 points [8.3, 13.0]: R1v's replay pass rate is 69% of O's. Of O's 383 passing seeds, 233 still pass.
  - Instruction loss 21.1 points [18.7, 23.5]: a solution to the recovered instruction almost never satisfies the original tests.
  - The method's noise floor is small: O's replay agrees with its live reward on 1,088 of 1,089 seeds.
- **A second data-side finding worth stating.** The LLM judge called 99.6% of seeds sufficient *(report, data_analysis.md)* while replay shows a 30% relative loss of functional passes in those same environments. Judged sufficiency overstates functional fidelity.
- **Student gaps are bounds, with their setting.** O − R1 +3.5 [+0.3, +6.7] by verifier reward; +2.7 [−0.3, +5.8] with timeout = 0 *(report)*; +2.7 [−2.7, +8.0] at 4 h *(report)*. O − R1v +2.5 [−0.7, +5.7]. R1v − R1 +1.0 [−2.2, +4.2]. Wording: "the R1-trained student scored about 3 points below the O-trained one, at the edge of what 600 tasks can detect; both are below the untrained model, so this is a difference in harm, not in value."
- **Do not present the teacher-forced loss as retention.** R1 reaches 97.2% of O's loss reduction on held-out teacher trajectories *(report)*, but every adapter cut that loss by about 26% while its pass rate fell. The loss does not track task success here. Report it as "the three datasets are near-equivalent for imitation", with that caveat.

**Q-B, R1+ vs R1: what do new tasks plus verifier filtering add?**
- **No detectable effect.** +2.2 [−0.8, +5.2] at 900 s; +0.8 [−2.0, +3.7] with timeout = 0; −2.0 [−7.3, +3.3] at 4 h *(report)*. Adding 331 verified rows (30% more rows, 29% more steps) moved the pass rate by less than the eval can resolve, in either direction.
- **Data side.** 94 of 100 verified tasks are good on blind audit [87.5, 97.2] *(report, c5_v2)*, plus the M3 funnel and the verifier-accuracy study.

### 4.2 Main findings and limitations

**Findings, strongest first.**
1. Replay transfer splits the pipeline's loss into environment (10.7 points) and instruction (21.1 points), on all 1,092 seeds, paired, with a measured noise floor.
2. Judged sufficiency (99.6%) overstates functional fidelity (a replay pass rate 69% of O's).
3. Verified new tasks are 94% good on a blind audit.
4. No trained 4B student beat Base at 900 s or at 4 h, and that includes training on NVIDIA's own raw trajectories (S − Base −5.0 [−9.3, −0.7] on e1 *(report)*). The student eval failed as a positive control.
5. What training changed is measurable: over-length replies in 22–26% of trials against 2%, timeouts 47–50% against 31%, turn-cap hits 32–37 of 150 against 10. More time helps Base and not the students.
6. Teacher-forced loss on held-out teacher data improved by 26% for every arm while task success fell. It is not a usable proxy for training value in this setup.

**Limitations.**
- One student size (4B), LoRA, about 1.1k rows per arm, one training run per arm, k=1 evaluation, thinking off.
- The teacher's like-for-like margin over Base is about 12 points, so the design had little room to show a gain.
- The held-out tasks come from the same NVIDIA distribution as the seeds. TB2.1 was never run (its trigger did not fire).
- The upstream cause of the student deficit is not identified (2.4).
- A different teacher from TU's, and no Cross-WS or Multi-Round tasks.
- Five post-hoc rounds (p1h, pp1, T1, T2/c2, pp2). Each is labelled; together they are a search and must be reported as one (5).

### 4.3 Further experiments before shutdown, by value per cost

| # | Experiment | GPU-server cost | Value | Recommendation |
|---|---|---|---|---|
| 1 | The scoring additions of 3.1 and 3.2 (over-length measure, serving check, replicate reading) | none | High: they make pp1 and c2 interpretable | Do |
| 2 | `o_v2_pp` inside pp2, if pp2 triggers | about 3 h | Medium-high: interleaves the project's first question at 1.5 and measures a round effect | Do if pp2 runs |
| 3 | `o_v2` at penalty 0 inside c2 | about 3 h | Low-medium | Optional |
| 4 | One O run with a gentler recipe (for example a 5× lower learning rate) | about 4 h training + 3 h eval | It tests the largest untested cause. A positive result commits to retraining every arm and re-running the eval (days), and it reopens "one run per student" | Not unless the user wants to pursue the student-side claim |
| 5 | The e2 tasks at penalty 1.5 | about 15 h | Only meaningful if pp1 and pp2 put O_pp at or above Base_pp | Decide after pp2, not now |

My recommendation: finish pp1 and T2/c2 as approved with item 1, run pp2 only under the tightened trigger and with item 2, then shut the server down. The project's main results are on the data side and are complete. Further student-side spending now buys diagnosis, not a headline.

---

## 5. Question 4: process and reporting

**Verdict: honest, and sufficient after four fixes.**

What is right:
- The registered penalty-0 results stay primary and are not withdrawn. G1's failure is reported, and the retention ratio is withheld as registered.
- Every later round is labelled post hoc and "changes no registered result".
- The pp2 rule was written before any pp1 contrast.
- The correction entry for presence_penalty says the choice was the lead's own, was never put to the user, and rested on a rationale that was half wrong.
- The rule "draw no conclusion that holds under only one setting" is the right one for showing 0 and 1.5 side by side.

What to fix:
1. **The null wordings over-generalise** (pp1: "the eval's sampling settings"; c2: "the training data's context conditions"). Each test moves one narrow lever at one dose. See 3.1 and 3.2.
2. **Add a ledger of post-hoc rounds** to the final report: every round run after the registered analysis, why, what it found, in whichever direction. Add one sentence that no post-hoc round can turn G1 into a pass; a condition under which O matches Base would need a fresh confirmatory run.
3. **The label "the model card's recommended sampling".** `docs/analysis_plan.md` l.64 calls 1.5 the card's "non-thinking mode for general tasks" setting, which implies the card lists other settings. Quote the card's wording in the report and use that exact label. I could not check the card: there is no copy in the repo. Also state both sides of the deviation: the papers list no penalty (TU Table 20, NVIDIA), so 0 follows the papers and departs from the card. The audit's "same as paper" (C4) was true and incomplete.
4. **One sentence in the resume summary is contradicted by the 4 h data.** `runs/resume/sft_attribution_verified_20261201.md` says the deficit is "almost entirely from not finishing, not from wrong answers" and offers that wording for interviews. At 4 h the students have 6–10 fewer passes on the tasks both models finished (2.1). Replace it with the statement at the end of 2.2 and add the over-length finding (2.3), which is more specific and is measured.

Smaller points, already disclosed and fine as they are: the p1h "timeout = 0" column also zeroes turn-cap stops; pp1 ran on 3 GPUs at 24 in flight, not the 2 GPUs in its amendment. Make sure pp1's own report repeats the second.

---

## 6. Not verified

- The content of the over-length replies (repetition or a long file).
- vLLM 0.32's presence-penalty scope. I took it from the lead's correction entry.
- The Qwen3.5-4B model card text.
- Numbers marked *(report)*: the replay-transfer intervals, the T1 report, the teacher-forced loss, the C5 audit, the critic's parse-failure and loop counts, the gate and S contrasts, and the p1h pass-given-finished and timeout = 0 columns.
- Run-to-run training variance. Nothing in the repo can measure it yet; c2 will give the first rough look.

## 7. Scripts

Read-only analyses in the session scratchpad, which is temporary. Each reads `trials.csv`, trial logs or the request log and writes nothing.

- `(scratch script, not kept) rev1.py`: paired splits by who ended the trial, e1e2 and p1h.
- `(scratch script, not kept) rev2.py`: passes by agent time, round-to-round repeatability, decode speed, CI widths.
- `(scratch script, not kept) rev3.py`: no-treatment change in the gap to Base; long-run outcomes.
- `(scratch script, not kept) reqs.py`: length stops and decode-time share per model from the request log (penalty 0, before 2026-11-30T13:30Z only).
- `(scratch script, not kept) lenlog.py`: over-length replies per trial from `trial.log` (e1, e2, p1h final attempts only).
