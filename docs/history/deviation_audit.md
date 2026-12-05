# Deviation audit: every place we differ from the source papers

Compiled 2026-11-26 ~13:45Z by the lead, at the user's request. Each row was checked against the paper text in `references/` (TU = 2609.04148, NVIDIA = 2602.21193); the citation is in the "paper" column. "Who" says who decided. Rows are grouped by stage, and the ones that most plausibly moved results are marked ★. The principle for a replication, stated by the user: by default, follow the source exactly, and deviate only with the user's explicit sign-off. Rows marked "lead, not discussed" broke that principle.

## A. Pipeline (data synthesis)

| # | item | paper | ours | who | status |
|---|---|---|---|---|---|
| A1 ★ | Scaffold for completion, judge, Single-WS, verifier | Claude Code (TU §3.3, l.414) | own minimal loop `pipeline/agent_loop.py` (bash + write_file) | lead, not discussed | A/B: good new tasks 48% (ours) vs 96% (Claude Code). **Reverted in the re-run** (decisions 2026-11-26) |
| A2 ★ | Models for those stages | Qwen3.7-Max, xhigh effort, for every stage (TU l.414) | V4-Pro: completion, Single-WS, verifier. V4.1-Flash: intent recovery, judge | lead, not discussed | **Re-run: V4.1-Flash for every stage at xhigh** (user: "用flash就行"). It matches Qwen3.7-Max on TB2.1 (74.5 vs 74.5; *source not recorded, unverified, noted 2026-12-02*) |
| A3 ★ | Text placed in the completion prompt's `<ORIGINAL_INSTRUCTION>` slot, and given to the judge | ambiguous: the slot is named ORIGINAL_INSTRUCTION, but TU B.1 says "recovered request" | core_objective | lead, ambiguity not flagged | TU l.382: for a single-round trajectory the sole user request defines the task. **Re-run fills the verbatim request** (spec invention 9/30 → 1/30) |
| A4 | Completion network | "standardized ubuntu:24.04 container with network access" (TU §3.1) | package managers only | lead, not discussed | **reverted in the re-run** |
| A5 | Completion must keep "complete" files byte-identical | not stated | enforced by prompt | lead, not discussed | **reverted in the re-run** |
| A6 | Seed filter (≥5 files, ≥100 lines) | TU keeps 33% of LFM2 (Table 12) | 58%: path-only files are counted | lead (implementation) | measured: sufficiency unchanged either way |
| A7 | Intent-recovery trace/evidence format | placeholders only (listing_05) | own format, long fields clipped | lead (unspecified in paper) | not tested |
| A8 ★ | Teacher re-solve: thinking | Qwen3.7-Max xhigh (thinking on) | V4.1-Flash, thinking off | lead (2026-11-25, logged) | reason: 40k student context |
| A9 | Teacher re-solve: scaffold | Claude Code | Harbor Terminus-2 JSON | lead (logged) | reason: same format as the eval and as NVIDIA's data |
| A10 | Teacher model | Qwen3.7-Max | V4.1-Flash | user (2026-11-24) | — |
| A11 | Cross-WS, Multi-Round | part of TU | not done | project scope | — |
| A12 | Scale | 46k environments | 1,100 seeds, 984 sufficient; M3 on a 50% subset | project scope / budget | — |

## B. Training

| # | item | paper | ours | who |
|---|---|---|---|---|
| B1 ★ | Student and method | TU: Qwen3.5-27B full FT. NVIDIA: Qwen3-8B/14B/32B full FT, 32 GPUs | Qwen3.5-4B, LoRA r64, 1 GPU | project scope (start) |
| B2 ★ | Data size | TU: 35.8k per ablation arm. NVIDIA: 83k–264k | about 1k per arm | project scope / budget |
| B3 | Max train length | TU 256k; NVIDIA 32,768 | 40,960 | lead (logged) |
| B4 | Rejected (harness-error) turns | not stated | kept in context, masked from loss | lead (logged) |
| B5 | Thinking in training rows | TU: on and interleaved | off (follows A8) | lead |
| B6 | Hyperparameters | TU: constant lr 7e-6, batch 256, 2 ep (nothing else stated). NVIDIA: lr 2e-5, cosine with 10% warmup, AdamW (0.9, 0.95), weight decay 1e-4, clip 1.0, batch 128, 2 ep | LoRA r64/α128/dropout 0.05; lr 1e-4 (the plan's starting value, not tuned), cosine with 3% warmup, AdamW defaults (0.9, 0.999), weight decay 0, clip 1.0, effective batch 16, 2 ep. Full-FT optimizer numbers are not carried over to LoRA | lead; recipe confirmed by the user 2026-11-27 (decisions.md) |
| B7 | Success filtering | none for Intent Recovery (TU §6.1); NVIDIA: no filter is best (Table 7) | none (registered); filtered arms added in the gate test | follows paper |

## C. Evaluation

| # | item | paper (TU Table 20, Nemotron-Terminal-32B column, the closest analogue) | ours | who |
|---|---|---|---|---|
| C1 ★ | Context summarization | threshold 32,960 | off at the time of this audit: an overflow counts as a failure. *Later: on at 32,960 for every student eval (user, 2026-11-26 ~16:30Z); still off for the teacher re-solves, so training rows have no summary handoff (noted 2026-12-01).* | lead, not discussed |
| C2 ★ | Student thinking | on | off (follows A8) | lead |
| C3 | Sampling | temperature 0.6, top-p 0.95, top-k 20 | 0.7 / 0.8 / 20 (Qwen card's non-thinking setting, follows C2) | lead |
| C4 | presence_penalty | not listed (default 0) | 0 | **same as paper** (it differs only from the Qwen model card, 1.5) |
| C5 | Context / turn max tokens | 40,960 / 8,192 | 40,960 / 8,192 | same |
| C6 ★ | Wall clock | TB 4 h (TU) | held-out: NVIDIA task.toml (900 s); TB2.1: the official per-task timeouts. Plus a post-hoc check after e2 at TU's 4 h and 500 turns (5 headline rows × 150 tasks) | lead; check added by the user (2026-11-28, 4 h on 2026-11-29) |
| C7 | Serving | not stated | b1 and the first hours of e1: one 4090 at n=24 (decode-bound, which raises timeouts). From 2026-11-28: three identical replicas at a total n=24, 8 per GPU, about 1.4× the per-stream speed; e1 restarted | user (2026-11-28) / hardware |
| C8 | TB runs | 6 (TU) | 3 planned, now conditional on the gate | user + lead |
| C9 | Main benchmark | TB2.1 | 300 held-out NVIDIA tasks (needed for O vs R1), plus TB2.1 | project design |

## What can be reverted, and what it costs
- **No retraining needed** (re-evaluate existing adapters): C1 summarization on, and C6 a longer wall clock. GPU time only. Both are post-hoc changes to the registered eval and must be labelled as such.
- **Needs stage-A rerun** (API plus VM): A1–A3. The A/B and the 30-seed test measure how much they matter before anything is redone.
- **Needs retraining**: B1, B2, B6. Out of budget.
