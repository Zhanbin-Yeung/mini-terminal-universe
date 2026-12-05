# Post-hoc 4 h check (round p1h): final report

Design: docs/analysis_plan.md, amendment 2026-11-29 ~02:35Z. 150 held-out tasks (data/sets/heldout_posthoc1h_150.csv),
the 5 headline rows, k=1, 750 trials, agent clock 14,400 s, Terminus-2 cap of 500 turns, otherwise as e1/e2.
The check is descriptive and post hoc; the primary result stays the e1+e2 900 s score (runs/eval/v2/score/e1e2).

Run: 2026-11-29T11:38:10Z to 2026-11-30T13:25:11Z. 750 done, 0 unresolved, 0 excluded.
Files in this directory: score.py output (bootstrap.md, rows.csv, trials.csv, ...), `timeout_zero.md`,
`budget/by_budget.{md,csv}`, `budget/by_budget_pairs.json`.

## Final pass rates (150 tasks per row)

| row | verifier (primary) | forced stops = 0 | 500-turn cap hit | capped trials that passed | AgentTimeout |
|---|---|---|---|---|---|
| base_nothink | 0.293 | 0.287 | 10 | 1 | 1 |
| o_v2 | 0.240 | 0.213 | 37 | 4 | 1 |
| r1_v2 | 0.213 | 0.200 | 36 | 2 | 0 |
| r1plus_v2 | 0.193 | 0.187 | 32 | 1 | 4 |
| r1v_v2 | 0.227 | 0.207 | 32 | 3 | 0 |

At 4 h the 500-turn cap, not the clock, is the binding forced stop: 147 of 750 trials (20%) hit it, against 6
AgentTimeouts. The trained rows hit it 3 to 4 times as often as Base (32 to 37 vs 10).

Paired gaps (points, 95% bootstrap CI over the 150 tasks): see `timeout_zero.md` (both versions side by side) and
`bootstrap.md`. Headline: O-R1 +2.7 [-2.7, +8.0] (timeout=0: +1.3 [-4.0, +6.7]); O-Base -5.3 [-12.0, +0.7]
(timeout=0: -7.3 [-13.3, -1.3]); R1-Base -8.0 [-14.0, -2.7]. G1 fails here as well, so retention is not reported.

Note (lead, 2026-11-30): the registered secondary column zeroes AgentTimeout only. None of the 6 AgentTimeout trials passed, so under that literal rule the secondary column equals the verifier column. The "forced stops = 0" / "timeout=0" column here also zeroes the 500-turn cap, which binds at 4 h; it is kept as that extension of the registered rule.

## By agent-time budget

`budget/by_budget.md`. At budget B a trial passes only if the agent ended on its own within B s with reward 1;
turn-capped trials count 0 at every B.

| row | @900 | @1800 | @3600 | @7200 | @14400 | e1/e2 900 s, same tasks (verifier / timeout=0) |
|---|---|---|---|---|---|---|
| base_nothink | 0.193 | 0.240 | 0.280 | 0.287 | 0.287 | 0.193 / 0.160 |
| o_v2 | 0.160 | 0.173 | 0.180 | 0.193 | 0.213 | 0.213 / 0.193 |
| r1_v2 | 0.173 | 0.193 | 0.200 | 0.200 | 0.200 | 0.160 / 0.127 |
| r1plus_v2 | 0.153 | 0.167 | 0.173 | 0.180 | 0.187 | 0.153 / 0.120 |
| r1v_v2 | 0.127 | 0.160 | 0.173 | 0.200 | 0.207 | 0.160 / 0.140 |

The 900 s point of the check and the e1/e2 900 s trials are different samples of the same tasks (k=1 each): e1/e2
ran with a 900 s clock (the agent saw that limit only as a cut) and different VM and network conditions (below).
Compare them with that caveat; the gap columns of `by_budget.md` give the paired versions.

## Re-runs

- Outage re-runs (GPU account balance ran out, container restarted ~02:31Z on 2026-11-30): the 24 trials in flight
  ended 02:30:56 to 02:31:07Z with "Server disconnected", classed infra by the existing rule, all a0, re-run as a1
  from scratch. Per row: base_nothink 1, o_v2 4, r1_v2 7, r1plus_v2 6, r1v_v2 6. The a1 results stand. They include
  5 passes (r1_v2 2, r1plus_v2 2, r1v_v2 1) and 15 turn-capped. Launch gap 02:30:56 to 02:35:27Z.
- Agent-caused infra signatures (re-run under the written rule; footnote both ways): the row's score is the same
  whether the first attempt counts 0 or the re-run is kept, because every re-run below ended with reward 0.
  - base_nothink medium_shard2__security_task_3691: passwd broken ("unable to find user root"), a1 reward 0.
  - o_v2 medium_shard2__debugging_task_2324: the agent's rmtree deleted /app (chdir to "/app" failed), a1 reward 0.
- Suspect re-runs (verifier timeout): 6, five of them system_administration_task_0264 (one per row, as in e1/e2) and
  base_nothink security_task_1638; 3 ended suspect_twice (scored 0 by the suspect rule).

## Run conditions

- Replay shared the VM from ~13:00Z on 2026-11-29 (concurrency 4, holds while load1 >= 8, no GPU). The trials
  launched 11:38 to ~13:00Z did not share it.
- VM load1, one sample per minute from 12:56Z (`runs/eval/v2/load_p1h.log`, 1,469 samples): median 7.5, p90 10.5,
  max 29.6; 5 minutes above 20 (02:37Z after the 24 outage re-runs launched together; 08:03 to 08:07Z). Before
  12:56Z only the maximum was kept: 16.9.
- Transit (the VM to GPU ssh tunnel; e1, e2 and p1h all ran over it). Per-request proxy median duration by window:
  - e1 8.2 / 7.9 / 8.1 s, e2 ~7.2 s;
  - p1h 11:38 to 14:40Z 7.9 / 7.9 / 7.2 s; 14:40 to 17:40Z 14.6 / 14.6 / 15.9 s (link congestion; engine-side decode
    stayed 45 to 49 tok/s per stream, 37 launch holds totalling 927 s); every later window 6.5 to 8.2 s.
  - Tunnel /v1/models probe (from 17:46Z, `runs/eval/v2/tunnel_p1h.log`): median 0.38 s in every window, p90 0.42
    to 0.76 s.
  Rows are interleaved in one schedule and routed to replicas without regard to row, so the paired gaps are fair.
  The absolute time budgets carry a network-speed caveat: in the congested window a turn took about twice as long.
