# Stage 1 replay: fidelity on the 851-row sample

Code: `pipeline/replay/` (see its README). Report numbers come from `pipeline/replay/eval_fidelity.py`. The raw output, with sampled examples per failure category, is in `runs/replay/fidelity.json` (gitignored).

Inputs:
- `data/samples/corpus_mixed_file_operations.parquet`: 851 rows, one trial per row, all `file_operations`, all DeepSeek-V3.2 and Terminus-2.
- `data/samples/tasks_mixed_file_operations/file_operations/<task>/environment/files/`.

**Task mapping.** The corpus `task` column equals the task directory name; all 851 tasks were found. Every Dockerfile does `COPY files/ /app/`, so `files/<rel>` is `/app/<rel>`. All 3,758 original files decode as UTF-8: the `.zip`/`.tar.gz` "archives" in this slice are text placeholders, so binary handling is untested here.

## Headline numbers

| metric | value |
|---|---|
| original env files | 3,758 |
| path recall (original paths present in E0) | **91.8%** (3,450) |
| E0 workspace entries | 4,141, of which 678 are `/app/.gitkeep` from the t-bench base image |
| spurious E0 paths (in neither the env nor the base image) | **13**; path precision excluding `.gitkeep` is 99.6% |
| recovered paths by completeness | full 1,506 (43.7%), partial 314 (9.1%), path_only 1,630 (47.2%) |
| `full` label precision (content byte-exact) | **99.8%** (1,503 / 1,506) |
| `full` entries confirmed by size or hash metadata | 1,111 of 1,506 (74%) |
| exact-content rate, among recovered paths | 43.6% |
| exact-content rate, among all original files | 40.0% |
| partial rate, among recovered paths | 9.1% |
| seed filter (≥5 files, ≥100 lines), final workspace | 72.4% of trajectories |
| seed filter, E0 only | 1.1% of trajectories |

The 314 partial files break down as follows.

**Consistent with the original (238):**
- prefixes from `head`;
- ranges from `sed -n`;
- truncated `cat` output (Terminus-2 caps observations at 10 kB).

**Inconsistent with the original (2):**
- one line made only of control characters, which tmux shows as nothing;
- one file with whitespace-only lines, which tmux shows as empty.

**Downgraded to `lossy` (74):**
- 65 differ from the original only in whitespace or wrapping. These were caught by size metadata (trailing spaces trimmed by tmux) or are 159-column wraps that no metadata could resolve.
- 7 are actually exact; the downgrade was too conservative, because an ambiguous wrap had no metadata.
- 2 differ in other ways.

Mean E0 size is 4.1 workspace files per trajectory, excluding `.gitkeep` (TU reports 2.9 for replayed terminal workspaces). 56% of E0 files are path-only or partial, which leaves room for the stage-2 completion agent.

## Where files are lost (recall)

| category | files | example |
|---|---|---|
| never listed or read by the agent | 286 | inherent |
| listed but never read → `path_only` | 1,630 | the agent ran `ls`/`find`, then a Python script read the files |
| excluded: a script that writes files names the file | 18 | task_0007 `/app/logs/server-02/server-info.txt`: `process_logs.py` both reads it and writes output elsewhere |
| excluded: inside a whole-directory extraction destination | 3 + 1 | task_0114 `/app/working/*.log`: `tar -x` into the same directory |

The script-mentions-file rule is right far more often than wrong: 463 agent-created files correctly excluded against 18 real inputs lost. Across all exclusion rules, 2,046 observed workspace paths were excluded, and only 22 of them were real original files.

## Where E0 is wrong (precision)

| category | count | example and cause |
|---|---|---|
| `full` but trailing spaces lost | 3 | task_0407 `corrupted.metrics.json`: tmux trims trailing spaces, and no `ls -l`/`wc -c` was run to catch it |
| spurious path, origin `uncertain` | 13 | task_0076 `/app/input_data/data1.txt`: the agent moved the original `input_data` zip away, then a shell loop (no file names in its text) created files under that path |
| `.gitkeep` | 678 | real file in the t-bench base image, not in `environment/files` |

Bugs found and fixed during evaluation, each covered by a unit test:
- GNU `ls` indents every name by one space when some name needs quoting.
- A wrapped row whose 160th character was a space shows as 159 columns, and its space-for-newline swap has the same byte size.
- A prompt landing exactly on a row boundary hides a missing trailing newline.
- `cat 'a!/x'` failed with bash history expansion ("event not found"), so nothing ran.
- `python3 --version` was treated as an opaque script.
- `a; b; c` is echoed once, so it must stay one statement.

## Throughput

| setup | throughput |
|---|---|
| 1 process, in-process | ~85 rows/s |
| CLI, 8 workers | 254 rows/s |

Both were measured on a shared VM while another workload kept the load average around 20 on 8 vCPUs, so treat them as lower bounds. Output is byte-identical across worker counts.

On the GPU server's 22 CPUs the estimate is ~1,000–1,900 rows/s, so the 140k-row corpus takes about 1.5–2.5 minutes. Memory is small: rows are streamed in batches of 256.

## Choices made

1. **Precision over recall in `materialize`.** By default it excludes:
   - `uncertain`-origin entries (17 of 30 real on the sample);
   - files outside `/app`. These stay in the record with `scope: external`; B.1 says they are "stored separately".

   It writes partial content as-is. Gapped files keep Terminus' `[... output limited ...]` marker line, and lossy files are written as observed. Path-only files are never written, only listed in the inventory that the completion agent receives.
2. **Low-confidence reads stay in.** These are reads after a script that might have changed the file; all 238 such `full` reads were exact on the sample.
3. **The last assistant turn of a row** has no observation. Its commands are assumed executed, which only affects `final_workspace`.
4. **Seed filter: both numbers are reported.**
   - Final workspace (`final_workspace.passes_seed_filter`): pre-existing plus agent-created files under `/app`, with lines counted only where content is known.
   - E0-only (`e0_stats`).

## Decisions (2026-11-24)

1. The seed filter uses the **final** workspace (TU §4.1: "the workspace state observed at its end").
2. `/app/.gitkeep` is stripped from E0 and from the final workspace. The numbers above were measured before this change; after it, the file_operations seed pass rate is 65.9%.
3. `uncertain`-origin files stay excluded from `materialize` by default. Choices 1–4 above are kept.
4. A second fidelity pass on other domains was run before the full corpus (below).

## Second pass: five more domains

Setup:
- 200 random rows per domain (seed 0), sampled on the GPU server.
- Original tasks are under `data/tasks/extracted/`. Medium task ids can exist in both shards with different content, so the eval uses the directory whose `instruction.md` appears in the first user message.
- All 1,000 rows matched exactly one directory; 345 of the 800 medium rows had a candidate in both shards.
- Every Dockerfile uses `COPY files/ /app/`.

Column meanings:
- **spurious**: wrong extra paths.
- **full byte-exact**: precision of `full` labels.
- **…up to whitespace**: the same comparison with trailing whitespace stripped and tabs expanded.

| slice | rows | orig files | path recall | spurious | full byte-exact | …up to whitespace | full verified: byte-exact | full unverified: byte-exact | seed pass (final) |
|---|---|---|---|---|---|---|---|---|---|
| file_operations (first pass) | 851 | 3,758 | 91.7% | 9 | 99.8% | 100% | 1,108/1,108 | 395/398 | 65.9% |
| easy/data_science | 200 | 243 | 100% | 0 | 98.5% | 100% | 67/67 | 0/1 | 72.0% |
| medium/scientific_computing | 200 | 218 | 99.1% | 0 | 100% | 100% | 162/162 | 18/18 | 58.5% |
| medium/system_administration | 200 | 395 | 89.6% | 2 | 91.7% | 100% | 119/119 | 24/37 | 65.5% |
| medium/software_engineering | 200 | 1,075 | 90.7% | 13 | 82.7% | 100% | 288/288 | 108/191 | 82.5% |
| medium/debugging | 200 | 1,154 | 94.4% | 11 | 84.9% | 100% | 139/139 | 18/46 | 89.0% |

The final version keeps tab-expanded files as `full` (see below). That is why the byte-exact rate is lower than in the earlier run for software engineering and data science.

Findings:
- **Byte-level misses are confined to unverified files.** All 110 misses are tmux whitespace loss in source and config files: indented blank lines, trailing spaces, and one Makefile tab. None of these files had a size or hash taken before the agent changed them.
  - Each `full` entry now carries `exact: verified | unverified`. "Verified" means a byte size or hash matched.
  - All 1,883 verified entries are byte-exact across the six slices.
  - Every E0 entry carries `whitespace_sensitive`. It is true when the name shows that tabs carry meaning (Makefile, GNUmakefile, `Makefile.*`, `*.mk`, `*.tsv`, `*.tab`, `.gitattributes`, `.gitmodules`).
  - It is also true when a size mismatch is consistent with tab→space expansion: the text is longer than the recorded size, and space runs ending on 8-column tab stops could absorb the difference.
  - Tab-expanded files stay `full` with `exact: unverified` and the flag `tabs_expanded_suspected`. Replay never tries to put the tabs back.
  - `materialize`'s inventory carries `exact` and `whitespace_sensitive`, so the completion agent can re-check those files.
  - Across the six slices, 20 files were flagged as tab-expanded (17 of them in software engineering), and 23 are `whitespace_sensitive` in total.
- **Binary-looking output never becomes `full`.** A unit test feeds `cat` NULs, U+FFFD replacement characters and escape or control bytes; the result is `path_only` with no content.
- **Row flag `instruction_paths_missing`.** It lists `/app` paths named in the task text that the trajectory showed as "No such file" before the agent's first change. Paths the agent later creates, or under which anything later appears, are not counted, because those are outputs.
  - On the six slices, 22 paths were flagged in 19 rows, and all 22 really were missing from the trial's container:
    - 2 are the debugging_task_0414 environment mismatch (present in the task's env but not in the container);
    - 20 are absent from the task's own environment, i.e. the instruction promises inputs the generator never created.
  - Seed selection can drop flagged rows.
- **Wrong extra paths are almost all `uncertain`** (excluded from `materialize` by default). The one exception was a `.so` built by `python3 setup.py build_ext`, which is now fixed.
- **Bugs fixed in this pass, each with a test:**
  - `python -m pytest` and `python -m cProfile` are now treated as writers.
  - Scripts that build or run other programs (`setup(`, `build_ext`, `subprocess`, `os.system`, `make`) are writers.
  - A complete listing of an ancestor directory now proves that subtrees missing from it are absent (`.pytest_cache`).
- **Environment-mismatched trials exist.** In debugging_task_0414, the container held a different task's files, and the instruction's files return "No such file". The eval skips such rows (1 of 1,000). Replay keeps them, because E0 reflects what the agent actually saw.
- **No binary originals.** No original environment file is binary in any domain: a scan of 150 tasks per domain across easy and medium (5,220 files) found none. Binaries in this corpus come only from the agent (`.o`, `.so`, archives it builds), and those are excluded from E0.

## Full-corpus run (GPU server, 22 CPUs)

The command:

```bash
python -m pipeline.replay.run_corpus --root data/corpus/synthetic_tasks/skill_based --out data/replay --workers 22
```

Results:
- 26 parquets and 139,841 rows processed in 35 s (about 4,000 rows/s), with 0 errors. The output is 2.0 GB.
- Outputs on the server: `data/replay/<subset>/<domain>.jsonl` and `data/replay/summary.json` (per-domain rows, errors, seed passes and mean E0/final sizes). The run resumes per domain.
- `mixed/file_operations` (851 rows) reproduces the sample's 65.9% seed pass rate exactly.

| subset | rows | seed pass | rate | rows with `instruction_paths_missing` | seed pass without them |
|---|---|---|---|---|---|
| easy | 44,809 | 16,647 | 37.2% | 358 | 16,622 |
| medium | 89,343 | 61,661 | 69.0% | 788 | 61,178 |
| mixed | 5,689 | 3,126 | 54.9% | 61 | 3,105 |
| **total** | **139,841** | **81,434** | **58.2%** | **1,207** | **80,905** |

This seed pass counts every file in the final workspace, including files whose path was seen but whose content never was. The pipeline's seed rule counts only files whose content was seen: 55,316 of 139,841 (39.6%) pass it (`data/sets/content_only_pass.tsv`, `docs/data_analysis.md` §1.1).

The final run used a throwaway env (`source gpu/env.sh && uv run --no-project --with pyarrow python -m pipeline.replay.run_corpus …`) rather than `.venv-train`. It took 35 s and wrote 2.1 GB.

A path-normalization fix was made after the first full run. `posixpath.normpath` keeps a leading `//`, so joining `find /` output onto `/` produced paths like `//app/x`; these were classed as external and also escaped the `/proc` and `/sys` ignore list. A shared `paths.norm()` now collapses them. On the samples:
- `//` paths fell from 120 to 0, and external E0 entries from 421 to 368 on the file_operations sample.
- Path recall is unchanged on all six slices. The 4 `//app/...` entries were duplicates of agent-created files that were already excluded, e.g. a `wget` download.
- The full-run seed pass went from 81,432 to 81,434.

The flag is concentrated in easy/dependency_management (315 rows) and medium/debugging (336 rows). In dependency_management the named paths are probably expected outputs that the agent never produced, but only 15 of its rows pass the seed filter anyway.

Extremes:
- Lowest pass rates: easy/dependency_management (0.3%), medium/dependency_management (5.9%) and mixed/scientific_computing (17.0%). Their workspaces are a requirements file plus a script or two.
- Highest: medium/debugging (90.5%) and medium/model_training (90.2%).
