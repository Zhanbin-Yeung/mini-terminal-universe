# Stage 1: deterministic replay

Rebuilds the partial initial workspace E0 from a Terminus-2 trajectory (TU §3.1, Appendix B.1). Pure Python, no LLM calls, no containers. The only third-party dependency is `pyarrow`, used to read parquet.

The package reads trajectories only. `eval_fidelity.py` is the one module that opens original task directories. It is analysis code, and nothing in the package imports it; a unit test enforces this.

## Usage

```bash
python -m pipeline.replay.cli --input corpus.parquet --output e0.jsonl --workers 22
python -m pipeline.replay.run_corpus --root <corpus>/skill_based --out data/replay --workers 22   # whole corpus + summary.json
python -m pipeline.replay.eval_fidelity --records e0.jsonl --tasks <dir with <task>/environment/files> --out fidelity
python -m pytest pipeline/replay/tests -q
```

```python
from pipeline.replay import replay_row, materialize
rec = replay_row(row)                       # one parquet row -> one record
inventory = materialize(rec, "work/app", inventory_name="inventory.json")
```

`materialize` maps the workspace root (`/app`) to the target directory. It writes only files whose content was observed: full and partial files are written, path-only files are not. It returns an inventory of every selected E0 file, with its completeness and whether it was written, for the completion agent. When `inventory_name` is set, the inventory is written next to the directory, never inside it. Policy flags control what is selected: `include_external`, `include_uncertain` (default off), `include_low_confidence` and `write_partial`.

## How it works

1. **Turns** (`trajectory.py`). Each assistant message is parsed the way Harbor's Terminus-2 JSON parser does it: brace matching on the text after `</think>`, then Harbor's two auto-fixes. A turn whose next user message reports "parsing errors" never ran, so it is skipped.
2. **Shell** (`shell.py`). A small bash-subset parser handles quotes, `$'…'`, escapes, `$(…)`, comments, pipelines, `&&`/`||`/`;`, redirections, heredocs (`<<`, `<<-`, quoted or unquoted delimiters) and here-strings. A word that uses variables, command substitution, globs or brace expansion is flagged unresolvable, and the replay never guesses at it.
3. **Terminal** (`terminal.py`). The observation is a tmux capture of a 160-column pane.
   - Full-width rows are joined back into lines.
   - A prompt glued to output marks a missing trailing newline.
   - Each statement is aligned to its echoed `root@host:cwd# …` line. The output runs from that echo to the next prompt, and the prompt's cwd re-syncs directory tracking.
   - Wrap ambiguities keep a second reading:
     - a 159-column row: tmux trims the trailing space of a wrapped row;
     - a full-width row followed by a row that starts the same way;
     - a full-width row followed by a prompt.
4. **Reads** (`reads.py`).
   - Content comes from `cat`, `cat -n`, `nl`, `head`, `tail`, `sed -n 'a,bp'`, and `cat f | head`.
   - Several files at once: `head a b` is split on its `==>` headers. `cat a b` is peeled when the other files' contents are already known.
   - `echo` separators between reads are used to split the output.
   - Paths come from `ls` (any flags, GNU quoting, `-R`), `find` and `tree`.
   - Size, line and hash metadata come from `ls -l`, `wc`, `md5sum`/`sha*sum`, `stat` and `file`.
   - Absence comes from "No such file" errors and from complete directory listings.
5. **Replay** (`replay.py`). Files are tracked as nodes, so a rename keeps a file's identity.
   - **Transparent writes.** Content is known for heredocs, `echo`/`printf` redirects, `tee` and `cat known > f`. The ops `cp`, `mv`, `rm`, `mkdir` and `touch` are also replayed.
   - **Opaque operations.** These are `sed -i`, scripts, extraction, editors and unknown commands.
     - They never produce content.
     - They mark which paths they may have created:
       - extraction: the exact member list when a `tar -t`, `unzip -l` or verbose listing is visible, otherwise the whole destination directory;
       - scripts: global, refined by whether the script text mentions the file.
   - **Origin of a first-seen path.**
     - `pre`: nothing could have created it.
     - `created` (excluded from E0) when any of these holds:
       - it was absent earlier;
       - it is missing from an earlier complete listing;
       - it sits under an agent-made directory;
       - an extraction covers it.
     - `suspect` (excluded from E0): a script that writes files names it.
     - `uncertain`: a script ran earlier but does not name it.
6. **Finalize.** The earliest observation of each file, taken before the agent first changed it, becomes its E0 version.
   - A `full` read must agree with every size, line and hash fact seen before the agent's first change, or it is downgraded to `partial` with `partial_kind: lossy`.
   - Ambiguous wraps stay `full` only when that metadata selects exactly one reading.
   - A prefix whose byte size equals the file size is upgraded to `full`.

## Record schema (one JSON line per row)

| field | meaning |
|---|---|
| `trial_name`, `task`, `run_id`, `episode`, `model`, `agent` | copied from the row |
| `workspace_root` | starting cwd from the first prompt (`/app`) |
| `e0[]` | one entry per pre-existing file; fields below |
| `e0_dirs` | directories known to pre-exist |
| `excluded_observed[]` | observed paths judged agent-created (`origin` `created`/`suspect`, `reason`) |
| `changes[]` | agent operations in order: `create`, `overwrite`, `append`, `modify_unknown`, `delete`, `move`, `copy`, `mkdir`, `extract`, `touch`, `link`, with content when known |
| `final_workspace` | latest state under the workspace root: `files[]`, `n_files`, `n_lines` (counted over known contents), `passes_seed_filter` (≥5 files, ≥100 lines) |
| `e0_stats` | E0 counts: full, partial and path-only files, and lines |
| `stats`, `warning_counts`, `warnings[]` | parse diagnostics; at most 200 warnings are kept, each with turn and cmd index |
| `error` | exception text if the row failed, else null |

Fields of each `e0[]` entry:

- `path`, `scope` (`workspace` or `external`), `content`
- `completeness`: `full`, `partial` or `path_only`
- `exact` (only for `full` entries): `verified` when a byte size or hash taken before the agent's first change matches, otherwise `unverified`. Unverified text can differ from the original in trailing whitespace and tabs.
- `partial_kind`: `prefix`, `suffix`, `range`, `gapped` or `lossy`; plus `start_line`
- `origin` (`pre` or `uncertain`) and `origin_reason`
- `confidence`: `low` means the read came after an opaque command that may have changed the file
- `flags`, `meta` (size, lines, hashes), `verified_by`
- `provenance`: turn, cmd, command, method
- `first_change`

Turn numbering:

- `turn` is the 0-based assistant turn.
- `cmd` is the index in that turn's `commands` array.

## Known limitations

- **Never-read files.** A file the agent never listed or read cannot be recovered. On the sample, 286 of 3,758 original files (7.6%) were never observed.
- **Listed but not read.** These files stay `path_only`. They make up 1,630 of the 3,450 recovered paths, mostly files that the agent's scripts read.
- **Base-image files.** `/app/.gitkeep` from the t-bench base image is dropped (`BASE_IMAGE_NOISE` in `replay.py`).
- **What tmux loses.**
  - Trailing spaces, and lines made only of whitespace.
  - Tabs, which are rendered as spaces.
  - Control characters.
  - Size metadata catches most of these losses (they become `lossy`). Without metadata, the 3 trailing-space files in the sample stay `full` but wrong.
- **Natural lines of exactly 160 columns** look the same as wrapped rows. A guard catches the common record-per-line case, but without metadata a few may be joined wrongly.
- **Binary files.** Content of binary files, such as real zip or gzip archives, is never recovered. They stay `path_only`; `xxd` and `od` output is not decoded.
- **Unresolvable commands.**
  - Output inside loops and conditionals, background jobs and interactive programs (`vim`, `less`, a Python REPL) is not attributed to files.
  - Their writes become `modify_unknown`.
- **Origin heuristics.**
  - The script-mentions-file rule excluded 463 agent files correctly and 18 real inputs wrongly.
  - Whole-directory extraction coverage can exclude real files that sit in the destination directory.
- **Command echo not found.** Output is then unattributable, mostly for huge or binary output that scrolls the echo off-screen. This affected about 150 read commands in 851 trajectories.
- **Missing final observation.** The last turn of each row has no observation. Its commands are assumed to have run, which matters only for `final_workspace`.
