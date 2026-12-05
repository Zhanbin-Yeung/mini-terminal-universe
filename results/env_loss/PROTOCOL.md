# Environment-loss cases: per-case attribution protocol (fixed before any verdict, 2026-12-04)

A lost case: the teacher's run in the ORIGINAL environment passes the official tests (when replayed), while the
commands the same teacher produced in the RECONSTRUCTED environment, given the same verbatim request, fail the
official tests when replayed in the original environment. 150 cases; one evidence bundle each in `bundles/<seed>.txt`.
The question for each case: what made the reconstructed-environment solution fail in the original environment, and
which reconstruction stage is responsible.

## Primary cause (exactly one)
- **A pre_created_dir**: the solution writes into, or relies on, a directory that exists at task start in the
  reconstructed environment but not in the original; the failure follows from the missing directory.
- **B pre_installed_dep**: the solution uses a package or command-line tool that is available in the reconstructed
  environment but not in the original; the failure follows from it being missing.
- **C extra_file**: the solution reads or runs a file that exists only in the reconstructed environment (other than
  a directory) and that the task does not ask the solver to create.
- **D content_mismatch**: a file exists in both environments but its content differs, and the failure follows from
  that (an edit that does not apply, different input data giving different outputs, different code behaviour).
- **E base_runtime**: the difference is in the base system, not in /app and not something the completion agent
  installed or created: interpreter or pip behaviour, a system tool the original lacks or has, permissions, paths.
- **F not_environment**: no environment difference explains the failure. The solution is wrong, incomplete or
  simply a different attempt (it would be expected to fail the official tests wherever it ran), or the official
  test is brittle on a detail unrelated to the environment.
- **G unclear**: the evidence does not settle it. Say what is missing.

## Stage responsible
`completion` (the completion agent created / installed / changed it), `replay` (it came from the deterministic
replay: an E0 dir, or a file restored with wrong or partial content), `base_image` (ubuntu:24.04 vs the original
image), `none` (cause F), `unclear`.

## For causes A and B also record
`source_agent_did_it_itself`: true / false / unclear. True when the original recorded trajectory shows the source
agent creating that directory or installing that package itself (bundle section 5, or the raw trajectory).

## Evidence
Every verdict cites the decisive lines: the official-test failure, the first divergent terminal line, and the
completion or replay fact that explains it. Open the raw files named in the bundle whenever the bundle is not
enough (it is a summary and can miss things). Do not guess from the task title.
A cascade counts by its root: if a missing module makes a script fail and the output file is then missing, the cause
is B, not a missing file.

## Output: one JSON object per case, one per line
{"seed": "...", "primary": "A|B|C|D|E|F|G", "secondary": null or a letter, "stage": "...",
 "source_agent_did_it_itself": true|false|"unclear"|null, "what": "the directory / package / file / difference, by name",
 "evidence": ["quote 1 (where)", "quote 2 (where)", "quote 3 (where)"], "confidence": "high|medium|low",
 "note": "one sentence, optional"}
