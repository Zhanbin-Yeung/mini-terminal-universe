"""Unit tests for stage-1 replay. Run: python -m pytest pipeline/replay/tests -q"""
from __future__ import annotations

import json
import pathlib

from pipeline.replay import materialize, replay_conversation
from pipeline.replay.shell import parse
from pipeline.replay.terminal import Prompt, align, logical_lines

HOST = "box"
SYSTEM = "Task Description:\nDo things.\n\nCurrent terminal state:\nCurrent Terminal Screen:\nroot@box:/app#\n"
W = 160


def action(*keystrokes: str) -> dict:
    body = {"analysis": "a", "plan": "p", "commands": [{"keystrokes": k, "duration": 0.1} for k in keystrokes],
            "task_complete": False}
    return {"role": "assistant", "content": "<think>\nhmm\n</think>\n\n" + json.dumps(body)}


def screen(*pairs: tuple[str, str], cwd: str = "/app", end_cwd: str | None = None) -> dict:
    """pairs of (echoed command line, raw output rows including their newlines)."""
    text = "New Terminal Output:\n"
    for cmd, out in pairs:
        c = cwd
        if isinstance(cmd, tuple):
            c, cmd = cmd
        text += f"root@{HOST}:{c}# {cmd}\n{out}"
    text += f"root@{HOST}:{end_cwd or cwd}#"
    return {"role": "user", "content": text}


def run(*msgs: dict) -> dict:
    return replay_conversation([{"role": "user", "content": SYSTEM}, *msgs])


def e0(rec: dict) -> dict:
    return {e["path"]: e for e in rec["e0"]}


# ----------------------------------------------------------------- heredocs
def test_quoted_heredoc_delimiters_write_exact_content_and_stay_out_of_e0():
    ks = ("cat > a.py << 'EOF'\nprint('$HOME')\nEOF\n",
          'cat > b.txt <<"END_OF_FILE"\nx = $y\nEND_OF_FILE\n',
          "cat <<-EOF > c.txt\n\tindented\n\tEOF\n",
          "cat > d.sh << EOF\necho $HOME\nEOF\n")
    rec = run(action(*ks), screen(("cat > a.py << 'EOF'", "> print('$HOME')\n> EOF\n")))
    changes = {c["path"]: c for c in rec["changes"]}
    assert changes["/app/a.py"]["content"] == "print('$HOME')\n"
    assert changes["/app/b.txt"]["content"] == "x = $y\n"
    assert changes["/app/c.txt"]["content"] == "indented\n"
    assert changes["/app/d.sh"]["content_known"] is False  # unquoted: $HOME expands
    assert not any(p.startswith("/app/") and not p.endswith(".gitkeep") for p in e0(rec))


def test_heredoc_parser_handles_delimiter_quoting_variants():
    for src, delim, quoted in (("cat << 'X'\nbody\nX\n", "X", True), ('cat << "X"\nb\nX\n', "X", True),
                               ("cat << \\X\nb\nX\n", "X", True), ("cat <<X\nb\nX\n", "X", False)):
        st = parse(src)[0]
        hd = st.items[0][1].commands[0].stdin_heredoc()
        assert (hd.delim, hd.quoted) == (delim, quoted)
        assert hd.body.endswith("\n")


def test_unterminated_heredoc_is_flagged():
    rec = run(action("cat > f.txt << 'EOF'\nline\n"), screen())
    assert rec["warning_counts"].get("unterminated_quote_or_heredoc") == 1


# ------------------------------------------------------------- terminal wraps
def test_wrapped_line_is_rejoined_and_size_confirms_it():
    line = "".join(chr(97 + i % 26) for i in range(200))
    out = line[:W] + "\n" + line[W:] + "\n"
    rec = run(action("ls -l data.txt\n", "cat data.txt\n"),
              screen(("ls -l data.txt", "-rw-r--r-- 1 root root 201 Dec 30 04:02 data.txt\n"), ("cat data.txt", out)))
    ent = e0(rec)["/app/data.txt"]
    assert ent["content"] == line + "\n" and ent["completeness"] == "full"
    assert "size" in ent["verified_by"]


def test_full_width_record_followed_by_similar_record_resolved_by_size():
    rec1, rec2 = '{"id": 1, "v": "' + "a" * (W - 18) + '"}', '{"id": 2, "v": "b"}'
    assert len(rec1) == W
    out = rec1 + "\n" + rec2 + "\n"
    for size, expect in ((len(out), rec1 + "\n" + rec2 + "\n"), (len(out) - 1, rec1 + rec2 + "\n")):
        rec = run(action("ls -l r.jsonl\n", "cat r.jsonl\n"),
                  screen(("ls -l r.jsonl", f"-rw-r--r-- 1 root root {size} Dec 30 04:02 r.jsonl\n"), ("cat r.jsonl", out)))
        ent = e0(rec)["/app/r.jsonl"]
        assert ent["completeness"] == "full" and ent["content"] == expect


def test_row_trimmed_by_tmux_is_ambiguous_without_metadata():
    # a wrapped row whose 160th char was a space shows up as 159 columns
    first = "a" * (W - 1)
    rec = run(action("cat note.txt\n"), screen(("cat note.txt", first + "\n" + "tail\n")))
    ent = e0(rec)["/app/note.txt"]
    assert ent["completeness"] == "partial" and ent["partial_kind"] == "lossy"
    assert ent["content"] == first + " tail\n"


def test_logical_lines_split_prompt_glued_to_output():
    p = Prompt("root", HOST)
    lines = logical_lines("abc" + "root@box:/app# ls\nx\nroot@box:/app#", p)
    assert [l.text for l in lines] == ["abc", "root@box:/app# ls", "x", "root@box:/app#"]
    segs = align(lines, ["ls"])
    assert segs[0].as_text() == "x\n" and segs[0].closed


def test_missing_trailing_newline_is_kept():
    rec = run(action("cat f.txt\n"), {"role": "user", "content":
              "New Terminal Output:\nroot@box:/app# cat f.txt\nhello\nworldroot@box:/app#"})
    assert e0(rec)["/app/f.txt"]["content"] == "hello\nworld"
    assert e0(rec)["/app/f.txt"]["completeness"] == "full"


# ---------------------------------------------------------------- truncation
def test_interior_truncation_marks_partial():
    out = "a\n" * 3 + "[... output limited to 10000 bytes; 500 interior bytes omitted ...]\n" + "z\n"
    rec = run(action("cat big.log\n"), screen(("cat big.log", out)))
    ent = e0(rec)["/app/big.log"]
    assert ent["completeness"] == "partial" and ent["partial_kind"] == "gapped"


def test_output_without_closing_prompt_is_partial():
    rec = run(action("cat slow.log\n"), {"role": "user", "content":
              "New Terminal Output:\nroot@box:/app# cat slow.log\nline1\nline2\n"})
    ent = e0(rec)["/app/slow.log"]
    assert ent["completeness"] == "partial" and "output_not_closed" in ent["flags"]


def test_head_window_larger_than_file_is_full_and_equal_window_is_partial():
    rec = run(action("head -n 5 a.txt\n", "head -3 b.txt\n"),
              screen(("head -n 5 a.txt", "1\n2\n"), ("head -3 b.txt", "1\n2\n3\n")))
    assert e0(rec)["/app/a.txt"]["completeness"] == "full"
    b = e0(rec)["/app/b.txt"]
    assert b["completeness"] == "partial" and b["partial_kind"] == "prefix"


def test_prefix_upgraded_when_size_matches():
    rec = run(action("ls -la\n", "head -n 2 c.txt\n"),
              screen(("ls -la", "total 4\n-rw-r--r-- 1 root root 4 Dec 30 04:02 c.txt\n"),
                     ("head -n 2 c.txt", "1\n2\n")))
    c = e0(rec)["/app/c.txt"]
    assert c["completeness"] == "full" and "prefix_is_whole_file" in c["flags"]


def test_trailing_whitespace_loss_detected_by_size():
    rec = run(action("ls -l t.txt\n", "cat t.txt\n"),
              screen(("ls -l t.txt", "-rw-r--r-- 1 root root 5 Dec 30 04:02 t.txt\n"), ("cat t.txt", "ab\n")))
    t = e0(rec)["/app/t.txt"]
    assert t["completeness"] == "partial" and t["partial_kind"] == "lossy"


# ----------------------------------------------------------------- multi-cat
def test_multi_file_cat_gives_paths_only():
    rec = run(action("cat a.txt b.txt\n"), screen(("cat a.txt b.txt", "A\nB\n")))
    assert e0(rec)["/app/a.txt"]["completeness"] == "path_only"
    assert e0(rec)["/app/b.txt"]["completeness"] == "path_only"


def test_multi_file_cat_peels_known_file():
    rec = run(action("cat a.txt\n"), screen(("cat a.txt", "A1\nA2\n")),
              action("cat a.txt b.txt\n"), screen(("cat a.txt b.txt", "A1\nA2\nB1\n")))
    b = e0(rec)["/app/b.txt"]
    assert b["content"] == "B1\n" and b["completeness"] == "full"


def test_multi_file_head_splits_on_headers():
    out = "==> x.txt <==\n1\n2\n\n==> y.txt <==\nq\n"
    rec = run(action("head x.txt y.txt\n"), screen(("head x.txt y.txt", out)))
    assert e0(rec)["/app/x.txt"]["content"] == "1\n2\n"
    assert e0(rec)["/app/y.txt"]["content"] == "q\n"
    assert e0(rec)["/app/x.txt"]["completeness"] == "full"


def test_echo_separators_split_output_between_files():
    ks = "echo '--- a'; cat a.txt; echo '--- b'; cat b.txt\n"
    rec = run(action(ks), screen((ks.strip(), "--- a\nAAA\n--- b\nBBB\n")))
    assert e0(rec)["/app/a.txt"]["content"] == "AAA\n"
    assert e0(rec)["/app/b.txt"]["content"] == "BBB\n"


# ------------------------------------------------------------ paths and cwd
def test_relative_paths_after_cd():
    rec = run(action("cd data\n", "cat input.csv\n", "cd ..\n", "cat top.txt\n"),
              screen(("cd data", ""), (("/app/data", "cat input.csv"), "a,b\n"), (("/app/data", "cd .."), ""),
                     ("cat top.txt", "t\n")))
    assert e0(rec)["/app/data/input.csv"]["content"] == "a,b\n"
    assert e0(rec)["/app/top.txt"]["content"] == "t\n"


def test_cd_chain_in_one_statement():
    rec = run(action("cd /app/logs && cat x.log\n"), screen(("cd /app/logs && cat x.log", "L\n"), end_cwd="/app/logs"))
    assert e0(rec)["/app/logs/x.log"]["content"] == "L\n"


def test_prompt_cwd_resyncs_unknown_cd():
    rec = run(action('cd "$DIR"\n', "cat f\n"),
              screen(('cd "$DIR"', ""), (("/srv", "cat f"), "F\n"), end_cwd="/srv"))
    assert e0(rec)["/srv/f"]["content"] == "F\n"
    assert e0(rec)["/srv/f"]["scope"] == "external"


# -------------------------------------------------------- agent modifications
def test_earliest_version_kept_and_changes_recorded():
    rec = run(action("cat cfg.ini\n", "echo 'x=2' > cfg.ini\n", "cat cfg.ini\n"),
              screen(("cat cfg.ini", "x=1\n"), ("echo 'x=2' > cfg.ini", ""), ("cat cfg.ini", "x=2\n")))
    assert e0(rec)["/app/cfg.ini"]["content"] == "x=1\n"
    ov = [c for c in rec["changes"] if c["path"] == "/app/cfg.ini"]
    assert ov[0]["op"] == "overwrite" and ov[0]["content"] == "x=2\n"


def test_sed_inplace_marks_unknown_but_keeps_e0():
    rec = run(action("cat a.conf\n", "sed -i 's/a/b/' a.conf\n", "cat a.conf\n"),
              screen(("cat a.conf", "a\n"), ("sed -i 's/a/b/' a.conf", ""), ("cat a.conf", "b\n")))
    assert e0(rec)["/app/a.conf"]["content"] == "a\n"
    assert any(c["op"] == "modify_unknown" for c in rec["changes"])


def test_append_lets_later_read_recover_original():
    rec = run(action("echo extra >> log.txt\n", "cat log.txt\n"),
              screen(("echo extra >> log.txt", ""), ("cat log.txt", "orig\nextra\n")))
    ent = e0(rec)["/app/log.txt"]
    assert ent["content"] == "orig\n" and "derived_from_append" in ent["flags"]


def test_move_then_read_reaches_original_path():
    rec = run(action("ls\n", "mv a.txt b.txt\n", "cat b.txt\n"),
              screen(("ls", "a.txt\n"), ("mv a.txt b.txt", ""), ("cat b.txt", "AA\n")))
    assert e0(rec)["/app/a.txt"]["content"] == "AA\n"
    assert "/app/b.txt" not in e0(rec)


def test_files_created_by_script_are_excluded_or_flagged():
    script = "cat > gen.py << 'EOF'\nopen('out.json', 'w').write('{}')\nEOF\n"
    rec = run(action("ls\n", script, "python3 gen.py\n", "cat out.json\n", "cat input.txt\n"),
              screen(("ls", "input.txt\n"), ("cat > gen.py << 'EOF'", "> open('out.json', 'w').write('{}')\n> EOF\n"),
                     ("python3 gen.py", ""), ("cat out.json", "{}root@box:/app# cat input.txt\nI\n")))
    paths = e0(rec)
    assert "/app/out.json" not in paths
    assert paths["/app/input.txt"]["content"] == "I\n"
    assert any(x["path"] == "/app/out.json" for x in rec["excluded_observed"])


def test_extraction_destination_is_agent_created():
    rec = run(action("unzip -q a.zip -d out\n", "cat out/x.txt\n"),
              screen(("unzip -q a.zip -d out", ""), ("cat out/x.txt", "X\n")))
    assert "/app/out/x.txt" not in e0(rec)


def test_listing_proves_absence():
    rec = run(action("ls -la\n", "python3 -c 'print(1)'\n", "cat new.txt\n"),
              screen(("ls -la", "total 0\n-rw-r--r-- 1 root root 3 Dec 30 04:02 a\n"), ("python3 -c 'print(1)'", "1\n"),
                     ("cat new.txt", "n\n")))
    assert "/app/new.txt" not in e0(rec)
    assert e0(rec)["/app/a"]["completeness"] == "path_only"


# ------------------------------------------------------------- misc parsing
def test_ls_quoted_names_and_spaces():
    out = ("total 8\n-rw-r--r-- 1 root root 3 Dec 30 04:02  a.txt\n"
           "-rw-r--r-- 1 root root 0 Dec 30 04:02 'with space.txt'\n")
    rec = run(action("ls -la\n"), screen(("ls -la", out)))
    paths = e0(rec)
    assert "/app/a.txt" in paths and "/app/with space.txt" in paths
    assert paths["/app/with space.txt"]["content"] == ""  # size 0 => empty file


def test_history_expansion_failure_means_not_run():
    rec = run(action("cat a!/x\n"), screen(("cat a!/x", "bash: !/x: event not found\n")))
    assert "/app/a!/x" not in e0(rec)


def test_parse_error_turn_is_skipped():
    bad = {"role": "assistant", "content": "<think>x</think>not json"}
    rec = run(bad, {"role": "user", "content": "Previous response had parsing errors:\nERROR: No valid JSON"})
    assert rec["stats"]["turns_skipped"] == 1


def test_nl_numbering_is_stripped():
    out = "     1  def f():\n     2      return 1\n"
    rec = run(action("cat -n m.py\n"), screen(("cat -n m.py", out)))
    assert e0(rec)["/app/m.py"]["content"] == "def f():\n    return 1\n"


# ---------------------------------------------------------------- materialize
def test_materialize_writes_only_observed_content(tmp_path):
    rec = run(action("ls\n", "cat a.txt\n", "head -n 1 big.txt\n"),
              screen(("ls", "a.txt  big.txt  sub\n"), ("cat a.txt", "A\n"), ("head -n 1 big.txt", "first\n")))
    inv = materialize(rec, str(tmp_path / "ws"), inventory_name="inventory.json")
    assert (tmp_path / "ws" / "a.txt").read_text() == "A\n"
    assert (tmp_path / "ws" / "big.txt").read_text() == "first\n"
    assert not (tmp_path / "ws" / "sub").exists() or (tmp_path / "ws" / "sub").is_dir()
    by = {i["path"]: i for i in inv}
    assert by["/app/big.txt"]["completeness"] == "partial" and by["/app/big.txt"]["written"]
    assert json.loads((tmp_path / "inventory.json").read_text())


# -------------------------------------------------------------------- sealing
def test_replay_package_never_touches_original_task_dirs():
    pkg = pathlib.Path(__file__).resolve().parents[1]
    for f in pkg.glob("*.py"):
        if f.name == "eval_fidelity.py":
            continue
        src = f.read_text()
        assert "eval_fidelity" not in src, f.name
        assert "environment/files" not in src and "tasks_mixed" not in src, f.name
        if f.name not in ("materialize.py", "cli.py", "run_corpus.py", "rows_table.py"):  # own outputs only
            assert "open(" not in src, f.name


def test_base_image_gitkeep_is_dropped():
    rec = run(action("ls -la\n"), screen(("ls -la", "total 0\n-rw-r--r-- 1 root root 0 Dec 28 21:53 .gitkeep\n"
                                                   "-rw-r--r-- 1 root root 2 Dec 30 04:02 a\n")))
    assert "/app/.gitkeep" not in e0(rec) and "/app/a" in e0(rec)
    assert all(f["path"] != "/app/.gitkeep" for f in rec["final_workspace"]["files"])


def test_python_m_pytest_counts_as_writer():
    rec = run(action("ls -la\n", "python3 -m pytest -q\n", "ls -la .pytest_cache\n"),
              screen(("ls -la", "total 0\n-rw-r--r-- 1 root root 3 Dec 30 04:02 t.py\n"), ("python3 -m pytest -q", "1 passed\n"),
                     ("ls -la .pytest_cache", "total 0\n-rw-r--r-- 1 root root 191 Dec 30 04:02 CACHEDIR.TAG\n")))
    assert "/app/.pytest_cache/CACHEDIR.TAG" not in e0(rec)  # missing from the first listing => agent-made


def test_exact_field_marks_unverified_full_reads():
    rec = run(action("ls -l a.txt\n", "cat a.txt\n", "cat Makefile\n"),
              screen(("ls -l a.txt", "-rw-r--r-- 1 root root 2 Dec 30 04:02 a.txt\n"), ("cat a.txt", "A\n"),
                     ("cat Makefile", "all:\n        cc x.c\n")))
    assert e0(rec)["/app/a.txt"]["exact"] == "verified"
    mk = e0(rec)["/app/Makefile"]
    assert mk["exact"] == "unverified" and "tabs_may_be_lost" in mk["flags"] and mk["whitespace_sensitive"]
    assert not e0(rec)["/app/a.txt"]["whitespace_sensitive"]


def test_size_mismatch_from_tab_expansion_stays_full_but_flagged(tmp_path):
    shown = "key     value\nx       1\n"  # originally "key\tvalue\nx\t1\n" = 14 bytes
    rec = run(action("ls -l data.cfg\n", "cat data.cfg\n"),
              screen(("ls -l data.cfg", "-rw-r--r-- 1 root root 14 Dec 30 04:02 data.cfg\n"), ("cat data.cfg", shown)))
    ent = e0(rec)["/app/data.cfg"]
    assert ent["completeness"] == "full" and ent["exact"] == "unverified"
    assert ent["whitespace_sensitive"] and "tabs_expanded_suspected" in ent["flags"]
    inv = {i["path"]: i for i in materialize(rec, str(tmp_path / "ws"))}
    assert inv["/app/data.cfg"]["whitespace_sensitive"] is True


def test_binary_looking_cat_never_becomes_full():
    for garbage in ("PK\x03\x04\x00\x00junk\n", "\ufffd\ufffdELF\ufffd\n\ufffd\x01\x02\n", "ok line\n\x7f\x1b[0m\x08\n"):
        rec = run(action("cat blob.bin\n"), screen(("cat blob.bin", garbage)))
        ent = e0(rec)["/app/blob.bin"]
        assert ent["completeness"] != "full" and ent["content"] is None


def test_instruction_paths_missing_flag():
    sysmsg = SYSTEM.replace("Do things.", "Fix /app/process_files.py and read /app/data/input.json.")
    rec = replay_conversation([{"role": "user", "content": sysmsg}, action("cat /app/process_files.py\n", "touch /app/data/input.json\n"),
                               screen(("cat /app/process_files.py", "cat: /app/process_files.py: No such file or directory\n"),
                                      ("touch /app/data/input.json", ""))])
    assert rec["instruction_paths"] == ["/app/process_files.py", "/app/data/input.json"]
    assert rec["instruction_paths_missing"] == ["/app/process_files.py"]


# ------------------------------------------------------------ path normalization
def test_find_from_root_has_no_double_slash():
    rec = run(action('find / -type f -name "*.zip"\n'),
              screen(('find / -type f -name "*.zip"', "/app/evidence.zip\n/sys/module/x/.data\n")))
    paths = e0(rec)
    assert "/app/evidence.zip" in paths and paths["/app/evidence.zip"]["scope"] == "workspace"
    assert not any(p.startswith("//") for p in paths)
    assert not any(p.startswith("/sys") for p in paths)  # pseudo-filesystems stay ignored


def test_find_dot_trailing_slash_and_absolute_agree():
    for cmd, out in (("find . -type f", "./data/a.csv\n"), ("find /app/ -type f", "/app/data/a.csv\n"),
                     ("find /app -type f", "/app/data/a.csv\n"), ("find data/ -type f", "data/a.csv\n"),
                     ("find //app -type f", "//app/data/a.csv\n")):
        rec = run(action(cmd + "\n"), screen((cmd, out)))
        assert list(e0(rec)) == ["/app/data/a.csv"], cmd


def test_repeated_slashes_in_typed_paths_collapse():
    rec = run(action("cat //app//data///a.txt\n", "ls -la /\n"),
              screen(("cat //app//data///a.txt", "A\n"),
                     ("ls -la /", "total 0\ndrwxr-xr-x 1 root root 4 Dec 30 04:02 app\n-rw-r--r-- 1 root root 2 Dec 30 04:02 top.txt\n")))
    paths = e0(rec)
    assert paths["/app/data/a.txt"]["content"] == "A\n"
    assert "/top.txt" in paths and not any(p.startswith("//") for p in paths)


def test_harbor_infrastructure_paths_are_ignored():
    out = "/logs/agent/episode-0/prompt.txt\n/staging/server.py\n/tests/test_outputs.py\n/solution/solve.sh\n/app/in.csv\n"
    rec = run(action("find / -type f\n"), screen(("find / -type f", out)))
    assert list(e0(rec)) == ["/app/in.csv"]
