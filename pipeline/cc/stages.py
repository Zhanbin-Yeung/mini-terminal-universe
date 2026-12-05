"""The five model-driven stages of the pipeline, each one Claude Code run (pipeline/cc/executor.py) on a TU prompt
box sent verbatim as the user message (references/terminal-universe/prompts/tu_boxes/, extracted from the paper's PDF
by pipeline/cc/tu_boxes.py), placeholders filled. Nothing is appended to any prompt, except the verifier's query
(TU's box has no slot for it; see VERIFIER_QUERY_BLOCK). The boxes are read on first use.

Stage inputs:
  intent       (runs in the replayed workspace container, E0 in ubuntu:24.04) <TASK_DESCRIPTION> = the verbatim
               original request (instruction_r1v, pipeline.cc.evidence.extract_instruction);
               <CONVERSATION_TRACE>, <FILE_EVIDENCE> = our formats (pipeline/cc/evidence.py) without clipping of
               long fields, unless the prompt would exceed MAX_INTENT_PROMPT_CHARS (then the clipped trace).
  completion   <ORIGINAL_INSTRUCTION> = the verbatim original request; <DOCKER_LAYOUT_FILES> =
               pipeline.cc.workspace.layout_listing.
  judge        <TASK_INSTRUCTION> = the verbatim original request.
  single_ws    <WORKSPACE_FILE_INVENTORY> = pipeline.cc.evidence.inventory.
  verifier     the chosen Single-WS task.
Checks, as TU's contract: the judge label, Single-WS parse validity (5-candidate array, >= 40 chars, dedup), the
verifier contract (pipeline.suite_check.check_suite). Leak signals are recorded only.
Sealing: reads trajectories, replay records and reconstructed environments only.
"""
from __future__ import annotations

import difflib
import json
import random
import re
import tempfile
import zlib
from pathlib import Path

from pipeline.cc.evidence import REQUIRED, build_file_evidence, build_trace, extract_instruction, inventory
from pipeline.cc.executor import CCSandbox, cc_absent, parse_json_answer, run_cc
from pipeline.cc.workspace import (FETCH_RE, INSTALL_RE, PACKAGE_HOSTS, image_size, layout_listing, read_tar,
                                   source_agent_outputs)
from pipeline.replay.materialize import materialize
from pipeline.replay.trajectory import parse_action, turns
from pipeline.suite_check import check_suite

BOXES = Path(__file__).resolve().parents[2] / "references/terminal-universe/prompts/tu_boxes"
BOX_NAMES = ("intent", "completion", "judge", "single_ws", "verifier")


class _Boxes(dict):
    """The five TU prompt boxes, each read from BOXES on first use (never at import time)."""

    def __missing__(self, name: str) -> str:
        if name not in BOX_NAMES:
            raise KeyError(name)
        self[name] = (BOXES / f"{name}.txt").read_text()
        return self[name]


BOX = _Boxes()
MAX_INTENT_PROMPT_CHARS = 400_000  # ~120k tokens: leaves room in the 256k window (compaction at 176k)
# The one addition to a TU prompt: TU's verifier box names "the query" but prints no slot for it. Inserted after the
# ROLE & INSTRUCTION section, in the judge box's own RUNTIME INPUT form.
VERIFIER_QUERY_BLOCK = "RUNTIME INPUT\n<query>\n{query}\n</query>\n"


def fill(box: str, **slots) -> str:
    out = box
    for k, v in slots.items():
        assert k in out, k
        out = out.replace(k, v)
    return out


# ------------------------------------------------------------------------------------------------------ intent
def build_trace_full(conversations: list[dict]) -> str:
    """pipeline.cc.evidence.build_trace without its clipping (analysis/plan 600 chars, observations 1200 chars,
    whole trace 30k chars); format unchanged."""
    assistant_msgs = [m["content"] for m in conversations if m["role"] == "assistant"]
    blocks = []
    for t in turns(conversations):
        act = parse_action(assistant_msgs[t.turn]) if t.turn < len(assistant_msgs) else None
        lines = [f"[Turn {t.turn + 1}]"]
        if act:
            if act.get("analysis"):
                lines.append("Agent analysis: " + str(act["analysis"]))
            if act.get("plan"):
                lines.append("Agent plan: " + str(act["plan"]))
        if t.keystrokes:
            lines.append("Commands:\n" + "\n".join("$ " + k.rstrip("\n") for k in t.keystrokes))
        if not t.executed:
            lines.append("(not executed: parse error)")
        elif t.obs_text:
            lines.append("Observation:\n" + t.obs_text)
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def intent_prompt(conversations: list[dict], record: dict) -> tuple[str, dict]:
    instruction = extract_instruction(conversations[0]["content"])
    trace, ev = build_trace_full(conversations), build_file_evidence(record, max_chars=10 ** 9)
    meta = {"trace_clipped": False, "evidence_clipped": False}
    p = fill(BOX["intent"], **{"<TASK_DESCRIPTION>": instruction, "<CONVERSATION_TRACE>": trace, "<FILE_EVIDENCE>": ev})
    if len(p) > MAX_INTENT_PROMPT_CHARS:  # overflow only: fall back to the clipped fields
        trace, ev = build_trace(conversations), build_file_evidence(record)
        meta = {"trace_clipped": True, "evidence_clipped": True, "unclipped_chars": len(p)}
        p = fill(BOX["intent"], **{"<TASK_DESCRIPTION>": instruction, "<CONVERSATION_TRACE>": trace,
                                   "<FILE_EVIDENCE>": ev})
    meta["prompt_chars"] = len(p)
    return p, {"instruction_r1v": instruction, **meta}


def intent(conversations, record, key, out: Path) -> dict:
    prompt, meta = intent_prompt(conversations, record)
    # "inside the task container" (TU l.414): the replayed workspace E0 in ubuntu:24.04, exactly what completion
    # starts from; resources of the other read-only stages; network on, like every stage
    with tempfile.TemporaryDirectory() as tmp:
        materialize(record, f"{tmp}/app")
        with CCSandbox("ubuntu:24.04", "intent", cpus=1, memory="2g") as sb:
            sb.copy_in(f"{tmp}/app", "/app")
            res = run_cc(prompt, sb, f"rcc|{key}|intent", out / "intent_transcript.jsonl", json_reemit=True)
    obj, err = parse_json_answer(res.final_text)
    ok = (isinstance(obj, dict) and not [k for k in REQUIRED if k not in obj]
          and isinstance(obj.get("core_objective"), str) and obj["core_objective"].strip())
    rec = {"status": "ok" if ok else "unparsed", "instruction_r1": obj["core_objective"].strip() if ok else None,
           "instruction_r1v": meta.pop("instruction_r1v"), "intent": obj if ok else None, **meta,
           "stop_reason": res.stop_reason, "turns": res.turns, "tool_calls": res.tool_calls, "seconds": res.seconds,
           "compactions": res.compactions, "reemit": res.reemit}
    (out / "intent.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    return rec


# ------------------------------------------------------------------------------------------------------ completion
def completion(record: dict, instruction: str, key: str, out: Path, tag: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        inv = materialize(record, f"{tmp}/app")
        full_before = {}
        for it in inv:
            if it["completeness"] == "full" and it["written"]:
                p = Path(tmp) / "app" / it["path"][len("/app/"):]
                try:
                    full_before[it["path"]] = p.read_text()
                except (UnicodeDecodeError, OSError):
                    pass
        prompt = fill(BOX["completion"], **{"<ORIGINAL_INSTRUCTION>": instruction,
                                            "<DOCKER_LAYOUT_FILES>": layout_listing(inv, record.get("e0_dirs", []))})
        with CCSandbox("ubuntu:24.04", "comp", cpus=2, memory="4g", mount=False) as sb:
            sb.copy_in(f"{tmp}/app", "/app")
            sb.install_cc()
            res = run_cc(prompt, sb, f"rcc|{key}|comp", out / "transcript.jsonl")
            cc_left = sb.remove_cc()
            sb.exec("rm -rf /root/.cache/pip /var/lib/apt/lists/* 2>/dev/null; true", timeout=120)
            sb.export_tar("/app", str(out / "app.tar"))
            sb.commit(tag)
    installs = [c["args"]["command"] for c in res.commands
                if c["tool"] == "bash" and c["args"] and INSTALL_RE.search(c["args"].get("command") or "")]
    (out / "setup.sh").write_text("#!/bin/bash\n# install commands run by the completion agent, in order\n"
                                  + "\n".join(installs) + "\n")
    completed = read_tar(str(out / "app.tar"))
    collisions, sims = [], []
    for p, content in source_agent_outputs(record).items():
        if p in completed:
            collisions.append(p)
            if content and completed[p]:
                sims.append(round(difflib.SequenceMatcher(None, content, completed[p], autojunk=False).ratio(), 3))
    e0_paths = {it["path"] for it in inv}
    web = [m.group(3)[:200] for c in res.commands if c["tool"] == "bash"
           for m in FETCH_RE.finditer((c.get("args") or {}).get("command") or "")
           if not any(h in m.group(3) for h in PACKAGE_HOSTS)]
    rec = {
        "image": tag, "image_bytes": image_size(tag), "stop_reason": res.stop_reason, "turns": res.turns,
        "tool_calls": res.tool_calls, "seconds": res.seconds, "compactions": res.compactions,
        "final": res.final_text[-3000:], "n_files_e0": len(e0_paths), "n_files_completed": len(completed),
        "n_new_files": len(set(completed) - e0_paths), "installs": len(installs),
        # leak diagnostics, recorded only (no filter)
        "created_path_collisions": collisions, "max_similarity": max(sims) if sims else None,
        "modified_full_files": sorted(p for p, c in full_before.items() if completed.get(p, None) != c),
        "web_fetches": web,
        "cc_leftover_in_container": cc_left, "cc_absent_in_image": cc_absent(tag),
        "cc_paths_in_app_tar": sorted(p for p in completed if re.search(r"/\.claude|CLAUDE\.md", p)),
    }
    (out / "completion.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    return rec


# ------------------------------------------------------------------------------------------------------ judge
def judge(image: str, instruction: str, key: str, out: Path) -> dict:
    prompt = fill(BOX["judge"], **{"<TASK_INSTRUCTION>": instruction})
    with CCSandbox(image, "judge", cpus=1, memory="2g") as sb:
        res = run_cc(prompt, sb, f"rcc|{key}|judge", out / "judge_transcript.jsonl")
    v, _ = parse_json_answer(res.final_text)
    if not isinstance(v, dict) or v.get("label") not in ("sufficient", "insufficient"):
        v = None
    rec = {"label": v["label"] if v else "unparsed", "verdict": v, "stop_reason": res.stop_reason,
           "turns": res.turns, "tool_calls": res.tool_calls, "seconds": res.seconds, "compactions": res.compactions}
    (out / "judge.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    return rec


# ------------------------------------------------------------------------------------------------------ Single-WS
TASK_KEYS = ("task", "description", "query", "prompt")


def parse_tasks(text: str) -> tuple[list[str], bool]:
    """The candidate parser (first JSON array; strings or {"task": ...}; >= 40 chars; dedup), tolerant of a repeated
    key inside one object. Returns (valid candidates, repeated-key format seen)."""
    dec = json.JSONDecoder(object_pairs_hook=lambda pairs: {"__pairs__": pairs})
    t, arr = text.strip(), None
    for i, ch in enumerate(t):
        if ch == "[":
            try:
                x, _ = dec.raw_decode(t[i:])
            except json.JSONDecodeError:
                continue
            if isinstance(x, list) and x:
                arr = x
                break
    if arr is None:
        return [], False
    out, seen, dup = [], set(), False
    for x in arr:
        vals = []
        if isinstance(x, dict):
            for k in TASK_KEYS:
                v = [val for kk, val in x["__pairs__"] if kk == k and isinstance(val, str)]
                if v:
                    dup, vals = dup or len(v) > 1, v
                    break
        elif isinstance(x, str):
            vals = [x]
        for v in vals:
            norm = " ".join(v.lower().split())
            if len(v.strip()) >= 40 and norm not in seen:
                seen.add(norm)
                out.append(v.strip())
    return out, dup


def single_ws(image: str, key: str, out: Path) -> dict:
    with CCSandbox(image, "sws", cpus=1, memory="2g") as sb:
        prompt = fill(BOX["single_ws"], **{"<WORKSPACE_FILE_INVENTORY>": inventory(sb)})
        res = run_cc(prompt, sb, f"rcc|{key}|sws", out / "sws_transcript.jsonl")
    (out / "single_ws_raw.txt").write_text(res.final_text)
    cands, dup = parse_tasks(res.final_text)
    chosen = random.Random(zlib.crc32(key.encode())).choice(cands) if cands else None  # seeded by the key
    rec = {"n_candidates": len(cands), "candidates": cands, "chosen": chosen, "dup_key_format": dup,
           "stop_reason": res.stop_reason, "turns": res.turns, "tool_calls": res.tool_calls, "seconds": res.seconds,
           "compactions": res.compactions}
    (out / "single_ws.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    return rec


# ------------------------------------------------------------------------------------------------------ verifier
def verifier_prompt(query: str) -> str:
    box = BOX["verifier"]
    i = box.index("HOW TO WORK\n")
    return box[:i] + VERIFIER_QUERY_BLOCK.format(query=query.strip()) + box[i:]


def verifier(image: str, query: str, key: str, out: Path, stage: str = "verif") -> dict:
    """`stage` names the container and the proxy tag (rcc|<key>|<stage>); the verifier-accuracy study passes "vacc"."""
    with CCSandbox(image, stage, cpus=1, memory="2g") as sb:
        res = run_cc(verifier_prompt(query), sb, f"rcc|{key}|{stage}", out / "verifier_transcript.jsonl",
                     json_reemit=True)
    rec = {"stop_reason": res.stop_reason, "turns": res.turns, "tool_calls": res.tool_calls, "seconds": res.seconds,
           "compactions": res.compactions, "reemit": res.reemit}
    rep, _ = parse_json_answer(res.final_text)
    if not isinstance(rep, dict) or rep.get("status") != "ok":
        rec.update(status="rejected" if isinstance(rep, dict) else "unparsed", report=rep)
    else:
        src = (rep.get("files") or {}).get("test_outputs.py", "") or ""
        chk = check_suite(image, src, rep.get("red_tests") or [])
        rec.update(status="ok" if chk["ok"] else "failed_check", check=chk,
                   report={k: v for k, v in rep.items() if k != "files"})
        (out / "test_outputs.py").write_text(src)
    (out / "verifier.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    return rec
