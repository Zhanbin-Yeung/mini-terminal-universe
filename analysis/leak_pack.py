"""Review packs for the leak hand review (one markdown file per seed with candidates other than web fetches).

    nice -n 19 python3 -I analysis/leak_pack.py      # runs/analysis/leak_v2/pack/<seed>.md, pack_index.json

Each pack holds both requests in full (original request = instruction_r1v, core_objective = instruction_r1), and per
candidate from analysis/leak_scan.py: why it is a candidate, its size, its content from app.tar (first 4,000
chars), for a modified E0 file the unified diff against the replayed E0 content, and for a collision the source
agent's own final content where the trajectory showed it. Sealed side only, like the scan.
"""
from __future__ import annotations

import difflib
import json
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.leak_scan import RC, OUT, records  # noqa: E402
from pipeline.cc.workspace import source_agent_outputs  # noqa: E402
from pipeline.replay.materialize import materialize  # noqa: E402

LIM = 4000


def read_member(t: tarfile.TarFile, path: str):
    rel = path.removeprefix("/app/")
    for m in t.getmembers():
        if m.isfile() and m.name.lstrip("./").removeprefix("app/") == rel:
            b = t.extractfile(m).read(2_000_000)
            return None if b"\0" in b[:4096] else b.decode("utf-8", "replace")
    return "<absent from app.tar>"


def main():
    C = json.loads((OUT / "candidates.json").read_text())
    by = {}
    for c in C:
        if c["why"] and set(c["why"]) != {"fetch"}:
            by.setdefault(c["seed"], []).append(c)
    recs = records(set(by))
    (OUT / "pack").mkdir(exist_ok=True)
    index = {}
    for k, cs in sorted(by.items()):
        it = json.loads((RC / "seeds" / k / "intent.json").read_text())
        src = source_agent_outputs(recs[k])
        with tempfile.TemporaryDirectory() as tmp:
            materialize(recs[k], f"{tmp}/app")
            e0 = {}
            for c in cs:
                if "modified" in c["why"]:
                    p = Path(tmp) / "app" / c["path"].removeprefix("/app/")
                    e0[c["path"]] = p.read_text(errors="replace") if p.is_file() else ""
        L = [f"# {k}", "", "## Original request (instruction_r1v)", "", "```", it.get("instruction_r1v") or "", "```", "",
             "## Recovered core_objective (instruction_r1)", "", "```", it.get("instruction_r1") or "<none: intent timeout>",
             "```", ""]
        with tarfile.open(RC / "seeds" / k / "app.tar") as t:
            for i, c in enumerate(cs, 1):
                L += [f"## Candidate {i}: `{c['path']}`", "",
                      f"why: {', '.join(c['why'])}; size: {c['size']}; new file (not in E0): {c['new']}; "
                      f"mentioned in: {', '.join(c.get('mentioned_in', [])) or '-'}", ""]
                for x in c.get("ctx", [])[:4]:
                    L.append(f"- mention in {x['req']} [{x['section']}]: {x['line']}")
                txt = read_member(t, c["path"])
                if "modified" in c["why"] and txt is not None and c["path"] in e0:
                    d = "".join(difflib.unified_diff(e0[c["path"]].splitlines(True), txt.splitlines(True),
                                                     "E0", "completed", n=2))
                    L += ["", "Diff E0 → completed:", "```diff", d[:LIM] + ("\n…[diff truncated]" if len(d) > LIM else ""), "```"]
                else:
                    body = "<binary>" if txt is None else txt[:LIM] + (f"\n…[truncated, {len(txt)} chars]" if len(txt) > LIM else "")
                    L += ["", "Content:", "```", body, "```"]
                if "collision" in c["why"]:
                    s = src.get(c["path"])
                    L += ["", "Source agent's final content (from the trajectory):", "```",
                          "<not shown in the trajectory>" if s is None else s[:2000], "```"]
                L.append("")
        (OUT / "pack" / f"{k}.md").write_text("\n".join(L))
        index[k] = [{"i": i, "path": c["path"], "why": c["why"]} for i, c in enumerate(cs, 1)]
    (OUT / "pack_index.json").write_text(json.dumps(index, indent=1))
    print("packs", len(index), "candidates", sum(len(v) for v in index.values()))


if __name__ == "__main__":
    main()
