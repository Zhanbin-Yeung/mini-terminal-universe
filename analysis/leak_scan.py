"""Leak candidates on the pipeline run's completions, for the hand review of the registered leak sensitivity analysis.

    nice -n 19 python3 -I analysis/leak_scan.py      # runs/analysis/leak_v2/candidates.json

Method (the same as for the first run). Per seed, the candidates are
  mention    every non-empty file completion created (in rerun_cc/seeds/<key>/app.tar, not in the replayed E0) whose
             path relative to /app, or whose file name, either request mentions;
  collision  every path collision with the source agent (completion.json created_path_collisions);
  fetch      every web fetch (completion.json web_fetches);
  modified   every fully seen E0 file completion changed (completion.json modified_full_files).
"Either request" = the verbatim original request (intent.json instruction_r1v, extracted from the trajectory) and the
recovered core_objective (instruction_r1). Sealed side: reads the replay records, the trajectories' requests and the
run's outputs only; never an original NVIDIA task dir. Each candidate carries the request lines around each mention
and the file's size; the content is read from app.tar at review time.
"""
from __future__ import annotations

import json
import re
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.replay.materialize import materialize  # noqa: E402

RC = ROOT / "runs/pipeline/rerun_cc"
OUT = ROOT / "runs/analysis/leak_v2"
CREATE = re.compile(r"creat|generat|writ|implement|develop|build|produc|deliver|expected output|output files|"
                    r"deliverable|save", re.I)


def records(keys: set) -> dict:
    out = {}
    for f in ("replay.jsonl", "replay_topup.jsonl"):
        for line in open(ROOT / "data/seed_rows" / f):
            r = json.loads(line)
            if r["trial_name"] in keys:
                out[r["trial_name"]] = r
    return out


def mentions(rel: str, text: str) -> list:
    name = rel.rsplit("/", 1)[-1]
    pats = [re.compile(r"(?<![\w.-])(?:/app/|\./)?" + re.escape(rel) + r"(?![\w/-]|\.\w)")]
    if name != rel:
        pats.append(re.compile(r"(?<![\w.-])" + re.escape(name) + r"(?![\w-]|\.\w)"))
    return [m for p in pats for m in p.finditer(text)]


def ctx(text: str, m) -> dict:
    a = text.rfind("\n", 0, m.start()) + 1
    b = text.find("\n", m.end())
    head = re.findall(r"^#{1,4} .*$", text[:m.start()], re.M)
    return {"section": head[-1] if head else "", "line": text[a: b if b >= 0 else len(text)].strip()[:300],
            "before": text[max(0, m.start() - 200): m.start()].replace("\n", " / ")}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    keys = set((RC / "full_seeds.txt").read_text().split())
    recs = records(keys)
    assert len(recs) == len(keys) == 1100
    out = []
    for k in sorted(keys):
        d = RC / "seeds" / k
        comp = json.loads((d / "completion.json").read_text())
        it = json.loads((d / "intent.json").read_text())
        reqs = {"r1v": it.get("instruction_r1v") or "", "r1": it.get("instruction_r1") or ""}
        with tempfile.TemporaryDirectory() as tmp:
            e0 = {x["path"] for x in materialize(recs[k], f"{tmp}/app")}
        with tarfile.open(d / "app.tar") as t:
            files = {}
            for m in t.getmembers():
                if m.isfile():
                    n = "/" + m.name.lstrip("./")
                    files[n if n.startswith("/app") else "/app/" + n.split("/", 2)[-1]] = m.size
        cand = {}
        for p in sorted(set(files) - e0):
            if not files[p]:
                continue
            rel = p.removeprefix("/app/")
            hits = {r: mentions(rel, v) for r, v in reqs.items()}
            hits = {r: h for r, h in hits.items() if h}
            if hits:
                c = [dict(req=r, **ctx(reqs[r], m)) for r, h in hits.items() for m in h[:4]]
                cand.setdefault(p, {"path": p, "size": files[p], "why": []})
                cand[p]["why"].append("mention")
                cand[p].update(mentioned_in=sorted(hits), ctx=c,
                               cue=any(CREATE.search(x["line"] + " " + x["section"]) for x in c))
        for why, ps in (("collision", comp.get("created_path_collisions") or []),
                        ("modified", comp.get("modified_full_files") or [])):
            for p in ps:
                cand.setdefault(p, {"path": p, "size": files.get(p), "why": []})["why"].append(why)
        for u in comp.get("web_fetches") or []:
            cand.setdefault(f"<fetch> {u}", {"path": None, "url": u, "why": []})["why"].append("fetch")
        for c in cand.values():
            c.update(seed=k, new=c["path"] in set(files) - e0 if c["path"] else None,
                     max_similarity=comp.get("max_similarity"))
            out.append(c)
    (OUT / "candidates.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    from collections import Counter
    print("candidates", len(out), "seeds", len({c["seed"] for c in out}),
          Counter(w for c in out for w in c["why"]), "mention seeds", len({c["seed"] for c in out if "mention" in c["why"]}),
          "mention with cue", sum(bool(c.get("cue")) for c in out))


if __name__ == "__main__":
    main()
