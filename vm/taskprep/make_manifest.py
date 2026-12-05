"""Build data/tasks/manifest.csv from inventory + url decisions + url status. Run with `python -I`.
keep: yes | no (ambiguous-URL tasks are dropped with reason ambiguous_url, decision 2026-11-24)."""
import csv, json
dec = {}
for l in open("data/tasks/url_decision.jsonl"):
    t = json.loads(l); dec[(t["archive"], t["task_id"])] = t
status = json.load(open("data/tasks/url_status.json"))
with open("data/tasks/manifest.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["task_id", "domain", "keep", "reason", "urls", "url_status", "archive", "clean_dir", "subset"])
    for r in csv.DictReader(open("data/tasks/inventory.csv")):
        key = (r["archive"], r["task_id"]); d = dec.get(key)
        keep, reason, urls, st = "yes", "", [], []
        if not r["dockerfile_hash"]:
            keep, reason = "no", "no-dockerfile (SWE-rebench .sif task)"
        elif d and d["decision"] == "drop":
            keep, reason, urls = "no", "download-dependency:" + "+".join(d["reasons"]), d["urls"]
        elif d and d["decision"] == "ambiguous":
            keep, reason, urls = "no", "ambiguous_url:" + "+".join(d["reasons"]), d["urls"]
        if urls: st = [status.get(u, "unchecked") for u in urls]
        w.writerow([r["task_id"], r["domain"], keep, reason, " ".join(urls), " ".join(st), r["archive"], f"{r['archive']}__{r['task_id']}", {'easy':'easy','medium_shard1':'medium','medium_shard2':'medium','mixed':'mixed'}[r['archive']]])
