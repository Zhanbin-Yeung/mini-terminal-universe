"""HEAD/GET (10 s) every URL of dropped tasks; statistics only. Run with `python -I`. Writes data/tasks/url_status.json."""
import json, urllib.request, urllib.error, re
from concurrent.futures import ThreadPoolExecutor
urls = set()
for l in open("data/tasks/url_decision.jsonl"):
    t = json.loads(l)
    if t["decision"] == "drop": urls.update(t["urls"])
urls = {u for u in urls if re.match(r"https?://[\w.-]+(/|$|:)", u) and "{" not in u}
def chk(u):
    for method in ("HEAD", "GET"):
        try:
            req = urllib.request.Request(u, method=method, headers={"User-Agent": "Mozilla/5.0 (url-liveness-check)"})
            with urllib.request.urlopen(req, timeout=10) as r:
                return u, "alive" if r.status < 400 else f"dead:{r.status}"
        except urllib.error.HTTPError as e:
            if method == "GET" or e.code in (404, 410): return u, f"dead:{e.code}"
        except Exception as e:
            if method == "GET": return u, f"dead:{type(e).__name__}"
    return u, "dead"
with ThreadPoolExecutor(16) as ex: res = dict(ex.map(chk, sorted(urls)))
json.dump(res, open("data/tasks/url_status.json", "w"), indent=1)
import collections; print(len(res), collections.Counter(v.split(":")[0] for v in res.values()))
