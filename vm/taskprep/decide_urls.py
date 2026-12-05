"""Task-level decision from url_class.jsonl + host_dns.json. Run with `python -I`.
Output: data/tasks/url_decision.jsonl  {task_id, archive, decision: drop|ambiguous|inert, reasons, urls}"""
import json, re
REAL = re.compile(r"""^((www\.)?(github\.com|gitlab\.com|google\.com|bing\.com|amazon\.com|duckduckgo\.com|boost\.org|cmake\.org|openssl\.org|apple\.com|
 twitter\.com|linkedin\.com|stackoverflow\.com|trello\.com|filebin\.net|ijg\.org|curl\.se|en\.wikipedia\.org)|
 (raw|api|user-images|gist)\.githubusercontent\.com|raw\.githubusercontent\.com|api\.github\.com|httpbin\.org|httpstat\.us|jsonplaceholder\.typicode\.com|
 via\.placeholder\.com|picsum\.photos|images\.unsplash\.com|pypi\.org|files\.pythonhosted\.org|download\.pytorch\.org|storage\.googleapis\.com|
 [\w.-]+\.s3[\w.-]*\.amazonaws\.com|.*\.laude\.(ai|institute)|laude\.institute|api\.open-meteo\.com|archives\.boost\.io|cdn\.mysql\.com|math\.nist\.gov|
 support\.hdfgroup\.org|slproweb\.com|rest\.uniprot\.org|news\.ycombinator\.com|hooks\.slack\.com|pypi\.tuna\.tsinghua\.edu\.cn|expired\.badssl\.com|
 fonts\.googleapis\.com|mermaid\.live|files\.pythonhosted\.org|registry\.npmjs\.org|crates\.io|static\.crates\.io|index\.crates\.io|deb\.debian\.org|archive\.ubuntu\.com|
 download\.docker\.com|get\.docker\.com|sh\.rustup\.rs|conda\.anaconda\.org|repo\.anaconda\.com|dl\.google\.com|cdn\.jsdelivr\.net|cdnjs\.cloudflare\.com|unpkg\.com)$""", re.X | re.I)
FETCH_CALL = re.compile(r"(requests\.(get|post|head|put|delete|request)\(|urlopen\(|urlretrieve\(|httpx\.|aiohttp\.|session\.(get|post)\(|\bwget\b|\bcurl\b|git\s+clone|subprocess)", re.I)
REQ_VERB = re.compile(r"\b(GET|POST|HEAD)\b.{0,20}\b(request)|\b(request|requests|HTTP|connect|connection|ping|curl|wget|fetch|fetches|download|downloads|clone|FetchContent|ExternalProject|probe|check)\b", re.I)
PROBE_HOST = re.compile(r"^(httpbin\.org|httpstat\.us|jsonplaceholder\.typicode\.com|via\.placeholder\.com|picsum\.photos)$", re.I)
dns = json.load(open("data/tasks/host_dns.json"))
out = open("data/tasks/url_decision.jsonl", "w")
for l in open("data/tasks/url_class.jsonl"):
    t = json.loads(l)
    drop, amb, urls = [], [], []
    for h in t["hits"]:
        if h["cls"] == "inert": continue
        real = bool(REAL.match(h["host"]))
        why = None
        if h["src"] == "dockerfile" and h["cls"] == "download":
            drop.append(("dockerfile-fetch", h)); continue
        if h["src"] == "instruction":
            if h["cls"] == "download?" and real: drop.append(("instruction-fetch-real-host", h))
            elif h["cls"] == "download?": amb.append(("instruction-fetch-unknown-host", h))
            elif real and REQ_VERB.search(h["line"]): drop.append(("instruction-request-real-host", h))
            elif real: amb.append(("instruction-mentions-real-host", h))
        elif h["src"].startswith("tests/"):
            call = bool(FETCH_CALL.search(h["line"]))
            if real and call and "requests" in h["line"] or (real and re.search(r"urlopen|urlretrieve|httpx|aiohttp|session\.", h["line"])):
                drop.append(("test-fetch-real-host", h))
            elif PROBE_HOST.match(h["host"]): drop.append(("test-probe-service-host", h))
            elif real and call: amb.append(("test-cmd-real-host", h))
            elif real: amb.append(("test-mentions-real-host", h))
    if drop: dec, rs = "drop", drop
    elif amb: dec, rs = "ambiguous", amb
    else: dec, rs = "inert", []
    out.write(json.dumps({"task_id": t["task_id"], "archive": t["archive"], "domain": t["domain"], "decision": dec,
        "reasons": sorted({r for r, _ in rs}), "urls": sorted({h["url"] for _, h in rs}), "evidence": [(r, h["src"], h["line"]) for r, h in rs][:3]}) + "\n")
