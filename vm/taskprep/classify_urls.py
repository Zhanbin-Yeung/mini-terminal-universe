"""Classify URL hits as download dependency / inert / ambiguous. Run with `python -I`.
Writes data/tasks/url_class.jsonl (one row per task with hits)."""
import json, re, sys
INERT_HOST = re.compile(r"""^(localhost|127\.\d+\.\d+\.\d+|0\.0\.0\.0|\[?::1\]?|host\.docker\.internal|
 (.*\.)?(example\.(com|org|net|edu)|test\.(com|org)|invalid|localhost|local|internal)|
 (www\.)?(w3\.org|purl\.org|xmlns\.com|schema\.org|rdfs\.org|json-schema\.org|ontoware\.org|swrc\.ontoware\.org|dbpedia\.org|
 id\.loc\.gov|cidoc-crm\.org|vivoweb\.org|ogp\.me|xml\.org|ietf\.org|openxmlformats\.org|microsoft\.com\/office|
 purl\.obolibrary\.org|wikidata\.org|geonames\.org|xmlsoap\.org)|
 (evil|malicious|bad|safe|insecure|trusted|trusted-domain|external|site|library|research|academic|storage|company|mysite|target|attacker|victim|
  phishing|legit|secure|untrusted|fake|mock|my|test|foo|bar|baz|internal|myapp|myserver|server|api|backend\d*|app)\.(com|org|net|io)|
 .*[{}\[\]*$%<>\\^|()].*|^[a-z_][a-z0-9_]*$|\d+\.\d+\.\d+\.\d+|.*\.(example|test))$""", re.X | re.I)
HOSTRE = re.compile(r"^[a-z]+://([^/:?#]+)", re.I)
FETCH_INSTR = re.compile(r"\b(download|fetch|wget|curl|git clone|clone|pip install|npm install|retrieve|pull|scrape|get(?:ting)? (?:the|a) (?:file|data|dataset|zip|archive)|from (?:the )?(?:url|link|internet|web|remote))", re.I)
FETCH_TEST = re.compile(r"(requests\.(get|post|head)|urlopen|urlretrieve|wget|curl|httpx|aiohttp|git\s+clone|pip\s+install|\.get\()", re.I)
def host(u):
    m = HOSTRE.match(u)
    if m: return m.group(1).lower()
    if u.startswith("git@"): return u.split("@")[1].split(":")[0].lower()
    return u.lower()
def classify_hit(h):
    u, src, ln = h["url"], h["src"], h["line"]
    hn = host(u)
    if INERT_HOST.match(hn) or hn.endswith("."): return "inert", "inert-host"
    if src == "dockerfile":
        if re.search(r"\b(ADD|curl|wget|git clone)\b", ln): return "download", "dockerfile-fetch"
        return "ambiguous", "dockerfile-other"
    if src == "instruction":
        if FETCH_INSTR.search(ln): return "download?", "instruction-verb"
        return "ambiguous", "instruction-no-verb"
    if src.startswith("tests/"):
        if FETCH_TEST.search(ln): return "download?", "test-fetch-call"
        return "ambiguous", "test-no-call"
    return "ambiguous", "other"
if __name__ == "__main__":
    with open("data/tasks/url_class.jsonl", "w") as out:
        for l in open("data/tasks/url_hits.jsonl"):
            t = json.loads(l)
            res = []
            for h in t["hits"]:
                c, why = classify_hit(h)
                res.append({**h, "cls": c, "why": why, "host": host(h["url"])})
            t["hits"] = res
            out.write(json.dumps(t) + "\n")
