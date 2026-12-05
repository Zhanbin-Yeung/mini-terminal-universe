"""Recording proxy for eval checks: logs the fields of every chat request, forwards it to vLLM, returns the answer.

    python -I vm/eval/req_probe.py --port 18001 --upstream http://127.0.0.1:18000 --log runs/eval/v2/probe/requests.jsonl
    python -I vm/eval/req_probe.py --port 18001 --stub qwen3.5-4b,s_trial --log ...   # no vLLM: canned "task complete"

Point the driver at it with --base-url http://127.0.0.1:18001/v1. Each logged line holds the request's model,
sampling fields, max_tokens, chat_template_kwargs, whether a chat_template was sent (and its sha256), and the number
of messages. Message contents are not logged. Dry runs only; the real eval talks to vLLM directly.
"""
import argparse
import hashlib
import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

KEYS = ["model", "temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty", "max_tokens",
        "max_completion_tokens", "chat_template_kwargs", "stream"]
LOCK = threading.Lock()
STUB_REPLY = json.dumps({"analysis": "stub", "plan": "stub", "commands": [], "task_complete": True})


def make_handler(a):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, body: bytes, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _forward(self, method, body=None):
            req = urllib.request.Request(a.upstream + self.path, data=body, method=method,
                                         headers={"Content-Type": "application/json", "Authorization": "Bearer dummy"})
            try:
                with urllib.request.urlopen(req, timeout=3600) as r:
                    return r.status, r.read()
            except urllib.error.HTTPError as e:
                return e.code, e.read()

        def do_GET(self):
            if a.stub and self.path.rstrip("/").endswith("/models"):
                data = {"object": "list", "data": [{"id": m, "object": "model"} for m in a.stub.split(",")]}
                return self._send(200, json.dumps(data).encode())
            if a.stub:
                return self._send(404, b"{}")
            self._send(*self._forward("GET"))

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            try:
                j = json.loads(body)
            except ValueError:
                j = {}
            rec = {k: j[k] for k in KEYS if k in j}
            t0 = time.time()
            rec.update(path=self.path, t=t0, n_messages=len(j.get("messages", [])))
            if "chat_template" in j:
                rec["chat_template_sha256"] = hashlib.sha256(j["chat_template"].encode()).hexdigest()[:16]
            extra = sorted(set(j) - set(KEYS) - {"messages", "chat_template"})
            rec["other_keys"] = extra
            if a.stub:
                code = 200
                resp = json.dumps({"id": "stub", "object": "chat.completion", "created": int(time.time()), "model": j.get("model"),
                                   "choices": [{"index": 0, "finish_reason": "stop",
                                                "message": {"role": "assistant", "content": STUB_REPLY}}],
                                   "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
            else:
                code, resp = self._forward("POST", body)
            rec["status"] = code
            rec["dur"] = round(time.time() - t0, 3)
            try:
                rj = json.loads(resp)
                rec["resp_model"] = rj.get("model")
                rec["usage"] = rj.get("usage")
                rec["finish_reason"] = (rj.get("choices") or [{}])[0].get("finish_reason")
            except ValueError:
                pass
            with LOCK, open(a.log, "a") as f:
                f.write(json.dumps(rec) + "\n")
            self._send(code, resp)
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18001)
    ap.add_argument("--upstream", default="http://127.0.0.1:18000")
    ap.add_argument("--stub", default="", help="comma list of model names to serve as a canned stub (no upstream)")
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(a)).serve_forever()


if __name__ == "__main__":
    main()
