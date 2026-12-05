"""Host-side proxy for the Claude Code stages (pipeline/cc/executor.py): Claude Code in a container -> DeepSeek's
Anthropic endpoint. Its usage log is the cost record of those stages.

The DeepSeek key never enters a container. Containers send a per-run dummy token; the proxy checks it, drops every
client auth header, injects `x-api-key` from .env, and streams the response back unchanged. One JSON line per
request goes to the usage log: time, tag (from the `x-mtu-tag` header, stripped before forwarding), model, status,
latency and token usage. No request or response bodies are logged.

Listeners:
  TCP  <bridge ip>:<port>  for containers on Docker's default bridge (every Claude Code stage runs there; the
                           executor's ANTHROPIC_BASE_URL is http://172.17.0.1:18765)
  unix <sock>              for containers started with --network none (bind-mount the socket and bridge it inside);
                           no stage of the pipeline uses it

Only POST /v1/messages and /v1/messages/count_tokens are forwarded. Once the logged spend reaches --stop-usd, every
request gets HTTP 429 with a budget message (the run stops; nothing is silently dropped).

  python3 -I pipeline/cc/proxy.py --env .env --token-file T --log L --bind 172.17.0.1 --port 18765 --sock S
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import socketserver
import ssl
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

UPSTREAM_HOST = "api.deepseek.com"
UPSTREAM_PREFIX = "/anthropic"
ALLOWED = ("/v1/messages", "/v1/messages/count_tokens")
# USD per 1M tokens (cache hit, cache miss, output); off-peak list prices of 2026-11-25 (pipeline/llm.py PRICE).
PRICE = {"deepseek-flash": (0.003, 0.15, 0.6), "deepseek-v4-pro": (0.022, 0.66, 1.98)}
HOP = {"content-encoding", "connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade", "proxy-authorization",
       "proxy-authenticate", "content-length", "host"}


def peak(ts: float) -> bool:
    """DeepSeek peak hours (2x): Mon-Fri 01-04 and 06-10 UTC (docs/pricing.md)."""
    t = time.gmtime(ts)
    return t.tm_wday < 5 and (1 <= t.tm_hour < 4 or 6 <= t.tm_hour < 10)


def cost(model: str, hit: int, miss: int, out: int, ts: float) -> float:
    m = "deepseek-v4-pro" if "pro" in (model or "") else "deepseek-flash"
    p = PRICE[m]
    return (hit * p[0] + miss * p[1] + out * p[2]) / 1e6 * (2 if peak(ts) else 1)


class State:
    def __init__(self, key: str, token: str, log: Path, stop_usd: float):
        self.key, self.token, self.log, self.stop_usd = key, token, log, stop_usd
        self.lock = threading.Lock()
        self.spent = 0.0
        if log.exists():
            for line in log.open():
                try:
                    self.spent += json.loads(line).get("est_usd", 0)
                except json.JSONDecodeError:
                    pass

    def write(self, rec: dict) -> None:
        with self.lock:
            self.spent += rec.get("est_usd", 0)
            with self.log.open("a") as f:
                f.write(json.dumps(rec) + "\n")


def make_handler(st: State):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # no access log (headers could carry tokens)
            pass

        def address_string(self):
            return "proxy-client"

        def _deny(self, code: int, msg: str):
            body = json.dumps({"type": "error", "error": {"type": "mtu_proxy", "message": msg}}).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._deny(404, "only POST /v1/messages is proxied")

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            n = int(self.headers.get("content-length") or 0)
            body = self.rfile.read(n) if n else b""
            auth = (self.headers.get("authorization") or "").removeprefix("Bearer ").strip() \
                or (self.headers.get("x-api-key") or "").strip()
            if auth != st.token:
                return self._deny(401, "bad proxy token")
            if path not in ALLOWED:
                return self._deny(404, "path not proxied")
            if st.spent >= st.stop_usd:
                return self._deny(429, f"mtu budget stop reached (${st.spent:.2f})")
            tag = self.headers.get("x-mtu-tag", "")
            try:
                req = json.loads(body or b"{}")
            except json.JSONDecodeError:
                req = {}
            hdrs = {k: v for k, v in self.headers.items()
                    if k.lower() not in HOP and k.lower() not in ("authorization", "x-api-key", "x-mtu-tag")}
            hdrs = {k: v for k, v in hdrs.items() if k.lower() != "accept-encoding"}
            hdrs["accept-encoding"] = "identity"  # plain bytes, so usage can be read from the stream
            hdrs["x-api-key"] = st.key
            hdrs["content-length"] = str(len(body))
            t0 = time.time()
            rec = {"ts": round(t0, 3), "tag": tag, "path": path, "model": req.get("model"),
                   "stream": bool(req.get("stream")), "max_tokens": req.get("max_tokens"),
                   "thinking": (req.get("thinking") or {}).get("type"),
                   "effort": (req.get("output_config") or {}).get("effort"), "n_tools": len(req.get("tools") or []),
                   # sampling/config as sent (rerun_cc reports what Claude Code sends; no bodies are logged)
                   "temperature": req.get("temperature"), "top_p": req.get("top_p"), "top_k": req.get("top_k"),
                   "budget_tokens": (req.get("thinking") or {}).get("budget_tokens"),
                   "context_management": bool(req.get("context_management")),
                   "beta": self.headers.get("anthropic-beta")}
            usage: dict = {}
            status = None
            try:
                conn = http.client.HTTPSConnection(UPSTREAM_HOST, timeout=900, context=ssl.create_default_context())
                conn.request("POST", UPSTREAM_PREFIX + self.path, body=body, headers=hdrs)
                resp = conn.getresponse()
                status = resp.status
                self.send_response(resp.status)
                for k, v in resp.getheaders():
                    if k.lower() not in HOP:
                        self.send_header(k, v)
                self.send_header("transfer-encoding", "chunked")
                self.end_headers()
                buf, raw = b"", b""
                while True:
                    chunk = resp.read1(65536)
                    if not chunk:
                        break
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                    self.wfile.flush()
                    buf += chunk
                    if not rec["stream"]:
                        raw += chunk
                    while b"\n" in buf:  # scan SSE lines for usage; non-stream JSON is parsed at the end
                        line, buf = buf.split(b"\n", 1)
                        if line.startswith(b"data:"):
                            try:
                                ev = json.loads(line[5:])
                            except json.JSONDecodeError:
                                continue
                            u = (ev.get("message") or {}).get("usage") if ev.get("type") == "message_start" \
                                else ev.get("usage")
                            if isinstance(u, dict):
                                usage.update({k: v for k, v in u.items() if isinstance(v, (int, float))})
                            if ev.get("type") == "message_delta":
                                rec["stop_reason"] = (ev.get("delta") or {}).get("stop_reason")
                if raw.strip().startswith(b"{"):
                    try:
                        j = json.loads(raw)
                        usage.update({k: v for k, v in (j.get("usage") or {}).items() if isinstance(v, (int, float))})
                        rec["stop_reason"] = j.get("stop_reason")
                        if j.get("type") == "error":
                            rec["error_type"] = (j.get("error") or {}).get("type")
                    except json.JSONDecodeError:
                        pass
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                conn.close()
            except Exception as e:  # noqa: BLE001 - logged; the client sees a dropped connection
                rec["error"] = type(e).__name__
            hit = int(usage.get("cache_read_input_tokens", 0))
            miss = int(usage.get("input_tokens", 0)) + int(usage.get("cache_creation_input_tokens", 0))
            out = int(usage.get("output_tokens", 0))
            rec.update(status=status, latency_s=round(time.time() - t0, 2), hit=hit, miss=miss, out=out,
                       est_usd=round(cost(rec["model"], hit, miss, out, t0), 6) if path == "/v1/messages" else 0.0)
            st.write(rec)

    return H


class UnixHTTPServer(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True

    def get_request(self):
        req, _ = super().get_request()
        return req, ("unix", 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--token-file", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--bind", default="172.17.0.1")
    ap.add_argument("--port", type=int, default=18765)
    ap.add_argument("--sock", required=True)
    ap.add_argument("--stop-usd", type=float, default=20.0)
    a = ap.parse_args()
    key = None
    for line in Path(a.env).read_text().splitlines():
        line = line.strip().removeprefix("export ")
        if line.startswith("DEEPSEEK_API_KEY="):
            key = line.split("=", 1)[1].strip().strip("'\"")
    assert key, "DEEPSEEK_API_KEY missing"
    st = State(key, Path(a.token_file).read_text().strip(), Path(a.log), a.stop_usd)
    H = make_handler(st)
    tcp = ThreadingHTTPServer((a.bind, a.port), H)
    tcp.daemon_threads = True
    if os.path.exists(a.sock):
        os.unlink(a.sock)
    ux = UnixHTTPServer(a.sock, H)
    os.chmod(a.sock, 0o666)
    threading.Thread(target=ux.serve_forever, daemon=True).start()
    print(f"proxy up: tcp {a.bind}:{a.port}, unix {a.sock}, spent so far ${st.spent:.4f}", flush=True)
    tcp.serve_forever()


if __name__ == "__main__":
    main()
