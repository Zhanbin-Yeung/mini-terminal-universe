#!/bin/bash
# Start one stage-4 eval vLLM replica (vm/eval/README.md), serving Base and its 7 adapters, all loaded at start-up,
# then check every served adapter against the logprob recorded by its adapter check. Run on the GPU server.
# Three identical replicas (analysis plan amendment 2026-11-28 ~05:30Z): GPU g on port 8000+g, tmux mtu-vllm
# (GPU 0) or mtu-vllm<g>. The VM reaches replica g through `REPLICA=g vm/tunnel.sh start`.
#   [GPU=g] gpu/restart_eval_vllm.sh           start, verify. Refuses if the tmux session or the port is already in use.
#   [GPU=g] gpu/restart_eval_vllm.sh verify    verify the running replica only (small requests, loads nothing)
# base_native needs no adapter: it uses the base model and sends the official chat template with each request, which
# --trust-request-chat-template allows.
set -euo pipefail
cd "${MTU_ROOT:-/root/autodl-tmp/mini-terminal-universe}"
MODE=${1:-start}
GPU=${GPU:-0}
[[ $GPU =~ ^[0-2]$ ]] || { echo "GPU must be 0, 1 or 2" >&2; exit 2; }
PORT=$((8000 + GPU))
SESSION=mtu-vllm$([ "$GPU" = 0 ] || echo "$GPU")
URL=http://127.0.0.1:$PORT
# served name (vm/eval/rows.json model) : run directory under runs/sft
ADAPTERS=(o_v2:o_v2_s1 r1_v2:r1_v2_s1 r1v_v2:r1v_v2_s1 r1plus_v2:r1plus_v2_s1 s_nothink_v2:s_nothink_v2_s1
          o_v2c:o_v2c_s1 gate_f:gate_f_ofail_s1)  # o_v2c took gate_a's slot (round c2): same engine args
adapter() { echo "$PWD/runs/sft/$1/adapter_vllm"; }

[[ $MODE == start || $MODE == verify ]] || { echo "usage: $0 [verify]" >&2; exit 2; }
if [ "$MODE" = start ]; then
  if tmux has-session -t "=$SESSION" 2>/dev/null; then echo "tmux $SESSION exists: not starting" >&2; exit 1; fi
  if curl -s -m 5 -o /dev/null "$URL/health"; then echo "port $PORT already answers: not starting" >&2; exit 1; fi
  [[ $(sha256sum gpu/templates/mtu_qwen3.5.jinja) == fdd201986b75* ]] || { echo "chat template changed" >&2; exit 1; }
  MODULES=()
  for p in "${ADAPTERS[@]}"; do
    grep -q '"pass": true' "runs/sft/${p#*:}/adapter_check.json" || { echo "${p#*:}: no passed adapter check" >&2; exit 1; }
    MODULES+=("${p%:*}=$(adapter "${p#*:}")")
  done
  # serve_vllm.sh runs convert_adapter_vllm.py --check on every adapter before vLLM starts
  LOG=vllm_gpu${GPU}_$(date -u +%Y%m%dT%H%M%SZ).log
  tmux new -d -s "$SESSION" "CUDA_VISIBLE_DEVICES=$GPU PORT=$PORT gpu/serve_vllm.sh \
--max-loras 7 --max-cpu-loras 8 --trust-request-chat-template --lora-modules ${MODULES[*]} 2>&1 | tee $LOG"
  echo "waiting for the server (log $LOG)"
  for i in $(seq 180); do
    curl -sf -m 5 -o /dev/null "$URL/health" && break
    tmux has-session -t "=$SESSION" 2>/dev/null || { echo "server exited: see $LOG" >&2; exit 1; }
    [ "$i" -lt 180 ] || { echo "server not healthy after 15 min: see $LOG" >&2; exit 1; }
    sleep 5
  done
  echo "$(date -u +%FT%TZ) GPU $GPU port $PORT startup load: ${MODULES[*]} (convert --check passed by serve_vllm.sh), log $LOG" >> logs/vllm_lora_loads.log
fi

.venv-train/bin/python -I - "$URL" "${ADAPTERS[@]}" <<'EOF' | tee -a logs/vllm_lora_loads.log
import json, sys, time, urllib.request
url, pairs = sys.argv[1], [a.split(":") for a in sys.argv[2:]]
def call(path, body=None):
    req = urllib.request.Request(url + path, body and json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))
served = {m["id"] for m in call("/v1/models")["data"]}
messages = json.loads(open("data/s_train.jsonl").readline())["messages"][:6]
ids = call("/tokenize", {"model": "qwen3.5-4b", "messages": messages, "add_generation_prompt": False})["tokens"]
def mean_logprob(model):
    d = call("/v1/completions", {"model": model, "prompt": ids, "max_tokens": 1, "temperature": 0, "echo": True, "logprobs": 1})
    l = d["choices"][0]["logprobs"]["token_logprobs"][1:len(ids)]
    return sum(l) / len(l)
base = [mean_logprob("qwen3.5-4b") for _ in range(3)]
print(time.strftime("%FT%TZ", time.gmtime()), url, "verify", len(ids), "tokens; base", ["%.5f" % x for x in base])
failed = []
for name, run in pairs:
    if name not in served:
        failed.append(name); print(f"  {name}: NOT SERVED"); continue
    c = json.load(open(f"runs/sft/{run}/adapter_check.json"))
    x = [mean_logprob(name) for _ in range(3)]
    diff = max(abs(v - c["hf_adapter"]) for v in x)
    gap = min(abs(v - b) for v in x for b in base)
    ok = len(ids) == c["tokens"] and diff <= c["match_tol"] and gap >= c["min_gap"]
    failed += [] if ok else [name]
    print(f"  {name}: {'PASS' if ok else 'FAIL'} max |served - hf| {diff:.5f} (tol {c['match_tol']}), min gap to base {gap:.5f}")
print("VERIFY", "FAILED: " + " ".join(failed) if failed else f"PASSED: {len(pairs)} adapters")
sys.exit(bool(failed))
EOF
