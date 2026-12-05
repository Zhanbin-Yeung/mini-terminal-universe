#!/bin/bash
# Post-training check: does vLLM serve <run_dir>/adapter_vllm correctly? Compares mean prompt logprob on a fixed
# ~6k-token S sample against HF+PEFT (<run_dir>/adapter, bf16). Writes <run_dir>/adapter_check.json; exit 0 = PASS.
# Needs its GPU free. Starts and stops its own temporary vLLM (tmux session mtu-check-<gpu>, port 8100+<gpu>),
# so checks on different GPUs can run in parallel. GPU = CUDA_VISIBLE_DEVICES (one index, default 0).
# Usage: check_adapter.sh <run_dir>
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: $0 <run_dir>" >&2; exit 2; }
source "${MTU_ROOT:-/root/autodl-tmp/mini-terminal-universe}/gpu/env.sh"
cd "$MTU_ROOT"
GPU=${CUDA_VISIBLE_DEVICES:-0}
[[ $GPU =~ ^[0-9]+$ ]] || { echo "CUDA_VISIBLE_DEVICES must be a single GPU index, got '$GPU'" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES=$GPU PORT=$((8100 + GPU))
SESSION=mtu-check-$GPU
RUN=$(realpath "$1")
PY=.venv-train/bin/python
V=gpu/sft/verify_adapter.py
SAMPLE=data/s_train.jsonl   # first row, first 6 messages; the same sample for every adapter
[ -f "$RUN/adapter/adapter_model.safetensors" ] || { echo "no adapter in $RUN" >&2; exit 2; }
[ -f "$RUN/adapter_vllm/adapter_model.safetensors" ] || $PY -I gpu/sft/convert_adapter_vllm.py "$RUN/adapter" "$RUN/adapter_vllm"
if tmux has-session -t "=$SESSION" 2>/dev/null; then echo "session $SESSION is already running" >&2; exit 2; fi
if curl -s -o /dev/null "localhost:$PORT/v1/models"; then echo "port $PORT is already in use" >&2; exit 2; fi
rm -f "$RUN/adapter_check.json"
WORK=$(mktemp -d "$RUN/check.XXXXXX")
trap 'tmux kill-session -t "=$SESSION" 2>/dev/null || true' EXIT

wait_gpu_free() {  # a just-stopped process takes a few seconds to release GPU memory
  for _ in $(seq 60); do
    [ "$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ] && return 0; sleep 2
  done
  echo "GPU $GPU memory still in use" >&2; return 1
}

wait_gpu_free
# tmux does not inherit this shell's environment, so pass GPU and port in the command.
tmux new -d -s "$SESSION" "CUDA_VISIBLE_DEVICES=$GPU PORT=$PORT gpu/serve_vllm.sh --lora-modules candidate=$RUN/adapter_vllm > $WORK/vllm.log 2>&1"
until curl -sf "localhost:$PORT/v1/models" >/dev/null; do
  tmux has-session -t "=$SESSION" 2>/dev/null || { echo "vLLM died; see $WORK/vllm.log" >&2; exit 1; }; sleep 5
done
$PY -I $V vllm $SAMPLE "$WORK/ids.json" candidate
tmux kill-session -t "=$SESSION"
wait_gpu_free
$PY -I $V hf "$WORK/ids.json" "$RUN/adapter" 2>&1 | grep -E "RESULT|Error|Traceback"
$PY -I $V verdict "$WORK/ids.json" candidate "$RUN/adapter_check.json" && rm -rf "$WORK"
