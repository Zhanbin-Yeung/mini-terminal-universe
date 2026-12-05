#!/bin/bash
# Serve Qwen3.5-4B with vLLM (read-only use of the vLLM venv $MTU_VLLM_VENV), LoRA enabled, thinking OFF by default.
# Usage: serve_vllm.sh [extra vllm args...]
#   serve_vllm.sh --lora-modules o_v2=$MTU_ROOT/runs/sft/o_v2_s1/adapter_vllm [name2=path2 ...]
# Use the converted <run>/adapter_vllm directory (see sft/convert_adapter_vllm.py).
# Adapters are then requested with model=<name>; model=qwen3.5-4b is the base model.
# Sampling defaults = the thinking-OFF eval settings (analysis plan, 2026-11-25). Thinking-ON rows must
# set temperature=0.6 top_p=0.95 top_k=20 per request. Eval clients should send sampling explicitly and record it.
# A request can override the default with chat_template_kwargs={"enable_thinking": true}.
# GPU: CUDA_VISIBLE_DEVICES (default 0, one GPU per server). PORT: default 8000.
# CHAT_TEMPLATE: path to a jinja chat template (default: our template). CHAT_TEMPLATE=none -> model's built-in.
source "${MTU_ROOT:-/root/autodl-tmp/mini-terminal-universe}/gpu/env.sh"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
# On the RTX 4090 box FlashInfer JIT-compiles its sampling kernel at start-up: it needs ninja (in the vLLM venv)
# and nvcc. The build cache stays on the data disk.
export PATH=$PATH:$MTU_VLLM_VENV/bin CUDA_HOME=/usr/local/cuda FLASHINFER_WORKSPACE_BASE=$MTU_CACHE/flashinfer-ws
CHAT_TEMPLATE=${CHAT_TEMPLATE:-$MTU_ROOT/gpu/templates/mtu_qwen3.5.jinja}
# Adapters must be the converted ones (<run>/adapter_vllm): refuse name=path adapters in the wrong key format,
# because vLLM would load them without error and silently serve the base model.
ADAPTERS=()
for a in "$@"; do [[ $a == *=* && $a != --* && -f ${a#*=}/adapter_model.safetensors ]] && ADAPTERS+=("${a#*=}"); done
if [ ${#ADAPTERS[@]} -gt 0 ]; then
  "$MTU_VLLM_VENV/bin/python" -I "$MTU_ROOT/gpu/sft/convert_adapter_vllm.py" --check "${ADAPTERS[@]}" || exit 1
fi
TPL=()
[ "$CHAT_TEMPLATE" != none ] && TPL=(--chat-template "$CHAT_TEMPLATE")
exec "$MTU_VLLM_VENV/bin/vllm" serve "$MTU_MODEL_DIR" \
  --served-model-name qwen3.5-4b \
  --host 127.0.0.1 --port "${PORT:-8000}" \
  --max-model-len 40960 \
  --gpu-memory-utilization 0.85 \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --override-generation-config '{"temperature":0.7,"top_p":0.8,"top_k":20,"min_p":0,"presence_penalty":0,"repetition_penalty":1.0}' \
  --enable-lora --max-lora-rank 64 --max-loras 4 \
  "${TPL[@]}" "$@"
