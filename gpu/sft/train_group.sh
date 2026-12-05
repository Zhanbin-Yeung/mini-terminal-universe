#!/bin/bash
# Train one LoRA student on one GPU: train_group.sh <group> <seed> <gpu> [train.py options]
# (data/sft/<group>.jsonl -> runs/sft/<group>_s<seed>/). Runs on different GPUs can go in parallel.
# Without extra options: the stage-1 trial's hyperparameters (the defaults of train.py). The GPU must be free.
# Run in tmux, one session per GPU, e.g.: tmux new -d -s mtu-train-1 "gpu/sft/train_group.sh o 1 1"
set -euo pipefail
[ $# -ge 3 ] && [[ $3 =~ ^[0-9]+$ ]] || { echo "usage: $0 <group> <seed> <gpu index> [train.py options]" >&2; exit 2; }
GROUP=$1 SEED=$2 GPU=$3
shift 3
export CUDA_VISIBLE_DEVICES=$GPU
source "${MTU_ROOT:-/root/autodl-tmp/mini-terminal-universe}/gpu/env.sh"
cd "$MTU_ROOT"
DATA=data/sft/$GROUP.jsonl
OUT=runs/sft/${GROUP}_s$SEED
[ -s "$DATA" ] || { echo "missing or empty $DATA" >&2; exit 1; }
[ ! -e "$OUT/adapter" ] || { echo "$OUT/adapter already exists; refusing to overwrite" >&2; exit 1; }
mkdir -p "$OUT" runs/locks
# One job per GPU and per output directory; the locks are released when this script exits.
exec 8>"runs/locks/gpu$GPU.lock" 9>"$OUT/.lock"
flock -n 8 || { echo "GPU $GPU is taken by another train_group.sh" >&2; exit 1; }
flock -n 9 || { echo "$OUT is being trained by another job" >&2; exit 1; }
[ ! -e "$OUT/adapter" ] || { echo "$OUT/adapter already exists; refusing to overwrite" >&2; exit 1; }
USED=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
[ "$USED" -lt 2000 ] || { echo "GPU $GPU is in use (${USED} MiB)" >&2; exit 1; }
echo "$GPU" > "$OUT/gpu"
sha256sum "$DATA" > "$OUT/data.sha256"
wc -l < "$DATA" > "$OUT/data.lines"
.venv-train/bin/python -I gpu/sft/train.py --data "$DATA" --out "$OUT" --seed "$SEED" "$@" 2>&1 | tee "$OUT/train.log"
# Fails (non-zero exit) unless vLLM serves this adapter and matches HF+PEFT. Do not evaluate a failed run.
gpu/sft/check_adapter.sh "$OUT" 8>&- 9>&- 2>&1 | tee "$OUT/adapter_check.log"
