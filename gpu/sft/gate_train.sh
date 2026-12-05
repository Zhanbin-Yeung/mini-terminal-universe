#!/bin/bash
# gate_train.sh <gpu> <arm>: filtered-data gate arms (gate_a_opass / gate_f_ofail, pipeline/gate_arms.py; analysis
# plan amendment 2026-11-26 ~12:10Z) on one GPU.
# Waits for the GPU's val-loss job (tmux session mtu-val<gpu>), trains <arm> (3 epochs, grad_accum 8 by the
# pre-registered rule), then trains gate_f_ofail if no other GPU has claimed it, then runs val loss on the per-epoch
# adapters of every checked gate run that has none yet (diagnostic only; val set data/sft/val_o_excluded.jsonl, the
# first run's held-out O rows). Stops at the first failed training or adapter check.
#   tmux new -d -s mtu-gate-1 "gpu/sft/gate_train.sh 1 gate_a_opass"
set -euo pipefail
[ $# -eq 2 ] || { echo "usage: $0 <gpu> <arm>" >&2; exit 2; }
GPU=$1 ARM=$2
cd "${MTU_ROOT:-/root/autodl-tmp/mini-terminal-universe}"
while tmux has-session -t "=mtu-val$GPU" 2>/dev/null; do sleep 15; done
sleep 20
train() { gpu/sft/train_group.sh "$1" 1 "$GPU" --epochs 3 --grad_accum 8 --save_epochs; }
val_loss() {  # eval_loss.py on the val set, results added to runs/eval_loss (run apart, as its own shell)
  bash -c 'source gpu/env.sh; G=$1; shift
    CUDA_VISIBLE_DEVICES=$G .venv-train/bin/python -I gpu/sft/eval_loss.py --out runs/eval_loss \
      --val data/sft/val_o_excluded.jsonl "$@" 2>&1 | tee runs/eval_loss/log_val_gpu$G.txt' val_loss "$@"
}
train "$ARM"
if mkdir runs/locks/gate_f.claim 2>/dev/null; then
  echo "GPU $GPU takes gate_f_ofail $(date -u +%FT%TZ)" | tee runs/locks/gate_f.claim/owner
  train gate_f_ofail
fi
MODELS=()
for r in runs/sft/gate_*_s1; do
  grep -q '"pass": true' "$r/adapter_check.json" 2>/dev/null || continue
  for c in "$r"/checkpoint-*; do
    [ -e "runs/eval_loss/$(basename "$r")__$(basename "$c").val.json" ] || MODELS+=("$c")
  done
done
[ ${#MODELS[@]} -eq 0 ] || val_loss "$GPU" "${MODELS[@]}"
echo "GATE GPU $GPU DONE $(date -u +%FT%TZ)"
