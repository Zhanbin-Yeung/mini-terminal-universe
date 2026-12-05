# gpu/: GPU-server scripts

The server has no Docker. Every script sources `env.sh`, which sets the paths and keeps all caches on the data disk.
Override them in the environment before running a script; the defaults are the original run's:

| variable | default | meaning |
|---|---|---|
| `MTU_ROOT` | `/root/autodl-tmp/mini-terminal-universe` | the project on the GPU server |
| `MTU_CACHE` | `/root/autodl-tmp/cache/mtu` | HF, pip, uv, vLLM, Triton caches |
| `MTU_MODEL_DIR` | `/root/autodl-tmp/models/Qwen3.5-4B` | the base model's weights (`download.py`) |
| `MTU_VLLM_VENV` | `/root/venv-vllm` | the vLLM venv used for serving |
| `UV_DEFAULT_INDEX` | a PyPI mirror | package index for `uv` and `pip` |

Run long jobs in tmux.

## Environment and data

| file | purpose |
|---|---|
| `env.sh` | source first: paths, caches, package index |
| `install_train_venv.sh` | builds `.venv-train` (torch, transformers, TRL, PEFT, FLA kernels) |
| `requirements-train.txt` | the exact versions of `.venv-train` the adapters were trained with |
| `requirements-vllm.txt` | the exact versions of the vLLM venv used for serving (vLLM 0.32.0) |
| `download.py` | the skill_based corpus and Qwen3.5-4B, with size checks |
| `extract_first_user.py` | first user message per trajectory, for the task mapping in `vm/taskprep/` |
| `extract_seed_rows.py` | trajectories and replay records of the selected seeds |

## Chat template

`templates/mtu_qwen3.5.jinja` is used for training and serving. It differs from the official template
(`qwen3.5-4b.orig.jinja`, also sent per request by the Base native eval row) only in the assistant branch: every
assistant turn keeps its `<think>` block, and bodies are inside `{% generation %}` tags.
`templates/test_template.py <corpus.parquet> [n_rows]` checks that each inference prompt is a prefix of the training
render (CPU, see its docstring).

## Training (`sft/`)

Copy `data/sft/*.jsonl` from the VM. Each run uses one free GPU, and runs on different GPUs go in parallel:

```bash
tmux new -d -s mtu-train-<gpu> "gpu/sft/train_group.sh <group> <seed> <gpu> [train.py options]"
# the five headline students and o_v2c: train.py defaults (2 epochs, grad_accum 16, lr 1e-4), seed 1, e.g.
tmux new -d -s mtu-train-0 "gpu/sft/train_group.sh o_v2 1 0"
```

`<group>` is the file name in `data/sft/` without `.jsonl`. The run is written to `runs/sft/<group>_s<seed>/`.

| script | purpose |
|---|---|
| `sft/train_group.sh` | one student end to end: train, convert, verify the adapter |
| `sft/train.py` | TRL + PEFT LoRA r=64, assistant-only loss; aborts on examples of 40,960 tokens or more |
| `sft/convert_adapter_vllm.py` | renames adapter keys for vLLM (`train.py` runs it); `--check` validates |
| `sft/check_adapter.sh <run>` | PASS/FAIL: vLLM with the adapter matches HF + PEFT; needs its GPU free (port 8100+gpu) |
| `sft/verify_adapter.py` | the logprob comparison behind `check_adapter.sh` |
| `sft/mask_check.py <data.jsonl> [n]` | CPU: loss is computed on exactly the assistant bodies |
| `sft/gate_train.sh <gpu> <arm>` | the filtered-data gate arms (`gate_a_opass`, `gate_f_ofail`; 3 epochs, grad_accum 8) |
| `sft/eval_loss.py`, `sft/val_paired.py` | teacher-forced loss on the teacher-reference val set, and its paired bootstrap |

## Serving

```bash
tmux new -d -s mtu-vllm "gpu/serve_vllm.sh 2>&1 | tee vllm.log"     # one server
GPU=<g> gpu/restart_eval_vllm.sh                                     # one eval replica, all eval adapters, verified
```

- Listens on `127.0.0.1:8000` on GPU 0 (override with `PORT` and `CUDA_VISIBLE_DEVICES`); the VM reaches it with
  `vm/tunnel.sh`. Eval replica `g` listens on `8000+g` and is reached with `REPLICA=g vm/tunnel.sh start`.
- Defaults: thinking off; temperature 0.7, top_p 0.8, top_k 20, presence_penalty 0; context 40,960.
- `CHAT_TEMPLATE=none` serves the model's built-in template.
- Adapters: `--lora-modules <name>=<run>/adapter_vllm`, requested with `model=<name>`.
- `restart_eval_vllm.sh verify` re-checks a running replica: every served adapter's mean logprob on a fixed prompt
  must match its adapter check.

**Serve only converted adapters.** vLLM 0.32 loads a raw PEFT adapter of the text-only model without error and
applies nothing. `serve_vllm.sh` refuses such a directory.
