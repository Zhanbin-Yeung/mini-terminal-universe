#!/bin/bash
# Build the training venv (.venv-train). Run in tmux. Uses the PyPI mirror of gpu/env.sh (UV_DEFAULT_INDEX).
# PyPI torch 2.13.0 is the cu13 build, same as the vLLM venv (driver 595 OK).
# The exact versions the adapters were trained with are in gpu/requirements-train.txt; to rebuild that environment:
#   uv pip install --python .venv-train/bin/python -r gpu/requirements-train.txt
source "${MTU_ROOT:-/root/autodl-tmp/mini-terminal-universe}/gpu/env.sh"
cd $MTU_ROOT
[ -d .venv-train ] || uv venv --python 3.12 .venv-train
uv pip install --python .venv-train/bin/python \
  "torch==2.13.0" "transformers>=5.5" trl peft accelerate datasets pyarrow pandas \
  flash-linear-attention
uv pip freeze --python .venv-train/bin/python | grep -iE "^(torch|transformers|trl|peft|accelerate|datasets|flash-linear|fla-core|triton)" 
