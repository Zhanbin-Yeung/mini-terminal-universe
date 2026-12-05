# Source this from every GPU-server script. Keeps all caches on the data disk.
# Override any of these in the environment before sourcing (the defaults are the paths of the original run).
export MTU_ROOT=${MTU_ROOT:-/root/autodl-tmp/mini-terminal-universe}
export MTU_CACHE=${MTU_CACHE:-/root/autodl-tmp/cache/mtu}
export MTU_MODEL_DIR=${MTU_MODEL_DIR:-/root/autodl-tmp/models/Qwen3.5-4B}   # Qwen3.5-4B weights (gpu/download.py)
export MTU_VLLM_VENV=${MTU_VLLM_VENV:-/root/venv-vllm}                   # vLLM 0.32.0 venv (gpu/requirements-vllm.txt)
export HF_HOME=$MTU_CACHE/hf
export PIP_CACHE_DIR=$MTU_CACHE/pip
export UV_CACHE_DIR=$MTU_CACHE/uv
export VLLM_CACHE_ROOT=$MTU_CACHE/vllm
export TRITON_CACHE_DIR=$MTU_CACHE/triton
export TORCHINDUCTOR_CACHE_DIR=$MTU_CACHE/torchinductor
mkdir -p "$HF_HOME" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
export PATH=$MTU_CACHE/bin:$PATH
# PyPI mirror (download.pytorch.org / pypi.nvidia.com were ~100x slower from the original GPU server).
export UV_DEFAULT_INDEX=${UV_DEFAULT_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}
export UV_HTTP_TIMEOUT=600
export PIP_INDEX_URL=$UV_DEFAULT_INDEX
# uv-managed Python interpreters on the data disk, so .venv-train survives a system-disk reset.
export UV_PYTHON_INSTALL_DIR=$MTU_ROOT/.python
# GPU indices in CUDA_VISIBLE_DEVICES then match nvidia-smi.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
