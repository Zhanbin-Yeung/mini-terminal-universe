"""Convert a PEFT adapter trained on the text-only model (Qwen3_5ForCausalLM) to the key names vLLM expects for
Qwen3_5ForConditionalGeneration. Without this, vLLM 0.32 loads the adapter without error but applies NOTHING.

Usage: convert_adapter_vllm.py <adapter_dir> <out_dir>
       convert_adapter_vllm.py --check <adapter_dir> [...]   # exit 1 if any dir is not in vLLM key format
Renames  base_model.model.model.X  ->  base_model.model.model.language_model.X  ; tensors are unchanged.
"""
import json, os, shutil, sys
from safetensors import safe_open

OLD, NEW = "base_model.model.model.", "base_model.model.model.language_model."


def convert(src, dst):
    from safetensors.torch import save_file
    tensors = {}
    with safe_open(os.path.join(src, "adapter_model.safetensors"), framework="pt") as f:
        for k in f.keys():
            assert k.startswith(OLD) and not k.startswith(NEW), f"unexpected adapter key: {k}"
            tensors[NEW + k[len(OLD):]] = f.get_tensor(k)
    os.makedirs(dst, exist_ok=True)
    save_file(tensors, os.path.join(dst, "adapter_model.safetensors"), metadata={"format": "pt"})
    shutil.copy(os.path.join(src, "adapter_config.json"), dst)
    print(f"converted {len(tensors)} tensors -> {dst}")


def check(dirs):
    bad = []
    for d in dirs:
        with safe_open(os.path.join(d, "adapter_model.safetensors"), framework="pt") as f:
            if not all(k.startswith(NEW) for k in f.keys()):
                bad.append(d)
    for d in bad:
        print(f"ERROR: {d} is not in vLLM key format; vLLM would silently serve the BASE model. "
              f"Convert it with gpu/sft/convert_adapter_vllm.py first.", file=sys.stderr)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        check(sys.argv[2:])
    else:
        convert(sys.argv[1], sys.argv[2])
