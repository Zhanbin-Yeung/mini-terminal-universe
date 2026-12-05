"""Check that vLLM applies a LoRA adapter correctly, by per-token prompt logprobs on a fixed token sequence.

  verify_adapter.py vllm <data.jsonl> <ids.json> <name> [name2 ...]   # server running; writes ids.json
  verify_adapter.py hf <ids.json> <peft_adapter_dir> [--ablate]       # HF + PEFT reference (vLLM stopped)
  verify_adapter.py compare <ids.json> <name>                         # vLLM <name> vs every HF variant
  verify_adapter.py verdict <ids.json> <name> <out.json>              # PASS/FAIL (exit code), used by check_adapter.sh

Both modes save per-token logprobs next to ids.json. `compare` prints the mean |per-token logprob difference|:
the vLLM adapter must be much closer to the HF adapter than to the HF base, and the base pair shows the noise floor.
vLLM LoRA inference is not bit-deterministic (about 1e-3 jitter in the mean), so vLLM is queried 3 times.
"""
import glob, json, os, sys, urllib.request

BASE = "qwen3.5-4b"


def post(path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{os.environ.get('PORT', '8000')}{path}", json.dumps(body).encode(),
                               {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))


def vllm(data, ids_path, names):
    msgs = json.loads(open(data).readline())["messages"][:6]
    ids = post("/tokenize", {"model": BASE, "messages": msgs, "add_generation_prompt": False})["tokens"]
    json.dump(ids, open(ids_path, "w"))
    for m in [BASE] + names:
        runs = []
        for _ in range(3):
            d = post("/v1/completions", {"model": m, "prompt": ids, "max_tokens": 1, "temperature": 0,
                                         "echo": True, "logprobs": 1})
            runs.append(d["choices"][0]["logprobs"]["token_logprobs"][1:len(ids)])
        key = "base" if m == BASE else m
        json.dump(runs, open(f"{ids_path}.vllm.{key}.json", "w"))
        print(f"RESULT vllm {m}: tokens={len(ids)} mean_logprob (3 runs) = "
              + ", ".join(f"{sum(r) / len(r):.5f}" for r in runs))


def hf(ids_path, adapter, ablate):
    import torch
    from transformers import AutoModelForCausalLM
    from peft import PeftModel
    ids = torch.tensor(json.load(open(ids_path)))[None].cuda()
    model = AutoModelForCausalLM.from_pretrained(os.environ.get("MTU_MODEL_DIR", "/root/autodl-tmp/models/Qwen3.5-4B"),
                                                 dtype=torch.bfloat16,
                                                 device_map={"": 0}).eval()

    def run(m, name):
        with torch.no_grad():
            logits = m(input_ids=ids, use_cache=False).logits[0, :-1]
            lp = torch.cat([torch.log_softmax(c.float(), -1).gather(1, t[:, None])[:, 0]
                            for c, t in zip(logits.split(1024), ids[0, 1:].split(1024))])
        json.dump(lp.tolist(), open(f"{ids_path}.hf.{name}.json", "w"))
        print(f"RESULT hf {name}: tokens={ids.shape[1]} mean_logprob={lp.mean().item():.5f}")

    run(model, "base")
    pm = PeftModel.from_pretrained(model, adapter).eval()
    run(pm, "adapter")
    if ablate:  # zero one module group's LoRA at a time
        for grp in ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj", "mlp", "self_attn"]:
            ps = [p for n, p in pm.named_parameters() if f".{grp}." in n and "lora_B" in n]
            assert ps, grp
            old = [p.detach().clone() for p in ps]
            for p in ps:
                p.data.zero_()
            run(pm, f"without-{grp}")
            for p, o in zip(ps, old):
                p.data.copy_(o)


def compare(ids_path, name):
    def mad(a, b):
        return sum(abs(x - y) for x, y in zip(a, b)) / len(a)
    for key in ["base", name]:
        runs = json.load(open(f"{ids_path}.vllm.{key}.json"))
        print(f"== vLLM {key}: run-to-run mean|diff| = {mad(runs[0], runs[1]):.5f}")
        for f in sorted(glob.glob(f"{ids_path}.hf.*.json")):
            ref = json.load(open(f))
            tag = f.rsplit(".hf.", 1)[1][:-5]
            print(f"   vs HF {tag:22s} mean|diff| = " + ", ".join(f"{mad(r, ref):.5f}" for r in runs))


MATCH_TOL = 1e-2  # |mean logprob: vLLM adapter - HF adapter|, every run
MIN_GAP = 3e-2    # |mean logprob: vLLM adapter - vLLM base|, every run ("clearly differs from base")


def verdict(ids_path, name, out):
    def load(tag):
        return json.load(open(f"{ids_path}.{tag}.json"))

    def mean(x):
        return sum(x) / len(x)
    v_ad = [mean(r) for r in load(f"vllm.{name}")]
    v_base = [mean(r) for r in load("vllm.base")]
    h_ad, h_base = mean(load("hf.adapter")), mean(load("hf.base"))
    match = max(abs(v - h_ad) for v in v_ad)
    gap = min(abs(v - v_base[0]) for v in v_ad)
    ok = match <= MATCH_TOL and gap >= MIN_GAP and abs(v_base[0] - h_base) <= MATCH_TOL
    res = {"pass": ok, "tokens": len(load("hf.adapter")) + 1, "hf_base": h_base, "hf_adapter": h_ad,
           "vllm_base": v_base[0], "vllm_adapter_runs": v_ad, "max_abs_vllm_minus_hf": match,
           "min_abs_adapter_minus_base": gap, "match_tol": MATCH_TOL, "min_gap": MIN_GAP}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res))
    print("ADAPTER CHECK", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "vllm":
        vllm(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif mode == "hf":
        hf(sys.argv[2], sys.argv[3], "--ablate" in sys.argv)
    elif mode == "compare":
        compare(sys.argv[2], sys.argv[3])
    elif mode == "verdict":
        verdict(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        sys.exit(__doc__)
