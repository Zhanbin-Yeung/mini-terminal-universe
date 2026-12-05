"""Paired bootstrap of the held-out teacher-forced loss, from the per-row sums eval_loss.py saved (CPU only).

  .venv-train/bin/python -I gpu/sft/val_paired.py runs/eval_loss_teacher_ref [model ...] [--ref o_v2_s1]

A model is the stem of a <dir>/<model>.val.json file: `base` (required) or a run dir name; the default is base and
the five headline runs. Resamples the val rows (the same resample for every model) and recomputes each token-weighted loss. Reports loss
differences between adapters (the pairs in PAIRS whose two models are given), each adapter minus Base, and the
loss ratios (Base - X) / (Base - ref) for the models in RATIOS, with 95% percentile intervals. Writes <dir>/val_paired.json and <dir>/val_paired.md.
"""
import argparse, json, os

import numpy as np

SAMPLES, SEED = 10000, 20261126
O, R1, R1V, R1PLUS, S = "o_v2_s1", "r1_v2_s1", "r1v_v2_s1", "r1plus_v2_s1", "s_nothink_v2_s1"
MODELS = ["base", O, R1, R1V, R1PLUS, S]
PAIRS = [(R1, O), (R1V, O), (R1V, R1), (R1PLUS, R1)]
RATIOS = [R1, R1V, R1PLUS]  # S has a different teacher: no ratio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("models", nargs="*", default=MODELS)
    ap.add_argument("--ref", default=O, help="reference model of the loss ratios")
    args = ap.parse_args()
    d, models = args.dir, args.models
    if "base" not in models:
        ap.error("the models must include base")
    adapters = [m for m in models if m != "base"]
    pairs = [(a, b) for a, b in PAIRS if a in adapters and b in adapters]
    ratios = [m for m in RATIOS if m in adapters and args.ref in adapters and m != args.ref]
    short = lambda m: m.removesuffix("_s1")
    res = {m: json.load(open(os.path.join(d, f"{m}.val.json"))) for m in models}
    key = lambda r: [(x["row"], x["supervised"]) for x in r["per_row"]]
    for m, r in res.items():
        assert r["sha256"] == res["base"]["sha256"] and key(r) == key(res["base"]), f"{m}: rows differ from base"
    tokens = np.array([x["supervised"] for x in res["base"]["per_row"]], float)
    n = len(tokens)
    sums = {m: np.array([x["loss_sum"] for x in r["per_row"]]) for m, r in res.items()}
    point = {m: s.sum() / tokens.sum() for m, s in sums.items()}
    assert all(abs(point[m] - res[m]["loss"]) < 1e-9 for m in res)
    idx = np.random.default_rng(SEED).integers(0, n, (SAMPLES, n))
    total = tokens[idx].sum(1)
    boot = {m: s[idx].sum(1) / total for m, s in sums.items()}

    def stat(f):
        lo, hi = np.percentile(f(boot), [2.5, 97.5])
        return {"estimate": float(f(point)), "ci95": [float(lo), float(hi)]}

    out = {"val_sha256": res["base"]["sha256"], "rows": n, "supervised_tokens": int(tokens.sum()), "samples": SAMPLES,
           "seed": SEED, "ref": args.ref, "loss": {m: float(v) for m, v in point.items()},
           "difference": {f"{a} - {b}": stat(lambda L: L[a] - L[b]) for a, b in pairs},
           "minus_base": {m: stat(lambda L: L[m] - L["base"]) for m in adapters},
           "ratio_to_ref": {m: stat(lambda L: (L["base"] - L[m]) / (L["base"] - L[args.ref])) for m in ratios}}
    json.dump(out, open(os.path.join(d, "val_paired.json"), "w"), indent=1)
    row = lambda k, v, f: f"| {k} | {v['estimate']:{f}} | [{v['ci95'][0]:{f}}, {v['ci95'][1]:{f}}] |"
    md = [f"Teacher-forced loss, {n} rows of {res['base']['file']} (sha256 {out['val_sha256'][:8]}), "
          f"{out['supervised_tokens']:,} supervised tokens. Paired bootstrap over rows, {SAMPLES:,} resamples, seed {SEED}. "
          "One training run per adapter: the intervals cover row sampling only, not training-seed variance.", "",
          "Loss: " + ", ".join(f"{short(m)} {out['loss'][m]:.4f}" for m in models), "",
          "| quantity | estimate | 95% CI |", "|---|---|---|"]
    md += [row(f"{short(a)} - {short(b)}", out["difference"][f"{a} - {b}"], "+.4f") for a, b in pairs]
    md += [row(f"{short(m)} - Base", v, "+.4f") for m, v in out["minus_base"].items()]
    md += [row(f"(Base - {short(m)}) / (Base - {short(args.ref)})", v, ".3f") for m, v in out["ratio_to_ref"].items()]
    open(os.path.join(d, "val_paired.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
