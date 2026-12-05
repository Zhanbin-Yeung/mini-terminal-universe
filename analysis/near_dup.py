"""Near-duplicate strata on the 600 held-out tasks against the 1,092 training seeds
(analysis plan, amendment 2026-11-27, "Near-duplicate strata"). vm/eval/score.py reads the output for its strata.

    uv run --with pyarrow --with numpy --with scikit-learn --with scipy python -I analysis/near_dup.py

Method (the same as the first run's near-duplicate check), on these sets:
  held-out  data/sets/heldout.csv (round 1, 300) + runs/heldout_expand/round2_300.csv (round 2, 300), keyed by
            clean_dir (round 2 holds two different tasks named data_science_task_0200, easy__ and medium_shard2__)
  seeds     data/sets/train_seeds_v2.txt (1,092); text = the original task's instruction.md (its clean_dir from
            data/sets/seeds{,_reserve,_topup}.csv). For the 746 seeds that are in data/seed_rows/trajectories.parquet
            this is identical to the trajectory's verbatim task text (checked 746/746).
Similarities: TF-IDF word 1-2 gram cosine (word_cos, the stratifier), char 3-5 gram cosine, word 5-gram Jaccard;
one vocabulary fitted over held-out + seed texts. There is one seed pool.
Strata: tercile_within_domain (primary, decision 2026-11-25): mid-rank percentile of word_cos within the held-out
domain (pooled over subsets and rounds), cut at 1/3 and 2/3; the global tercile is kept as a secondary column.

Writes data/sets/heldout600_nearest_seed_v2.csv (+ .sha256). Analysis code (reads original task dirs), so it lives
outside pipeline/. shingles / jaccard_row / norm_ws are also used by analysis/heldout_round2.py.
"""
from __future__ import annotations

import csv
import hashlib
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SETS = ROOT / "data/sets"
HELD = [("round1", SETS / "heldout.csv"), ("round2", ROOT / "runs/heldout_expand/round2_300.csv")]
SEEDS = SETS / "train_seeds_v2.txt"
SEED_TABLES = ("seeds.csv", "seeds_reserve.csv", "seeds_topup.csv")
OUT = SETS / "heldout600_nearest_seed_v2.csv"
_TOK = re.compile(r"\w+")


def shingles(text: str, k: int = 5) -> frozenset:
    toks = _TOK.findall(text.lower())
    if len(toks) < k:
        return frozenset([" ".join(toks)]) if toks else frozenset()
    return frozenset(" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1))


def jaccard_row(a: frozenset, bs: list[frozenset]) -> np.ndarray:
    return np.array([len(a & b) / len(a | b) if (a or b) else 0.0 for b in bs])


def norm_ws(s: str) -> str:
    return " ".join(s.split()).lower()


def instruction(clean_dir: str) -> str:
    return (ROOT / "data/tasks/clean" / clean_dir / "instruction.md").read_text(encoding="utf-8").strip()


def load() -> tuple[list[dict], list[dict]]:
    held = []
    for rnd, path in HELD:
        for r in csv.DictReader(open(path, newline="")):
            held.append({"clean_dir": r["clean_dir"], "subset": r["subset"], "domain": r["domain"], "task": r["task"],
                         "round": rnd, "batch": r.get("batch", ""), "text": instruction(r["clean_dir"])})
    assert len({h["clean_dir"] for h in held}) == len(held), "duplicate held-out clean_dir"
    meta = {}
    for t in SEED_TABLES:
        for r in csv.DictReader(open(SETS / t, newline="")):
            meta.setdefault(r["trial_name"], r)
    seeds = []
    for s in SEEDS.read_text().split():
        r = meta[s]
        seeds.append({"trial_name": s, "clean_dir": r["clean_dir"], "subset": r["subset"], "domain": r["domain"],
                      "task": r["task"], "text": instruction(r["clean_dir"])})
    return held, seeds


def main() -> int:
    from scipy.stats import rankdata
    from sklearn.feature_extraction.text import TfidfVectorizer
    held, seeds = load()
    corpus = [r["text"] for r in held + seeds]
    word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True).fit(corpus)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, lowercase=True).fit(corpus)
    W = (word.transform([r["text"] for r in held]) @ word.transform([r["text"] for r in seeds]).T).toarray()
    C = (char.transform([r["text"] for r in held]) @ char.transform([r["text"] for r in seeds]).T).toarray()
    s_sh = [shingles(r["text"]) for r in seeds]
    J = np.vstack([jaccard_row(shingles(h["text"]), s_sh) for h in held])

    # exclusion sanity checks
    seed_keys = {(r["subset"], r["task"]) for r in seeds}
    seed_dirs = {r["clean_dir"] for r in seeds}
    seed_text = {norm_ws(r["text"]): r["clean_dir"] for r in seeds}
    anomalies = []
    for h in held:
        if (h["subset"], h["task"]) in seed_keys:
            anomalies.append(("key_overlap", h["clean_dir"]))
        if h["clean_dir"] in seed_dirs:
            anomalies.append(("clean_dir_overlap", h["clean_dir"]))
        if norm_ws(h["text"]) in seed_text:
            anomalies.append(("verbatim_instruction", h["clean_dir"], seed_text[norm_ws(h["text"])]))

    rows = []
    for i, h in enumerate(held):
        j, jc, jj = int(np.argmax(W[i])), int(np.argmax(C[i])), int(np.argmax(J[i]))
        rows.append({"heldout_clean_dir": h["clean_dir"], "heldout_subset": h["subset"], "heldout_domain": h["domain"],
                     "heldout_round": h["round"], "heldout_batch": h["batch"],
                     "nearest_seed": seeds[j]["trial_name"], "nearest_clean_dir": seeds[j]["clean_dir"],
                     "nearest_domain": seeds[j]["domain"],
                     "word_cos": round(float(W[i, j]), 4), "char_cos": round(float(C[i, j]), 4),
                     "jac5": round(float(J[i, j]), 4),
                     "max_char_cos": round(float(C[i, jc]), 4), "max_char_cos_clean_dir": seeds[jc]["clean_dir"],
                     "max_jac5": round(float(J[i, jj]), 4), "max_jac5_clean_dir": seeds[jj]["clean_dir"]})

    vals = np.array([r["word_cos"] for r in rows])
    q1, q2 = np.quantile(vals, [1 / 3, 2 / 3])
    for r in rows:
        r["tercile_global"] = 1 if r["word_cos"] <= q1 else (2 if r["word_cos"] <= q2 else 3)
    by_dom: dict[str, list[dict]] = {}
    for r in rows:
        by_dom.setdefault(r["heldout_domain"], []).append(r)
    for group in by_dom.values():
        ranks = rankdata([g["word_cos"] for g in group], method="average")
        for g, rk in zip(group, ranks):
            p = (rk - 0.5) / len(group)
            g["pct_within_domain"] = round(float(p), 4)
            g["tercile_within_domain"] = 1 if p < 1 / 3 else (2 if p < 2 / 3 else 3)

    with open(OUT, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
    (OUT.parent / (OUT.name + ".sha256")).write_text(f"{sha}  {OUT.name}\n")
    tw = [sum(r["tercile_within_domain"] == k for r in rows) for k in (1, 2, 3)]
    by_round = {rnd: [sum(r["tercile_within_domain"] == k for r in rows if r["heldout_round"] == rnd) for k in (1, 2, 3)]
                for rnd, _ in HELD}
    print(f"wrote {len(rows)} rows to {OUT.relative_to(ROOT)} sha256 {sha}")
    print(f"word_cos median {np.median(vals):.4f}; global cut points {q1:.4f}, {q2:.4f}")
    print(f"tercile_within_domain sizes {tw}; by round {by_round}")
    print("anomalies:", anomalies or "none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
