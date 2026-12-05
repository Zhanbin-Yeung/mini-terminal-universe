"""Download the skill_based corpus subset and Qwen3.5-4B; verify sizes against hub metadata."""
import os, sys
from huggingface_hub import HfApi, snapshot_download

ROOT = os.environ["MTU_ROOT"]
api = HfApi()

def verify(repo_type, repo, local):
    info = api.repo_info(repo, repo_type=repo_type, files_metadata=True)
    bad = 0
    for s in info.siblings:
        p = os.path.join(local, s.rfilename)
        if os.path.exists(p):
            if os.path.getsize(p) != s.size:
                print("SIZE MISMATCH", s.rfilename, os.path.getsize(p), s.size); bad += 1
    return bad

corpus_dir = f"{ROOT}/data/corpus"
snapshot_download("nvidia/Nemotron-Terminal-Corpus", repo_type="dataset",
                  allow_patterns=["synthetic_tasks/skill_based/*/*/data_filtered.parquet"],
                  local_dir=corpus_dir)
model_dir = os.environ.get("MTU_MODEL_DIR", "/root/autodl-tmp/models/Qwen3.5-4B")
snapshot_download("Qwen/Qwen3.5-4B", local_dir=model_dir)
b = verify("dataset", "nvidia/Nemotron-Terminal-Corpus", corpus_dir)
b += verify("model", "Qwen/Qwen3.5-4B", model_dir)
print("DONE mismatches:", b)
sys.exit(1 if b else 0)
