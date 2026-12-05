"""The SFT row format shared by every exporter: chat template, tokenizer, rejected-turn masking, length cap and the
loading of a Harbor trial's raw messages.

Used by pipeline/export_o_s.py, export_r1.py, export_o_capped.py, export_teacher_ref.py, pipeline/gate_arms.py and
pipeline/tests/test_export_sft.py.

Rules
- Training rows come from Harbor's raw chat messages, `result.json` -> `agent_result.metadata.all_messages`, used
  exactly as stored (raw Terminus-2 JSON in assistant turns). The ATIF `trajectory.json` is read only to count agent
  steps; its message fields are never used.
- A trial counts unless it was cancelled (CancelledError), ran out of API balance, never finished, or has no
  assistant turn. Timeouts and context-length errors count. No success filtering.
- Samples longer than MAX_TOKENS are cut after the last complete assistant turn that fits. Trailing non-assistant
  messages are always dropped, so every sample ends with an assistant turn.
- Assistant turns the harness rejected (the next user message is Terminus-2's output-limit or parse-error reply) get
  "train": false. They stay in the context but are excluded from the loss; the template drops their generation tags.
- S rows: strip_think() removes the leading <think>...</think> from every assistant turn.
"""
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_PATH = ROOT / "gpu/templates/mtu_qwen3.5.jinja"
TOKENIZER_ID = "Qwen/Qwen3.5-4B"
# The one length cap. Equals the student eval context (40,960) and gpu/sft/train.py's max length; train.py aborts
# on any example with len >= TRAIN_MAX_LENGTH, so samples are capped at TRAIN_MAX_LENGTH - 1.
TRAIN_MAX_LENGTH = 40960
MAX_TOKENS = TRAIN_MAX_LENGTH - 1
BALANCE_RE = re.compile(r"insufficient[_ ]balance|\b402\b|payment required", re.I)  # same as pipeline/harbor_jobs.py
# Terminus-2 replies that reject the previous assistant turn: nothing was executed (harbor terminus_2.py,
# _query_llm OutputLengthExceededError handler and _run_agent_loop parse-error branch). The lenient
# "Previous response had warnings:" reply means the turn was accepted, so that turn stays trained.
OVERFLOW_PREFIX = "ERROR!! NONE of the actions you just requested were performed because you exceeded"
PARSE_ERROR_PREFIX = "Previous response had parsing errors:\n"
REJECT_PREFIXES = (OVERFLOW_PREFIX, PARSE_ERROR_PREFIX)
SPECIAL_STRINGS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>")
HALF_P = 0.5  # the Single-WS / R1+ subset: envs with u_of(key) < 0.5 (pipeline/m3_subset.py)

# ---------------------------------------------------------------------------------------------- tokenizer


def tokenizer_dir() -> str:
    os.environ.setdefault("HF_HOME", str(ROOT / "data/hf"))
    from huggingface_hub import snapshot_download
    pats = ["tokenizer*", "vocab.json", "merges.txt", "special_tokens_map.json"]
    try:
        return snapshot_download(TOKENIZER_ID, allow_patterns=pats, local_files_only=True)
    except Exception:
        return snapshot_download(TOKENIZER_ID, allow_patterns=pats)


_TOK = None
TEMPLATE = TEMPLATE_PATH.read_text()


def get_tok():
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(tokenizer_dir())
    return _TOK


def render(msgs, gen=False, enable_thinking=None) -> str:
    kw = {} if enable_thinking is None else {"enable_thinking": enable_thinking}
    return get_tok().apply_chat_template(msgs, chat_template=TEMPLATE, tokenize=False, add_generation_prompt=gen, **kw)


def n_tokens(msgs) -> int:
    """Token count of the training sequence, tokenized the way TRL does (apply_chat_template, tokenize=True)."""
    return len(get_tok().apply_chat_template(msgs, chat_template=TEMPLATE, tokenize=True, return_dict=True)["input_ids"])


# ---------------------------------------------------------------------------------------------- format


def split_think(content: str):
    """(reasoning, content) exactly as the MTU template splits an assistant message."""
    if "</think>" in content:
        r = content.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
        c = content.split("</think>")[-1].lstrip("\n")
        return r.strip(), c.strip()
    return "", content.strip()


def expected_render(msgs) -> str:
    """The template's output, rebuilt independently in Python (user/assistant only, no system, no tools)."""
    out = []
    for m in msgs:
        if m["role"] == "user":
            out.append("<|im_start|>user\n" + m["content"].strip() + "<|im_end|>\n")
        elif m["role"] == "assistant":
            r, c = split_think(m["content"])
            out.append("<|im_start|>assistant\n<think>\n" + r + "\n</think>\n\n" + c + "<|im_end|>\n")
        else:
            raise ValueError(f"unexpected role {m['role']!r}")
    return "".join(out)


def strip_think(content: str) -> str:
    """S no-think variant: remove the leading '<think>...</think>' block and the newlines after it."""
    m = re.match(r"\s*<think>.*?</think>\n*", content, re.S)
    return content[m.end():] if m else content


def mark_rejected(msgs):
    """Flag assistant turns the harness rejected with "train": False (kept in context, excluded from the loss).

    Applied identically to every group. The flag is computed on the full trajectory, before truncation.
    """
    out = []
    for i, m in enumerate(msgs):
        m = {"role": m["role"], "content": m["content"]}
        if (m["role"] == "assistant" and i + 1 < len(msgs) and msgs[i + 1]["role"] == "user"
                and msgs[i + 1]["content"].startswith(REJECT_PREFIXES)):
            m["train"] = False
        out.append(m)
    return out


def supervised_tokens(msgs, use_flags=True) -> int:
    """Number of tokens in the assistant mask (what TRL trains on); use_flags=False ignores train=False."""
    if not use_flags:
        msgs = [{"role": m["role"], "content": m["content"]} for m in msgs]
    enc = get_tok().apply_chat_template(msgs, chat_template=TEMPLATE, tokenize=True, return_dict=True,
                                        return_assistant_tokens_mask=True)
    return sum(enc["assistant_masks"])


def body_problems(group: str, msgs) -> list[str]:
    """Content that the template would not render as intended, or that would tokenize as a special token."""
    probs = []
    for i, m in enumerate(msgs):
        c = m["content"]
        if not isinstance(c, str):
            probs.append(f"msg{i}:non_string_content")
            continue
        for s in SPECIAL_STRINGS:
            if s in c and not (m["role"] == "assistant" and group == "s_think" and s in ("<think>", "</think>")
                               and c.count(s) == 1):
                probs.append(f"msg{i}:{m['role']}:contains:{s}")
    return probs


# ---------------------------------------------------------------------------------------------- length


def fit(msgs):
    """Drop trailing non-assistant messages; truncate to MAX_TOKENS at the last complete assistant turn.

    Returns (msgs, n_tokens, n_tokens_full, truncated), or (None, None, n_tokens_full, None) when even the
    first assistant turn does not fit. Token counts of assistant-ending prefixes are monotone (prefix property).
    """
    ends = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
    msgs = msgs[: ends[-1] + 1]
    full = n_tokens(msgs)
    if full <= MAX_TOKENS:
        return msgs, full, full, False
    lo, hi, best = 0, len(ends) - 2, None  # the last end is known not to fit
    while lo <= hi:
        mid = (lo + hi) // 2
        n = n_tokens(msgs[: ends[mid] + 1])
        if n <= MAX_TOKENS:
            best, lo = (mid, n), mid + 1
        else:
            hi = mid - 1
    if best is None:
        return None, None, full, None
    return msgs[: ends[best[0]] + 1], best[1], full, True


def fit_job(job):
    """Pool worker: (group, seed, msgs) -> (group, seed, fitted msgs, n, n_full, truncated, render_ok, supervised)."""
    group, seed, msgs = job
    out, n, full, trunc = fit(msgs)
    ok_render = out is None or render(out) == expected_render(out)
    sup = (supervised_tokens(out), supervised_tokens(out, use_flags=False)) if out is not None else (0, 0)
    return group, seed, out, n, full, trunc, ok_render, sup


def pct(xs, q):
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))] if s else None


# ---------------------------------------------------------------------------------------------- trials


def load_trial(path: Path, clean2key: dict) -> dict:
    r = json.loads(path.read_text())
    task_path = (r.get("task_id") or {}).get("path", "")
    task = Path(task_path).name or r.get("task_name")
    key = clean2key.get(task, task)
    exc = r.get("exception_info") or {}
    d = path.parent.resolve()
    t = {"key": key, "path": str(d.relative_to(ROOT)) if d.is_relative_to(ROOT) else str(d),
         "task_dir_exists": (not task_path) or (ROOT / task_path if not Path(task_path).is_absolute() else Path(task_path)).exists(), "exc": exc.get("exception_type"),
         "started_at": r.get("started_at") or "", "reward": ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward")}
    if exc.get("exception_type") == "CancelledError":
        return {**t, "status": "cancelled"}
    if BALANCE_RE.search(exc.get("exception_message") or ""):
        return {**t, "status": "balance"}
    if not r.get("finished_at"):
        return {**t, "status": "unfinished"}
    msgs = ((r.get("agent_result") or {}).get("metadata") or {}).get("all_messages")
    if msgs is None:
        return {**t, "status": "no_messages"}
    extra_keys = sorted({k for m in msgs for k in m} - {"role", "content"})
    msgs = [{"role": m["role"], "content": m["content"]} for m in msgs]
    n_asst = sum(m["role"] == "assistant" for m in msgs)
    n_steps = None
    tj = path.parent / "agent/trajectory.json"
    if tj.exists():
        n_steps = sum(s.get("source") == "agent" for s in json.loads(tj.read_text()).get("steps", []))
    # assistant turns cut at the output-token limit: Terminus-2 answers them with OVERFLOW_PREFIX, ATIF has no step
    overflow = [i for i in range(len(msgs) - 1) if msgs[i]["role"] == "assistant" and msgs[i + 1]["role"] == "user"
                and msgs[i + 1]["content"].startswith(OVERFLOW_PREFIX)]
    t.update(messages=msgs, n_asst=n_asst, n_agent_steps=n_steps, extra_keys=extra_keys, overflow_turns=overflow,
             roles_ok=bool(msgs) and msgs[0]["role"] == "user" and all(
                 m["role"] == ("user" if i % 2 == 0 else "assistant") for i, m in enumerate(msgs)))
    t["status"] = "ok" if n_asst >= 1 else "no_assistant"
    return t
