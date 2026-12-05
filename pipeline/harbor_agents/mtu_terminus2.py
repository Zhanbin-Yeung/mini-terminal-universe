"""Terminus-2 variants with the settings this project relies on.

Load in Harbor with `--agent-import-path pipeline.harbor_agents.mtu_terminus2:<Class>`.

- `MtuTeacherTerminus2`: teacher re-solves (O / R1 / R1+). Summarization is off and the
  history think is NOT sent back, which are Harbor's defaults (as NVIDIA likely used for S).
- `MtuStudentTerminus2`: student evaluation through vLLM. Summarization is off and the
  history think IS sent back, inline as `<think>R</think>C` in `content`.

Why inline: vLLM 0.32 drops an assistant-history field named `reasoning_content`; only
`reasoning` reaches the chat template. Our template (`gpu/templates/mtu_qwen3.5.jinja`)
splits the inline form back to exactly the training render, whatever the field name.
See docs/pitfalls.md (vLLM).

Eval summarization (2026-11-26, vm/eval/README.md): the eval passes `enable_summarize=True`,
`proactive_summarization_threshold=8000` (context 40,960, so Terminus-2 summarizes once fewer than
8,000 tokens are free, i.e. at 32,960 used) and `qwen_token_count=True`. Harbor counts context with
litellm's fallback tokenizer (cl100k), which undercounts Qwen3.5 by ~4-18% (median ~6% on b1
trajectories), so the threshold would fire near 35k real tokens. With `qwen_token_count=True` the
trigger and the overflow unwind count with the Qwen3.5 tokenizer instead (content tokens plus the
chat-template framing per message). Off by default, so teacher re-solves are unchanged.

History segments (teacher only, 2026-11-30): a summarization (and the overflow unwind before it) replaces the chat
history, so `all_messages` keeps only what follows the last cut. `MtuTeacherTerminus2` writes the history as it was
before each cut to `agent/mtu_segment-NN-<unwind|summarize>.json`, and each summarization subagent call (raw
message_history, prompt and response) to `agent/mtu_segment-NN-subagent-<summary|questions|answers>.json`; NN is one
counter in call order. Recording only: no request or history changes.
"""
from __future__ import annotations

import glob
import json
from functools import lru_cache
from pathlib import Path

from harbor.agents.terminus_2 import terminus_2 as _t2
from harbor.llms.chat import Chat
from pydantic import Field

ROOT = Path(__file__).resolve().parents[2]
QWEN_TOKENIZER_GLOB = "data/hf/hub/models--Qwen--Qwen3.5-4B/snapshots/*/tokenizer.json"
# '<|im_start|>' + role + '\n' ... '<|im_end|>' + '\n' per message (5 tokens), and the generation prompt
# '<|im_start|>assistant\n' plus the empty think block of a thinking-off render (8 tokens).
PER_MESSAGE_TOKENS = 5
GENERATION_PROMPT_TOKENS = 8


@lru_cache(maxsize=1)
def qwen_tokenizer():
    from tokenizers import Tokenizer
    paths = sorted(glob.glob(str(ROOT / QWEN_TOKENIZER_GLOB)))
    if not paths:
        raise FileNotFoundError(f"Qwen3.5 tokenizer not found under {ROOT / QWEN_TOKENIZER_GLOB}")
    return Tokenizer.from_file(paths[-1])


def qwen_count(messages) -> int:
    tok = qwen_tokenizer()
    n = GENERATION_PROMPT_TOKENS
    for x in messages:
        c = x.get("content") or ""
        if not isinstance(c, str):
            c = "".join(p.get("text", "") for p in c if isinstance(p, dict))
        n += PER_MESSAGE_TOKENS + len(tok.encode(c, add_special_tokens=False).ids)
    return n


class InlineThinkChat(Chat):
    """Behaves like `Chat`. With interleaved thinking on, it stores the reasoning inline."""

    async def chat(self, prompt, logging_path=None, **kwargs):
        response = await super().chat(prompt, logging_path=logging_path, **kwargs)
        if self._interleaved_thinking and self._messages:
            last = self._messages[-1]
            if last.get("role") == "assistant":
                reasoning = last.pop("reasoning_content", None)
                if reasoning:
                    last["content"] = f"<think>{reasoning}</think>{last.get('content') or ''}"
        return response


# Terminus2.run() builds its Chat through this module-level name. The swap is a no-op
# unless interleaved_thinking=True, so it is safe for every Terminus2 in this process.
_t2.Chat = InlineThinkChat


class MtuTerminus2Options(_t2.Terminus2Options):
    """Terminus-2 options plus ours. Harbor validates trial kwargs against `options_model` (extra keys forbidden)."""
    qwen_token_count: bool = Field(
        default=False,
        description="Count context with the Qwen3.5 tokenizer for summarization and overflow unwinding (eval only).",
    )


class _QwenCountMixin:
    """Count context with the Qwen3.5 tokenizer when qwen_token_count=True (eval only)."""
    _qwen_token_count = False

    def _count_total_tokens(self, chat) -> int:
        if self._qwen_token_count:
            return qwen_count(chat.messages)
        return super()._count_total_tokens(chat)


class _SegmentRecordMixin:
    """Save the chat history that a summarization or an overflow unwind is about to drop."""
    _segment_count = 0

    def _save_segment(self, event: str, messages: list) -> None:
        self._segment_count += 1
        path = self.logs_dir / f"mtu_segment-{self._segment_count:02d}-{event}.json"
        path.write_text(json.dumps({"event": event, "n_episodes": self._n_episodes,
                                    "summarization_count": self._summarization_count, "messages": messages}))

    # Both Harbor methods assign a new list to chat._messages, so `before` keeps the old history.
    def _unwind_messages_to_free_tokens(self, chat, *args, **kwargs) -> None:
        before = chat.messages
        super()._unwind_messages_to_free_tokens(chat, *args, **kwargs)
        if len(chat.messages) != len(before):
            self._save_segment("unwind", before)

    async def _summarize(self, chat, *args, **kwargs):
        before = chat.messages
        result = await super()._summarize(chat, *args, **kwargs)
        if chat.messages is not before:
            self._save_segment("summarize", before)
        return result

    # The summary / questions / answers calls of a handoff, raw (training rows supervise their outputs).
    async def _run_subagent(self, prompt, message_history, steps, session_id, agent_name, filename_suffix,
                            *args, **kwargs):
        history = json.loads(json.dumps(message_history))
        response, ref = await super()._run_subagent(prompt, message_history, steps, session_id, agent_name,
                                                    filename_suffix, *args, **kwargs)
        self._segment_count += 1
        path = self.logs_dir / f"mtu_segment-{self._segment_count:02d}-subagent-{filename_suffix}.json"
        path.write_text(json.dumps({"event": f"subagent-{filename_suffix}", "agent_name": agent_name,
                                    "n_episodes": self._n_episodes, "summarization_count": self._summarization_count,
                                    "message_history": history, "prompt": prompt, "response": response.content}))
        return response, ref


class MtuTeacherTerminus2(_SegmentRecordMixin, _QwenCountMixin, _t2.Terminus2):
    options_model = MtuTerminus2Options

    def __init__(self, *args, enable_summarize: bool = False, interleaved_thinking: bool = False,
                 qwen_token_count: bool = False, **kwargs):
        self._qwen_token_count = qwen_token_count
        if qwen_token_count:
            qwen_tokenizer()          # fail at setup, not mid-trial
        super().__init__(*args, enable_summarize=enable_summarize,
                         interleaved_thinking=interleaved_thinking, **kwargs)


class MtuStudentTerminus2(_QwenCountMixin, _t2.Terminus2):
    options_model = MtuTerminus2Options

    def __init__(self, *args, enable_summarize: bool = False, interleaved_thinking: bool = True,
                 qwen_token_count: bool = False, **kwargs):
        self._qwen_token_count = qwen_token_count
        if qwen_token_count:
            qwen_tokenizer()
        super().__init__(*args, enable_summarize=enable_summarize,
                         interleaved_thinking=interleaved_thinking, **kwargs)
