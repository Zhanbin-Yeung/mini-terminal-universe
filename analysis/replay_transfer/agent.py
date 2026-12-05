"""Replay agent: Terminus-2 driven by a recorded transcript instead of a model.

Fidelity analysis (it is run against ORIGINAL task environments), so it lives in analysis/, not pipeline/.

The agent is our teacher Terminus-2 subclass with its LLM swapped for `ReplayLLM`, which returns the
recorded assistant messages verbatim, one per call, in order. Everything else is Terminus-2's own code
path, exactly as in the live run:
- the same JSON parser, so a response Harbor rejected live (parse error) is rejected again and its commands
  are never executed, and the follow-up recorded response comes next, as it did live;
- the same tmux keystroke path (`send_keys`, `min_timeout_sec` = the recorded duration capped at 60 s),
  so heredocs, special keys (C-c, q) and pagers behave as they did live;
- the same task-complete double confirmation.
Live inter-step timing: before returning response i, ReplayLLM waits for the live request time of call i
(`api_request_times_msec` of the recorded trial), so a long-running command gets the same wall time before
the next keys arrive as it did live.

When the recording runs out before Terminus-2 finishes on its own (a live run that ended abnormally, or a
replay that diverged), the agent stops normally and the verifier runs, as it would after a live run.
Per-turn divergence is logged to <agent logs>/replay_log.json: how similar each replay observation is to
the live observation that followed the same recorded response.

Load with --agent-import-path analysis.replay_transfer.agent:ReplayTerminus2 and kwargs
    recording = path to the recorded trial's result.json
    latency   = "recorded" (default) | "none"
"""
from __future__ import annotations

import asyncio
import difflib
import json
import re
from pathlib import Path

from harbor.agents.terminus_2.terminus_2 import Terminus2Options
from harbor.llms.base import BaseLLM, LLMResponse
from harbor.models.metric import UsageInfo
from pydantic import Field

from pipeline.harbor_agents.mtu_terminus2 import MtuTeacherTerminus2


class ReplayExhausted(Exception):
    """The recording has no more assistant messages."""


_HOST = re.compile(r"@[0-9a-f]{12}:")                       # container hostname in the shell prompt
_LSDATE = re.compile(r"\b[A-Z][a-z]{2} [ \d]\d (?:\d\d:\d\d| \d{4})\b")  # ls -l mtime


def normalize(t: str) -> str:
    """Remove run-specific noise (hostname, ls timestamps) before comparing live and replay output."""
    return _LSDATE.sub("<DATE>", _HOST.sub("@<HOST>:", t))


def _similarity(a: str, b: str, cap: int = 20000) -> float:
    a, b = a[:cap], b[:cap]
    if a == b:
        return 1.0
    return round(difflib.SequenceMatcher(None, a, b, autojunk=True).ratio(), 4)


class ReplayLLM(BaseLLM):
    def __init__(self, messages: list[dict], latencies_ms: list[float], latency: str = "recorded"):
        super().__init__()
        self._asst = [m["content"] for m in messages if m["role"] == "assistant"]
        # live observation after assistant i = the user message right after it (None for the last one)
        self._live_obs = []
        for i, m in enumerate(messages):
            if m["role"] == "assistant":
                nxt = messages[i + 1] if i + 1 < len(messages) else None
                self._live_obs.append(nxt["content"] if nxt and nxt["role"] == "user" else None)
        self._lat = [float(x) / 1000.0 for x in latencies_ms]
        self._latency = latency
        self._i = 0
        self.log: list[dict] = []
        self.exhausted = False

    async def call(self, prompt: str, message_history=None, **kwargs) -> LLMResponse:
        i = self._i
        if i > 0:
            # `prompt` is the replay's observation after recorded response i-1
            live = self._live_obs[i - 1]
            rp, lv = normalize(prompt), None if live is None else normalize(live)
            self.log.append({"turn": i - 1, "obs_similarity": None if lv is None else _similarity(rp, lv),
                             "obs_exact": lv == rp, "replay_obs_len": len(prompt),
                             "live_obs_len": None if live is None else len(live)})
        if i >= len(self._asst):
            self.exhausted = True
            raise ReplayExhausted(f"recording exhausted after {i} responses")
        if self._latency == "recorded" and i < len(self._lat):
            await asyncio.sleep(min(self._lat[i], 600.0))
        self._i += 1
        return LLMResponse(content=self._asst[i], model_name="replay",
                           usage=UsageInfo(prompt_tokens=0, completion_tokens=0, cache_tokens=0, cost_usd=0.0))

    def get_model_context_limit(self) -> int:
        return 10 ** 9

    def get_model_output_limit(self) -> int | None:
        return None


class ReplayOptions(Terminus2Options):
    recording: str = Field(description="Recorded trial's result.json (all_messages + api_request_times_msec).")
    latency: str = Field(default="recorded", description="'recorded': wait the live request time per turn; 'none'.")


class ReplayTerminus2(MtuTeacherTerminus2):
    options_model = ReplayOptions

    def __init__(self, *args, **kwargs):
        # leave recording/latency in kwargs: Harbor validates them against ReplayOptions in super().__init__
        recording, latency = kwargs["recording"], kwargs.get("latency", "recorded")
        rec = json.loads(Path(recording).read_text())
        meta = (rec.get("agent_result") or {}).get("metadata") or {}
        msgs = meta.get("all_messages")
        if not msgs:
            raise ValueError(f"no all_messages in {recording}")
        self._replay_llm = ReplayLLM(msgs, meta.get("api_request_times_msec") or [], latency)
        self._recording_path = recording
        super().__init__(*args, **kwargs)

    def _init_llm(self, *args, **kwargs) -> BaseLLM:  # called from Terminus2.__init__
        return self._replay_llm

    async def run(self, instruction, environment, context) -> None:
        try:
            await super().run(instruction, environment, context)
        except ReplayExhausted:
            pass  # end like a finished live run: the verifier runs next
        finally:
            llm = self._replay_llm
            out = {"recording": self._recording_path, "n_recorded": len(llm._asst), "n_replayed": llm._i,
                   "exhausted": llm.exhausted, "turns": llm.log}
            try:
                (Path(self.logs_dir) / "replay_log.json").write_text(json.dumps(out))
            except OSError:
                pass
