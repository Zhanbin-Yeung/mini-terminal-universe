"""Offline test: InlineThinkChat builds the message history we expect.

    vm/.venv-harbor/bin/python -m pytest -q pipeline/harbor_agents/test_mtu_terminus2.py
"""
import asyncio

from harbor.llms.base import LLMResponse

from pipeline.harbor_agents import mtu_terminus2 as m


class FakeLLM:
    def __init__(self):
        self.seen_histories = []

    async def call(self, prompt, message_history, **kwargs):
        self.seen_histories.append([dict(x) for x in message_history])
        n = len(self.seen_histories)
        return LLMResponse(content=f"C{n}", reasoning_content=f"R{n}")


def run_two_turns(interleaved):
    llm = FakeLLM()
    chat = m.InlineThinkChat(llm, interleaved_thinking=interleaved)
    asyncio.run(chat.chat("u1"))
    asyncio.run(chat.chat("u2"))
    return llm.seen_histories[1]


def test_student_history_has_inline_think():
    hist = run_two_turns(True)
    assert hist == [{"role": "user", "content": "u1"},
                    {"role": "assistant", "content": "<think>R1</think>C1"}]


def test_teacher_history_has_no_think():
    hist = run_two_turns(False)
    assert hist == [{"role": "user", "content": "u1"}, {"role": "assistant", "content": "C1"}]


def test_terminus2_uses_patched_chat_and_defaults():
    assert m._t2.Chat is m.InlineThinkChat
    import inspect
    s = inspect.signature(m.MtuStudentTerminus2.__init__).parameters
    t = inspect.signature(m.MtuTeacherTerminus2.__init__).parameters
    assert s["interleaved_thinking"].default is True and s["enable_summarize"].default is False
    assert t["interleaved_thinking"].default is False and t["enable_summarize"].default is False


def test_qwen_token_count_is_opt_in():
    import inspect
    for c in (m.MtuStudentTerminus2, m.MtuTeacherTerminus2):
        assert inspect.signature(c.__init__).parameters["qwen_token_count"].default is False
        assert c._qwen_token_count is False


def test_qwen_count_framing():
    msgs = [{"role": "user", "content": "hello world"}, {"role": "assistant", "content": "ok"}]
    tok = m.qwen_tokenizer()
    body = sum(len(tok.encode(x["content"], add_special_tokens=False).ids) for x in msgs)
    assert m.qwen_count(msgs) == body + 2 * m.PER_MESSAGE_TOKENS + m.GENERATION_PROMPT_TOKENS


def test_proactive_summarization_runs_three_subagent_calls(tmp_path):
    class LLM:
        def __init__(self):
            self.n = 0

        def get_model_context_limit(self):
            return 40960

        async def call(self, prompt, message_history=(), **kw):
            self.n += 1
            return LLMResponse(content=f"S{self.n}", reasoning_content=None)

    class Session:
        async def capture_pane(self, capture_entire=False):
            return "$ "

    a = m.MtuStudentTerminus2(logs_dir=tmp_path, model_name="hosted_vllm/o", api_base="http://127.0.0.1:1/v1",
                              enable_summarize=True, proactive_summarization_threshold=8000, qwen_token_count=True,
                              model_info={"max_input_tokens": 40960, "max_output_tokens": 40960,
                                          "input_cost_per_token": 0, "output_cost_per_token": 0})
    a._llm = LLM(); a._session_id = "s"
    chat = m.InlineThinkChat(a._llm, interleaved_thinking=True)
    chat._messages = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "x " * 34000}]
    assert 40960 - a._count_total_tokens(chat) < 8000
    handoff, refs = asyncio.run(a._check_proactive_summarization(chat, "task", Session()))
    assert a._llm.n == 3 and len(refs) == 3 and "S3" in handoff
    assert [x["role"] for x in chat.messages] == ["user", "user", "assistant"]
    chat._messages = [{"role": "user", "content": "task"}]
    assert asyncio.run(a._check_proactive_summarization(chat, "task", Session())) is None


def test_harbor_accepts_qwen_token_count_option():
    # Harbor validates trial kwargs against options_model with extra keys forbidden (live failure 2026-11-26)
    for c in (m.MtuStudentTerminus2, m.MtuTeacherTerminus2):
        o = c.options_model.model_validate({"qwen_token_count": True, "enable_summarize": True,
                                            "proactive_summarization_threshold": 8000})
        assert o.qwen_token_count is True


def test_teacher_saves_history_dropped_by_summarization_and_unwind(tmp_path):
    import json

    class LLM:
        def __init__(self):
            self.n = 0

        def get_model_context_limit(self):
            return 40960

        async def call(self, prompt, message_history=(), **kw):
            self.n += 1
            return LLMResponse(content=f"S{self.n}", reasoning_content=None)

    class Session:
        async def capture_pane(self, capture_entire=False):
            return "$ "

    a = m.MtuTeacherTerminus2(logs_dir=tmp_path, model_name="deepseek/deepseek-flash", enable_summarize=True,
                              proactive_summarization_threshold=8000, qwen_token_count=True,
                              model_info={"max_input_tokens": 40960, "max_output_tokens": 40960})
    a._llm = LLM(); a._session_id = "s"
    chat = m.InlineThinkChat(a._llm)
    full = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "x " * 34000}, {"role": "assistant", "content": "a2"}]
    chat._messages = list(full)
    a._unwind_messages_to_free_tokens(chat, target_free_tokens=4000)      # enough free: nothing dropped, no file
    assert not list(tmp_path.glob("mtu_segment-*"))
    assert asyncio.run(a._check_proactive_summarization(chat, "task", Session())) is not None
    a._unwind_messages_to_free_tokens(chat, target_free_tokens=40959)
    one, two = (json.loads(p.read_text()) for p in sorted(tmp_path.glob("mtu_segment-*"))
                if "-subagent-" not in p.name)
    assert one["event"] == "summarize" and one["messages"] == full and one["summarization_count"] == 1
    assert two["event"] == "unwind" and len(two["messages"]) == 3 and len(chat.messages) == 1
    assert not hasattr(m.MtuStudentTerminus2, "_save_segment")


def test_teacher_saves_subagent_calls_raw(tmp_path):
    import json

    class LLM:
        def __init__(self):
            self.calls = []

        def get_model_context_limit(self):
            return 40960

        async def call(self, prompt, message_history=(), **kw):
            self.calls.append((prompt, [dict(x) for x in message_history]))
            return LLMResponse(content=f"S{len(self.calls)}", reasoning_content=None)

    class Session:
        async def capture_pane(self, capture_entire=False):
            return "$ "

    a = m.MtuTeacherTerminus2(logs_dir=tmp_path, model_name="deepseek/deepseek-flash", enable_summarize=True,
                              proactive_summarization_threshold=8000, qwen_token_count=True,
                              model_info={"max_input_tokens": 40960, "max_output_tokens": 40960})
    a._llm = LLM(); a._session_id = "s"
    chat = m.InlineThinkChat(a._llm)
    full = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "x " * 34000}]
    chat._messages = list(full)
    handoff, _ = asyncio.run(a._check_proactive_summarization(chat, "task", Session()))
    recs = [json.loads(p.read_text()) for p in sorted(tmp_path.glob("mtu_segment-*"))]
    assert [r["event"] for r in recs] == ["subagent-summary", "subagent-questions", "subagent-answers", "summarize"]
    summ, ques, ans, seg = recs
    # each record is exactly what the LLM was sent and what it returned
    for r, (prompt, hist), out in zip((summ, ques, ans), a._llm.calls, ("S1", "S2", "S3")):
        assert r["prompt"] == prompt and r["message_history"] == hist and r["response"] == out
    assert summ["message_history"] == full and ques["message_history"] == []
    assert ans["message_history"] == full + [{"role": "user", "content": summ["prompt"]},
                                             {"role": "assistant", "content": "S1"}]
    assert seg["messages"] == full and all(r["summarization_count"] == 1 for r in recs)
    # the handoff state the main agent continues from
    assert chat.messages == [full[0], {"role": "user", "content": ques["prompt"]}, {"role": "assistant", "content": "S2"}]
    assert handoff.startswith("Here are the answers the other agent provided.\n\nS3\n\n")
    assert not hasattr(m.MtuStudentTerminus2, "_save_segment")
