"""5.4 风格审稿修订（初稿后按 7 维度打分、只改最弱 2 项）单元测试。"""

import json

from agent.runtime import AgentRuntime
from agent.state import AgentState, RunConfig


class FakeEngine:
    def __init__(self, response="初稿内容。"):
        self.response = response
        self.calls = []

    def get_style_keywords(self, style, top_n=6):
        return ["吐槽", "反差"]

    def get_style_profile_description(self, style):
        return "文风特征：对话多。"

    def get_style_card(self, style, allow_llm=True):
        return "【用词】\n特征：口语化。\n【节奏与排版】\n特征：段落短小。"

    def build_system_role_section(self, system_role):
        return "你是资深小说润色编辑。"

    def call_deepseek(self, prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        usage_sink = kwargs.get("usage_sink")
        if usage_sink is not None:
            usage_sink.update({
                "prompt_tokens": 800,
                "completion_tokens": 200,
                "total_tokens": 1000,
                "cost_usd": 0.0001,
                "llm_calls": 1,
            })
        return self.response


def _state(style_review=True, draft="初稿内容。"):
    config = RunConfig(style="示例风格", style_review=style_review, auto_approve=True).normalize()
    return AgentState(
        run_id="run_test",
        goal="测试",
        source_text="原文内容，有两个人说话。",
        config=config,
        constraints={"min_ratio": 0.7, "max_ratio": 1.8},
        draft=draft,
    )


REVIEW_JSON = json.dumps({
    "scores": {"用词": 8, "句式": 6, "语气": 7, "叙事": 7, "对话": 6, "修辞": 5, "节奏与排版": 4},
    "weakest": ["节奏与排版", "修辞"],
    "revised": "修订后的稿子。",
}, ensure_ascii=False)


def test_parse_review_response_json_and_fallback():
    parsed = AgentRuntime._parse_review_response(REVIEW_JSON)
    assert parsed["revised"] == "修订后的稿子。"
    assert parsed["weakest"] == ["节奏与排版", "修辞"]
    assert parsed["scores"]["节奏与排版"] == 4

    broken = '模型输出：{"scores": {"用词": 8}, "weakest": ["用词"], "revised": "只救正文。"'
    parsed = AgentRuntime._parse_review_response(broken)
    assert parsed["revised"] == "只救正文。"
    assert parsed["parse_fallback"] is True


def test_node_review_revises_draft_and_records_scores():
    engine = FakeEngine(REVIEW_JSON)
    runtime = AgentRuntime(engine, _state().config, persist=False, verbose=False)
    state = _state()
    assert runtime.node_review(state) == "critique"
    assert state.draft == "修订后的稿子。"
    assert state.critique["style_review"]["weakest"] == ["节奏与排版", "修辞"]
    assert state.critique["style_review"]["changed"] is True
    assert state.usage["llm_calls"] == 1
    prompt, kwargs = engine.calls[0]
    assert kwargs["task_type"] == "agent_style_review"
    assert kwargs["response_format"] == {"type": "json_object"}
    assert "用词" in prompt and "节奏与排版" in prompt
    assert any(event["type"] == "review.finished" for event in runtime.events)


def test_node_review_rejects_placeholder_leak_and_added_dialogue():
    placeholder_json = json.dumps({
        "scores": {},
        "weakest": [],
        "revised": "某人心里嘀咕，这话听着像修行秘籍的序言。",
    }, ensure_ascii=False)
    runtime = AgentRuntime(FakeEngine(placeholder_json), _state().config, persist=False, verbose=False)
    state = _state(draft="原初稿。")
    runtime.node_review(state)
    assert state.draft == "原初稿。"
    assert state.critique["style_review"]["rejected_reason"] == "placeholder_leak"

    dialogue_json = json.dumps({
        "scores": {},
        "weakest": [],
        "revised": "“又收破烂？”“收。”他头也不抬。",
    }, ensure_ascii=False)
    runtime2 = AgentRuntime(FakeEngine(dialogue_json), _state().config, persist=False, verbose=False)
    state2 = _state(draft="他家开了间旧货铺。")
    runtime2.node_review(state2)
    assert state2.draft == "他家开了间旧货铺。"
    assert state2.critique["style_review"]["rejected_reason"] == "added_dialogue"


def test_node_review_keeps_draft_when_parse_fails():
    engine = FakeEngine("模型没按 JSON 返回，只是一段解释")
    runtime = AgentRuntime(engine, _state().config, persist=False, verbose=False)
    state = _state(draft="原初稿。")
    assert runtime.node_review(state) == "critique"
    assert state.draft == "原初稿。"
    assert state.critique["style_review"]["changed"] is False
    assert state.critique["style_review"]["parse_fallback"] is True


def test_node_critique_keeps_style_review_info():
    runtime = AgentRuntime(FakeEngine(), _state().config, persist=False, verbose=False)
    state = _state(draft="修订后的稿子。")
    state.critique = {"style_review": {"weakest": ["节奏与排版"], "scores": {}}}
    runtime.node_critique(state)
    assert state.critique["style_review"]["weakest"] == ["节奏与排版"]


def test_node_draft_routes_to_review_only_when_enabled():
    enabled = _state(style_review=True, draft="")
    runtime_on = AgentRuntime(FakeEngine("初稿内容。"), enabled.config, persist=False, verbose=False)
    assert runtime_on.node_draft(enabled) == "review"

    disabled = _state(style_review=False, draft="")
    runtime_off = AgentRuntime(FakeEngine("初稿内容。"), disabled.config, persist=False, verbose=False)
    assert runtime_off.node_draft(disabled) == "critique"


def test_polish_config_carries_style_review_flag():
    from agent.assistant import _build_polish_config

    assert _build_polish_config("风格A", {}, "normal", None, {}).style_review is False
    assert _build_polish_config("风格A", {}, "normal", None, {}, style_review=True).style_review is True


def test_assistant_confirm_forwards_style_review(monkeypatch):
    import time

    from agent import assistant

    captured = {}

    def fake_execute(engine, tool, args, session_id=None, style_review=False, chapter_context=True):
        captured.update(tool=tool, style_review=style_review, chapter_context=chapter_context)
        return {"message": "ok"}

    monkeypatch.setattr(assistant, "execute_tool", fake_execute)
    assistant._pending_actions["sess_review_test"] = {
        "action_id": "act_review_1",
        "tool": "start_polish",
        "arguments": {},
        "style_review": True,
        "chapter_context": False,
        "created_at_ts": time.time(),
    }
    assistant.confirm(FakeEngine(), "sess_review_test", "act_review_1", True)
    assert captured == {"tool": "start_polish", "style_review": True, "chapter_context": False}


def test_assistant_filters_hidden_styles(monkeypatch):
    from agent import assistant

    monkeypatch.setattr(assistant, "db_get_hidden_styles", lambda: {"旧风格"})

    class Engine:
        def get_library_records(self):
            return [{"style_tag": "旧风格"}, {"style_tag": "示例风格"}]

        def get_all_styles(self):
            return ["旧风格", "示例风格"]

    assert assistant._style_counts(Engine()) == [{"name": "示例风格", "count": 1}]
    try:
        assistant._validate_polish_style(Engine(), "旧风格", {})
        raise AssertionError("应拒绝已停用风格")
    except ValueError as error:
        assert "已停用" in str(error)


def test_draft_prompt_and_validation_protect_system_panel(monkeypatch):
    from types import SimpleNamespace

    runtime = AgentRuntime(FakeEngine(), _state().config, persist=False, verbose=False)
    state = _state()
    state.source_text = "【叮！任务发布】\n张三愣了一下，随后继续往前走。"
    state.constraints["system_panel_notice"] = True
    assert "系统提示段保护" in runtime._build_draft_prompt(state)
    assert "系统提示段保护" in runtime._build_review_prompt(state)

    monkeypatch.setattr(
        runtime.tools,
        "call",
        lambda *args, **kwargs: SimpleNamespace(ok=True, data={"passed": True, "failures": [], "metrics": {}}),
    )
    state.draft = "任务提示被改写成了一句对白。"
    assert runtime.node_validate(state) == "repair"
    codes = [item["code"] for item in state.validation["failures"]]
    assert "system_panel_modified" in codes
