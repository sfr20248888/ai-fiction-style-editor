"""多 Agent 编排的单元测试（不调用真实模型）。"""

import json

from agent.runtime import AgentRuntime
from agent.state import AgentState, RunConfig
from agent.tools import resolve_constraints


CARD = """【用词】
特征：用词平实，口语和书面语自然搭配。
原文证据：他推开门，屋里的灯还亮着。
避免：堆砌网络热词或生僻雅词。

【招牌手法】
用细节和环境描写推动叙事，少用空泛评价。

【边界】
不得堆砌粗口、脏话或固定口头禅。
"""


class FakeEngine:
    def __init__(self):
        self.calls = []

    def build_system_role_section(self, role):
        return "【AI 角色定位】：你是资深网文写手，语言有画面感、叙事老练、擅设钩子。\n\n"

    def get_style_keywords(self, style, top_n=6):
        return []

    def get_style_profile_description(self, style):
        return ""

    def get_style_card(self, style):
        return CARD

    def call_deepseek(self, prompt, **kwargs):
        task_type = kwargs.get("task_type")
        self.calls.append(task_type)
        usage_sink = kwargs.get("usage_sink")
        if isinstance(usage_sink, dict):
            usage_sink.update({
                "llm_calls": 1,
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 120,
                "cost_usd": 0.001,
            })
        if task_type == "agent_draft":
            return "初稿：他低头看了看铁盒，心里有点犯嘀咕。"
        if task_type == "agent_style_critic":
            return json.dumps({
                "scores": {"用词": 6, "句式": 8, "语气": 6, "叙事": 8, "对话": 8, "修辞": 6, "节奏与排版": 8},
                "weakest": ["用词", "语气"],
                "issues": [
                    {"dimension": "语气", "severity": "major", "problem": "调侃口吻不足", "suggestion": "加一句内心吐槽"}
                ],
            }, ensure_ascii=False)
        if task_type == "agent_continuity_critic":
            return json.dumps({"issues": [], "passed": True}, ensure_ascii=False)
        if task_type == "agent_multi_revision":
            return "修订稿：他低头盯着铁盒，心里嘀咕：这破玩意儿真能换钱？"
        return "正文"


def _runtime():
    config = RunConfig(
        style="示例风格",
        polish_mode="normal",
        auto_approve=True,
        multi_agent=True,
        max_steps=10,
    ).normalize()
    return AgentRuntime(FakeEngine(), config, persist=False, verbose=False)


def _state(runtime, draft="初稿：他低头看了看铁盒。"):
    source = "他低头看了看铁盒，心里有点犯嘀咕。"
    state = AgentState(
        run_id="multi-test",
        goal="润色为【示例风格】，保持剧情人物",
        source_text=source,
        config=runtime.config,
        constraints=resolve_constraints("normal", source, {}, ""),
        draft=draft,
    )
    return state


def test_multi_agent_config_flag():
    assert RunConfig(multi_agent=True).normalize().multi_agent is True
    assert RunConfig().normalize().multi_agent is False


def test_multi_agent_nodes_flow_and_bounded_revision():
    runtime = _runtime()
    state = _state(runtime)
    assert runtime.node_draft(state) == "style_critic"
    assert runtime.node_style_critic(state) == "continuity_critic"
    style_report = state.critique["style_critic"]
    assert style_report["weakest"] == ["用词", "语气"]
    assert style_report["scores"]["语气"] == 6
    assert style_report["issues"][0]["severity"] == "major"

    assert runtime.node_continuity_critic(state) == "supervisor"
    continuity_report = state.critique["continuity_critic"]
    assert continuity_report["passed"] is True

    assert runtime.node_supervisor(state) == "multi_revision"
    decision = state.critique["multi_agent"]["supervisor"]
    assert decision["should_revise"] is True
    assert decision["reason"] in ("style_major", "style_low_score")

    assert runtime.node_multi_revision(state) == "critique"
    assert "修订稿" in state.draft
    assert state.critique["multi_agent"]["multi_revision_used"] is True

    # 只允许 1 轮定向修订，第二轮总管不再触发修订
    assert runtime.node_supervisor(state) == "critique"
    assert runtime.engine.calls == [
        "agent_draft",
        "agent_style_critic",
        "agent_continuity_critic",
        "agent_multi_revision",
    ]
    assert state.usage["total_tokens"] == 480


def test_multi_agent_supervisor_skips_when_no_issue():
    runtime = _runtime()
    state = _state(runtime)
    state.critique = {
        "style_critic": {
            "scores": {"用词": 9, "语气": 9},
            "weakest": ["用词", "语气"],
            "issues": [],
        },
        "continuity_critic": {"issues": [], "passed": True},
    }
    assert runtime.node_supervisor(state) == "critique"
    decision = state.critique["multi_agent"]["supervisor"]
    assert decision["should_revise"] is False
    assert decision["reason"] == "no_revision_needed"


def test_pov_shift_detected_but_dialogue_first_person_allowed():
    runtime = _runtime()
    source = "他爸把清单放下：“先看车，再看水。”"
    # 叙述部分出现第一人称 → 拦截
    bad = "他爸把清单放下，我在心里翻了个白眼：“先看车，再看水。”"
    codes = [item["code"] for item in runtime._coherence_failures(source, bad)]
    assert "pov_shift" in codes
    # 第一人称只在引号对白里 → 不误报
    good = "他爸把清单放下，慢悠悠道：“我先看车，再看水。”"
    codes_good = [item["code"] for item in runtime._coherence_failures(source, good)]
    assert "pov_shift" not in codes_good


def test_multi_agent_continuity_blocker_triggers_revision():
    runtime = _runtime()
    state = _state(runtime)
    state.critique = {
        "style_critic": {"scores": {}, "weakest": [], "issues": []},
        "continuity_critic": {
            "issues": [
                {"type": "character", "severity": "blocker", "message": "多出一个原文没有的人物", "suggestion": "删掉新增人物"}
            ],
            "passed": False,
        },
    }
    assert runtime.node_supervisor(state) == "multi_revision"
    decision = state.critique["multi_agent"]["supervisor"]
    assert decision["reason"] == "continuity_blocker"
