"""提示词 Token 压缩相关的单元测试。"""

from agent.runtime import AgentRuntime
from agent.state import AgentState, Evidence, RunConfig
from agent.tools import resolve_constraints


CARD = """【用词】
特征：用词平实，口语和书面语自然搭配。
原文证据：他推开门，屋里的灯还亮着。
避免：堆砌网络热词或生僻雅词。

【句式】
特征：长短句交替，长句铺陈后接短句收束。
原文证据：天色暗下来，街上的灯一盏盏亮了。
避免：通篇等长句或连续短句轰炸。

【语气】
特征：叙述平和自然，带一点轻松感。
原文证据：这事听起来有点麻烦。
避免：一本正经的抒情或说教腔。

【招牌手法】
用细节和环境描写推动叙事，少用空泛评价。

【边界】
保持自然表达，不得堆砌粗口、脏话或固定口头禅。
"""


class FakeEngine:
    def build_system_role_section(self, role):
        return "【AI 角色定位】：你是资深网文写手，语言有画面感、叙事老练、擅设钩子。\n\n"

    def get_style_keywords(self, style, top_n=6):
        return ["废话词甲", "废话词乙"]

    def get_style_profile_description(self, style):
        return "本风格画像：平均句长 20 字，对话占比 0.3。"

    def get_style_card(self, style):
        return CARD


def _runtime():
    config = RunConfig(style="示例风格", polish_mode="normal", auto_approve=True).normalize()
    return AgentRuntime(FakeEngine(), config, persist=False, verbose=False)


def test_style_prompt_uses_full_card_without_redundant_fields():
    runtime = _runtime()
    state = AgentState(
        run_id="t1",
        goal="润色为【示例风格】，保持剧情人物",
        source_text="他低头看了看铁盒。",
        config=runtime.config,
        constraints=resolve_constraints("normal", "他低头看了看铁盒。", {}, ""),
    )
    style_line, keyword_line, _ = runtime._style_prompt_parts(state)
    assert "示例风格" in style_line
    assert "【文风卡】" in keyword_line
    # 完整文风卡全文进入提示词：原文证据、避免项、招牌手法、边界都要在
    for piece in ("原文证据：他推开门，屋里的灯还亮着。", "避免：堆砌网络热词或生僻雅词。", "招牌手法", "【边界】"):
        assert piece in keyword_line
    # 有文风卡时不再重复风格词和画像描述
    assert "风格词：" not in keyword_line
    assert "本风格画像" not in keyword_line


def test_evidence_section_is_compactly_truncated():
    runtime = _runtime()
    state = AgentState(
        run_id="t2",
        goal="润色",
        source_text="原文",
        config=runtime.config,
        constraints={},
    )
    state.evidence = [
        Evidence(chunk_id=f"style:{i}", source="styles", style="示例风格", text="样" * 400, score=0.9)
        for i in range(4)
    ]
    section = runtime._evidence_section(state)
    assert section.count("[E") == 2
    assert "[E3]" not in section
    assert "样" * 171 not in section
    assert len(section) < 500


def test_system_prompt_keeps_rules_but_is_shorter():
    runtime = _runtime()
    state = AgentState(
        run_id="t3",
        goal="润色",
        source_text="他低头看了看铁盒。",
        config=runtime.config,
        constraints=resolve_constraints("normal", "他低头看了看铁盒。", {}, ""),
    )
    system = runtime._build_system_prompt(state)
    for phrase in ("实体：", "禁用套话", "改写：", "短句：", "新增：", "通顺原意", "【输出】"):
        assert phrase in system
    assert len(system) < 380


def test_no_short_paragraph_prompt_rule():
    runtime = _runtime()
    short_state = AgentState(
        run_id="t4",
        goal="润色",
        source_text="“背熟了，张三。”李四说道。",
        config=runtime.config,
        constraints=resolve_constraints("normal", "“背熟了，张三。”李四说道。", {}, ""),
    )
    assert "短段只微调/可原样" not in runtime._length_line(short_state)
