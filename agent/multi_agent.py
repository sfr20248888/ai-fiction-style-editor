"""多 Agent 编排（小范围对比用，默认关闭）。

角色：
- 润色执行 Agent：现有 node_draft / node_repair，以及这里的目标修订节点；
- 风格审稿 Agent：只按文风卡 7 维打分、提最弱项意见，不改写正文；
- 连贯性审稿 Agent：只查人名/地名/设定/情节是否保真、是否与上文矛盾，不改写正文；
- 总管 Supervisor：确定性汇总两份审稿报告，决定是否触发一次定向修订，并记录决策。

控制约束：
- 只允许 1 轮定向修订，之后进入原有确定性门禁与修复流程，避免无限循环；
- 每个 Agent 调用都走现有预算/用量记账与事件表；
- 默认关闭，只有 config.multi_agent=True 时才启用。
"""

import json
import re
import time
from typing import Any, Dict, List, Optional

from retrieval_utils import system_panel_lines

REVIEW_DIMENSIONS = ("用词", "句式", "语气", "叙事", "对话", "修辞", "节奏与排版")

STYLE_CRITIC_SYSTEM = (
    "你是风格审稿 Agent。只按目标文风卡给当前稿打分和提修改意见，不重写正文。只输出 JSON 对象。"
)
CONTINUITY_CRITIC_SYSTEM = (
    "你是连贯性与保真审稿 Agent。只检查人名、地名、设定、情节是否保真、是否与上文矛盾，不重写正文。只输出 JSON 对象。"
)


def _parse_json_object(raw: str) -> Dict[str, Any]:
    text = str(raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        data = json.loads(text[start:end + 1])
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _normalize_issues(raw_issues: Any) -> List[Dict[str, Any]]:
    issues: List[Dict[str, Any]] = []
    if not isinstance(raw_issues, list):
        return issues
    for item in raw_issues:
        if not isinstance(item, dict):
            continue
        message = str(item.get("message") or item.get("problem") or "").strip()
        suggestion = str(item.get("suggestion") or item.get("fix") or "").strip()
        if not message and not suggestion:
            continue
        severity = str(item.get("severity") or "warning").strip().lower()
        if severity not in ("blocker", "major", "warning", "info"):
            severity = "warning"
        issues.append({
            "type": str(item.get("type") or item.get("dimension") or "other").strip() or "other",
            "severity": severity,
            "message": message,
            "evidence": str(item.get("evidence") or "").strip(),
            "suggestion": suggestion,
        })
    return issues


def _build_style_critic_prompt(runtime: Any, state: Any) -> str:
    style_line, keyword_line, fusion_guidance = runtime._style_prompt_parts(state)
    dimensions = "、".join(REVIEW_DIMENSIONS)
    return f"""请按目标文风卡审查【当前稿】，只打分和提意见，不要改写正文。

{style_line}
{keyword_line}{fusion_guidance}【审稿要求】
1. 按文风卡 7 个维度打 1~10 分（10 分最符合）：{dimensions}；原文没有对话或没有修辞空间的段落，按中性分处理，不要把它选为最弱。
2. 找出最弱 1~2 个适用维度，指出具体问题并给最小修改建议，不要重写整段。
3. 只评价写法是否符合文风卡，不评价剧情好坏。
4. 只输出一个 JSON 对象，不要代码围栏：
{{"scores": {{"用词": 0, "句式": 0, "语气": 0, "叙事": 0, "对话": 0, "修辞": 0, "节奏与排版": 0}}, "weakest": ["最弱维度1", "最弱维度2"], "issues": [{{"dimension": "用词", "severity": "warning|major", "problem": "具体问题", "suggestion": "具体修改建议"}}]}}

【原文】
{state.source_text}

【当前稿】
{state.draft}
"""


def _build_continuity_critic_prompt(runtime: Any, state: Any) -> str:
    context = str((state.constraints or {}).get("chapter_context") or "").strip()
    if len(context) > 160:
        context = context[:160] + "…"
    context_block = f"【上一段参考】\n{context}\n\n" if context else ""
    return f"""请检查【当前稿】是否忠实于【原文】、是否与【上一段参考】矛盾。只检查问题，不要改写正文。

【检查项】
1. 人名、地名、专有名词是否保留，指代是否清楚；
2. 是否新增原文没有的人物、地点、设定、关键情节或对白；
3. 是否与上一段参考在称呼、人物关系、地点、时间线上矛盾；
4. 人称视角是否与原文一致：原文叙述是第三人称时，当前稿叙述部分不得改成第一人称“我/我们/咱”，第一人称只能出现在引号对白里；原文是第一人称也不得改成第三人称；
5. 文风允许的修辞、夸张、内心吐槽不算新增剧情，不要误报。
只把真正影响连贯或原意的问题列出来，没有就给空数组。

只输出一个 JSON 对象，不要代码围栏：
{{"issues": [{{"type": "character|place|plot|setting|timeline|pov|other", "severity": "blocker|warning", "message": "问题描述", "evidence": "依据（原文/上文里的词句）", "suggestion": "修改建议"}}], "passed": true}}

{context_block}【原文】
{state.source_text}

【当前稿】
{state.draft}
"""


def _collect_revision_issues(critique: Dict[str, Any]) -> List[Dict[str, Any]]:
    style_report = critique.get("style_critic") or {}
    continuity_report = critique.get("continuity_critic") or {}
    issues: List[Dict[str, Any]] = []
    for item in style_report.get("issues") or []:
        issues.append({
            "source": "风格审稿",
            "severity": item.get("severity") or "warning",
            "message": f"[{item.get('type') or '风格'}] {item.get('message') or ''}".strip(),
            "suggestion": item.get("suggestion") or "",
        })
    for item in continuity_report.get("issues") or []:
        if item.get("severity") not in ("blocker", "major"):
            continue
        issues.append({
            "source": "连贯性审稿",
            "severity": item.get("severity") or "blocker",
            "message": f"[{item.get('type') or '连贯'}] {item.get('message') or ''}".strip(),
            "suggestion": item.get("suggestion") or "",
        })
    return issues


def _build_revision_prompt(runtime: Any, state: Any, issues: List[Dict[str, Any]]) -> str:
    issue_lines = "\n".join(
        f"{index}. （{item.get('source')}）{item.get('message')}"
        + (f" → 建议：{item.get('suggestion')}" if item.get("suggestion") else "")
        for index, item in enumerate(issues, start=1)
    ) or "1. 未提供具体问题，请按审稿意见整体检查"
    style_line, keyword_line, fusion_guidance = runtime._style_prompt_parts(state)
    style_extra = "" if state.config.style in state.goal else f"{style_line}\n"
    chapter_context = runtime._chapter_context_block(state)
    source_chars = len(re.sub(r"\s+", "", state.source_text or ""))
    current_chars = len(re.sub(r"\s+", "", state.draft or ""))
    min_chars = int(source_chars * float(state.constraints.get("min_ratio")))
    max_chars = int(source_chars * float(state.constraints.get("max_ratio")))
    panel_notice = runtime._system_panel_notice(state)
    # 提示词开头与首稿保持同一段稳定前缀（目标 + 文风卡），便于命中 DeepSeek 前缀缓存
    return f"""目标：{state.goal}
{style_extra}{keyword_line}{fusion_guidance}
你是润色执行 Agent。请根据风格审稿与连贯性审稿的意见，对【当前稿】做「定向修订」，不要整段重写。

【审稿意见】
{issue_lines}

【修订要求】
1. 只改被指出的问题，其他合格句子尽量保留；不要为了修辞扩大改动范围；
2. 不得新增原文没有的对白、人物、地点、设定与情节；人名、地名、专有名词必须原样保留；
3. 字数硬上限：当前 {current_chars} 字，修订稿必须落在 {min_chars}~{max_chars} 字（原文 {source_chars} 字），宁可少加也不要超上限，超限会被打回重做；
4. 叙述保持原文人称：原文是第三人称时，叙述部分不得出现“我/咱”，第一人称只能出现在引号对白内；
5. 保留原文的问句/反问语气；心理/回忆保留“想起/想着”等框架；引号成对完整，不要把一个引号里的话拆到两段；
{panel_notice}6. 输出完整正文，不要解释、标题或代码围栏。

{chapter_context}【原文】
{state.source_text}

【当前稿】
{state.draft}
"""


def node_style_critic(runtime: Any, state: Any) -> Optional[str]:
    guarded = runtime._guard(state)
    if guarded:
        return guarded
    if not state.draft.strip():
        return "critique"
    prompt = _build_style_critic_prompt(runtime, state)
    state.spend_step()
    started = time.perf_counter()
    usage: Dict[str, Any] = {}
    raw = runtime.engine.call_deepseek(
        prompt,
        temperature=0.3,
        task_type="agent_style_critic",
        trace_id=state.run_id[:12],
        system=STYLE_CRITIC_SYSTEM,
        metadata={
            "baseline": "multi_agent",
            "agent": "style_critic",
            "style": state.config.style,
            "style_weights": state.config.style_weights,
        },
        usage_sink=usage,
        response_format={"type": "json_object"},
    )
    state.record_usage(usage)
    data = _parse_json_object(raw)
    raw_scores = data.get("scores") if isinstance(data.get("scores"), dict) else {}
    scores = {
        dim: raw_scores[dim]
        for dim in REVIEW_DIMENSIONS
        if isinstance(raw_scores.get(dim), (int, float))
    }
    raw_weakest = data.get("weakest") if isinstance(data.get("weakest"), list) else []
    weakest = [str(item).strip() for item in raw_weakest if str(item).strip()][:2]
    issues = _normalize_issues(data.get("issues"))
    report = {
        "scores": scores,
        "weakest": weakest,
        "issues": issues,
        "parse_fallback": not bool(data),
    }
    state.critique = {**(state.critique or {}), "style_critic": report}
    runtime.emit("style_critic.finished", {
        **report,
        "latency_ms": int((time.perf_counter() - started) * 1000),
        "total_tokens": state.usage.get("total_tokens"),
    })
    if runtime.verbose:
        print(f"      风格审稿 Agent：最弱 {weakest}，问题 {len(issues)} 条")
    return "continuity_critic"


def node_continuity_critic(runtime: Any, state: Any) -> Optional[str]:
    guarded = runtime._guard(state)
    if guarded:
        return guarded
    prompt = _build_continuity_critic_prompt(runtime, state)
    state.spend_step()
    started = time.perf_counter()
    usage: Dict[str, Any] = {}
    raw = runtime.engine.call_deepseek(
        prompt,
        temperature=0.2,
        task_type="agent_continuity_critic",
        trace_id=state.run_id[:12],
        system=CONTINUITY_CRITIC_SYSTEM,
        metadata={
            "baseline": "multi_agent",
            "agent": "continuity_critic",
            "style": state.config.style,
        },
        usage_sink=usage,
        response_format={"type": "json_object"},
    )
    state.record_usage(usage)
    data = _parse_json_object(raw)
    issues = _normalize_issues(data.get("issues"))
    # 确定性兜底：系统面板行必须保留；现有连贯性体检也并入报告
    if (state.constraints or {}).get("system_panel_notice"):
        missing = [line for line in system_panel_lines(state.source_text) if line not in state.draft]
        if missing:
            issues.append({
                "type": "system_panel",
                "severity": "blocker",
                "message": "系统提示/选项面板行被改写或删除",
                "evidence": "；".join(missing[:2]),
                "suggestion": "逐字原样保留所有【】面板行，只润色面板外的叙述文字",
            })
    existing_messages = {item.get("message") for item in issues}
    for item in runtime._coherence_failures(state.source_text, state.draft):
        message = item.get("message") or item.get("code") or ""
        if message and message not in existing_messages:
            issues.append({
                "type": item.get("code") or "coherence",
                "severity": item.get("severity") or "warning",
                "message": message,
                "evidence": "",
                "suggestion": item.get("fix") or "",
            })
            existing_messages.add(message)
    passed = not any(item.get("severity") == "blocker" for item in issues)
    report = {"issues": issues, "passed": passed, "parse_fallback": not bool(data)}
    state.critique = {**(state.critique or {}), "continuity_critic": report}
    runtime.emit("continuity_critic.finished", {
        **report,
        "latency_ms": int((time.perf_counter() - started) * 1000),
        "total_tokens": state.usage.get("total_tokens"),
    })
    if runtime.verbose:
        print(f"      连贯性审稿 Agent：问题 {len(issues)} 条，passed={passed}")
    return "supervisor"


def node_supervisor(runtime: Any, state: Any) -> Optional[str]:
    critique = state.critique or {}
    style_report = critique.get("style_critic") or {}
    continuity_report = critique.get("continuity_critic") or {}
    style_issues = style_report.get("issues") or []
    continuity_issues = continuity_report.get("issues") or []
    blockers = [item for item in continuity_issues if item.get("severity") == "blocker"]
    major_style = [item for item in style_issues if item.get("severity") in ("major", "blocker")]
    scores = style_report.get("scores") or {}
    weakest = style_report.get("weakest") or []
    weak_scores = [scores[dim] for dim in weakest if isinstance(scores.get(dim), (int, float))]
    low_score = bool(weak_scores) and min(weak_scores) <= 7
    used = bool((critique.get("multi_agent") or {}).get("multi_revision_used"))
    should_revise = (bool(blockers) or bool(major_style) or low_score) and not used and state.can_afford_step()
    issues = _collect_revision_issues(critique)
    decision = {
        "should_revise": should_revise,
        "reason": (
            "continuity_blocker" if blockers
            else "style_major" if major_style
            else "style_low_score" if low_score
            else "no_revision_needed"
        ),
        "weakest": weakest,
        "weak_scores": weak_scores,
        "blocker_count": len(blockers),
        "style_issue_count": len(style_issues),
        "issues": issues,
        "multi_revision_used": used,
    }
    state.critique["multi_agent"] = {**(critique.get("multi_agent") or {}), "supervisor": decision}
    runtime.emit("supervisor.decision", decision)
    if runtime.verbose:
        print(f"      总管：是否修订={should_revise}（{decision['reason']}）")
    return "multi_revision" if should_revise else "critique"


def node_multi_revision(runtime: Any, state: Any) -> Optional[str]:
    guarded = runtime._guard(state)
    if guarded:
        return guarded
    critique = state.critique or {}
    decision = (critique.get("multi_agent") or {}).get("supervisor") or {}
    issues = decision.get("issues") or []
    prompt = _build_revision_prompt(runtime, state, issues)
    system = runtime._build_system_prompt(state)
    state.previous_draft = state.draft
    state.spend_step()
    started = time.perf_counter()
    usage: Dict[str, Any] = {}
    raw = runtime.engine.call_deepseek(
        prompt,
        temperature=state.config.temperature,
        task_type="agent_multi_revision",
        trace_id=state.run_id[:12],
        system=system,
        metadata={
            "baseline": "multi_agent",
            "agent": "polisher_revision",
            "style": state.config.style,
            "issues": [item.get("message") for item in issues][:5],
        },
        usage_sink=usage,
    )
    state.record_usage(usage)
    state.attempts += 1
    revised = str(raw or "").strip()
    revised = re.sub(r"^```(?:text|markdown)?\s*", "", revised, flags=re.I)
    revised = re.sub(r"\s*```$", "", revised)
    revised = re.sub(r"^(润色后|修改后|结果)[:：]\s*", "", revised).strip()
    if revised:
        state.draft = revised
    state.critique["multi_agent"] = {
        **(critique.get("multi_agent") or {}),
        "multi_revision_used": True,
        "revision_issues": issues,
        "revision_changed": bool(revised),
    }
    runtime.emit("multi_agent.revision", {
        "issues": len(issues),
        "changed": bool(revised),
        "chars": len(re.sub(r"\s+", "", state.draft or "")),
        "latency_ms": int((time.perf_counter() - started) * 1000),
    })
    if runtime.verbose:
        print(f"      润色执行 Agent 定向修订：问题 {len(issues)} 条，已改动={bool(revised)}")
    return "critique"
