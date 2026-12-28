"""阶段 A 的原生 Agent loop（不使用 LangGraph）。

固定控制流：
    prepare → plan → research → draft → critique → validate
            → repair* → validate … → human_review → finalize

边界与取舍（写清楚，方便答辩时解释）：
- 阶段 A 的「工具调用」由 loop 按节点触发，不是让模型自由选工具；
  让模型自己决定调哪个工具、传什么参数，属于阶段 B/C 的事。
- 「决策」是确定性的：计划来自目标与约束拆解，critique 只做结构化体检，
  门禁失败才让模型定向修复；任何一步失败都有上限，不会无限循环。
- MAX_STEPS=8 只统计「有成本的动作用」：检索、分类、生成、修复；
  确定性校验不计步，避免门禁本身把预算吃光。
- MAX_REPAIRS=2，超过就交给人：状态置 waiting_human，由人批准或退回。
"""

import argparse
import json
import logging
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import RETRIEVAL_MIN_RELEVANCE, get_style_reference_k  # noqa: E402

from agent.state import (  # noqa: E402
    STATUS_CANCELLED,
    STATUS_FAILED,
    STATUS_RUNNING,
    STATUS_SUCCEEDED,
    STATUS_WAITING_HUMAN,
    AgentState,
    Evidence,
    RunConfig,
    new_run_id,
    style_goal_label,
    text_digest,
)
from agent.tools import (  # noqa: E402
    CREATIVITY_GUIDES,
    CREATIVITY_PRESETS,
    ToolRegistry,
    normalize_creativity_level,
    resolve_constraints,
)
from retrieval_utils import is_system_panel, system_panel_lines  # noqa: E402
from context_guard import (  # noqa: E402
    build_leak_message,
    extract_previous_context,
    find_context_leaks,
    leak_fix_instruction,
)
from work_memory import check_work_memory_contradictions  # noqa: E402

logger = logging.getLogger("agent.runtime")

DIALOGUE_RE = re.compile(r"[“\"]([^”\"]+)[”\"]")
QUOTE_SPAN_RE = re.compile(r"“[^”]*”|「[^」]*」|『[^』]*』|‘[^’]*’|\"[^\"]*\"")
NARRATION_FIRST_PERSON_RE = re.compile(r"[我咱俺]")
SENTENCE_SPLIT_RE = re.compile(r"[。！？!?]+")
CLAUSE_SPLIT_RE = re.compile(r"[，,。！？!?；;]+")
WHITESPACE_RE = re.compile(r"\s+")
REVIEW_DIMENSIONS = ("用词", "句式", "语气", "叙事", "对话", "修辞", "节奏与排版")
REVIEW_SYSTEM_PROMPT = "你是严格的风格审稿编辑。只输出一个合法 JSON 对象，不要解释、不要代码围栏。"


def _clean_output(raw: str) -> str:
    """去掉模型可能带回来的代码围栏与「润色后：」这类前缀。"""
    text = str(raw or "").strip()
    text = re.sub(r"^```(?:text|markdown)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)
    text = re.sub(r"^(润色后|修改后|结果)[:：]\s*", "", text)
    return text.strip()


def _preview(text: str, limit: int = 120) -> str:
    compact = WHITESPACE_RE.sub(" ", str(text or "")).strip()
    return compact if len(compact) <= limit else compact[:limit] + "…"


def _text_stats(text: str) -> Dict[str, Any]:
    """确定性文本体检：只报数字，不下风格结论。"""
    raw = str(text or "")
    compact = WHITESPACE_RE.sub("", raw)
    sentences = [item for item in SENTENCE_SPLIT_RE.split(compact) if item.strip()]
    clauses = [item for item in CLAUSE_SPLIT_RE.split(compact) if item.strip()]
    dialogue_chars = sum(len(item) for item in DIALOGUE_RE.findall(raw))
    return {
        "chars": len(compact),
        "sentences": len(sentences),
        "avg_sentence_length": round(len(compact) / len(sentences), 2) if sentences else 0.0,
        "dialogue_ratio": round(dialogue_chars / len(compact), 4) if compact else 0.0,
        "short_clause_ratio": round(
            sum(1 for item in clauses if len(item) <= 15) / len(clauses), 4
        ) if clauses else 0.0,
    }


class AgentRuntime:
    """一次运行 = 一个 AgentState + 一串事件。"""

    def __init__(self, engine, config: RunConfig, out_dir: Optional[Path] = None,
                 persist: bool = True, verbose: bool = True, pause_for_approval: bool = False):
        self.engine = engine
        self.config = config.normalize()
        self.tools = ToolRegistry(engine, self.config)
        self.out_dir = Path(out_dir) if out_dir else None
        self.persist = persist
        self.verbose = verbose
        self.pause_for_approval = bool(pause_for_approval)
        self.events: List[Dict[str, Any]] = []
        self._work_memory_cache: Dict[str, str] = {}
        self._work_memory_profile: Dict[str, Any] = {}
        self._seq = 0
        self._checkpoint_seq = 0
        self._db_available = bool(persist)
        self.runs_repo = None
        if self._db_available:
            try:
                from db import runs as runs_repo

                self.runs_repo = runs_repo
                runs_repo.ensure_agent_tables()
            except Exception as error:  # 数据库不可用时仍允许命令行跑通
                logger.warning("agent 事件表不可用，本次只保留内存事件：%s", error)
                self._db_available = False

    # ------------------------------------------------------------------ 事件

    def emit(self, event_type: str, payload: Optional[Dict[str, Any]] = None) -> None:
        payload = payload or {}
        seq: Optional[int] = None
        if self._db_available and self.runs_repo is not None:
            try:
                seq = self.runs_repo.append_event(self.run_id, event_type, payload)
            except Exception as error:
                logger.warning("agent_events 写入失败，后续只保留内存事件：%s", error)
                self._db_available = False
        if seq is None:
            self._seq += 1
            seq = self._seq
        else:
            self._seq = seq
        event = {
            "seq": seq,
            "type": event_type,
            "payload": payload,
            "at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        self.events.append(event)
        if self.verbose:
            detail = ""
            if event["payload"]:
                detail = " " + json.dumps(event["payload"], ensure_ascii=False, default=str)
            print(f"  [{event['seq']:02d}] {event_type}{detail}")

    # ------------------------------------------------------------------ 主循环

    def run(self, source_text: str, approve_fn: Optional[Callable[[AgentState], Dict[str, Any]]] = None,
            run_id: Optional[str] = None, resume: bool = False) -> AgentState:
        config = self.config
        state: Optional[AgentState] = None
        resume_node: Optional[str] = None
        checkpoint_seq = 0
        if resume and run_id and self._db_available and self.runs_repo is not None:
            try:
                checkpoint = self.runs_repo.load_latest_checkpoint(run_id)
            except Exception as error:
                logger.warning("checkpoint 读取失败，按新运行开始：%s", error)
                checkpoint = None
            if checkpoint:
                saved = AgentState.from_dict(checkpoint.get("state") or {})
                saved.run_id = run_id
                if not saved.source_text:
                    saved.source_text = str(source_text or "")
                saved.status = STATUS_RUNNING
                saved.error_code = None if saved.error_code in ("cancelled",) else saved.error_code
                state = saved
                resume_node = checkpoint.get("node") or "prepare"
                checkpoint_seq = int(checkpoint.get("seq") or 0)
        if state is None:
            state = AgentState(
                run_id=run_id or new_run_id(),
                goal=config.goal or f"润色为{style_goal_label(config.style, config.style_weights)}，保持剧情人物",
                source_text=str(source_text or ""),
                config=config,
                constraints=resolve_constraints(
                    config.polish_mode, source_text, config.constraints, config.creativity_level
                ),
                status=STATUS_RUNNING,
            )
        self.last_state = state
        self.run_id = state.run_id
        self._checkpoint_seq = checkpoint_seq

        if self._db_available and self.runs_repo is not None:
            try:
                self.runs_repo.create_run(
                    state.run_id,
                    goal=state.goal,
                    config=config.to_dict(),
                    input_hash=text_digest(state.source_text),
                    source_text=state.source_text,
                )
            except Exception as error:
                logger.warning("agent_runs 写入失败，本次只保留内存状态：%s", error)
                self._db_available = False
            else:
                self._update_status(state, STATUS_RUNNING)

        if is_system_panel(state.source_text):
            state.draft = state.source_text
            state.validation = {"passed": True, "failures": [], "metrics": {}}
            state.status = STATUS_SUCCEEDED
            self.emit("draft.created", {
                "attempt": 0,
                "chars": len(WHITESPACE_RE.sub("", state.draft)),
                "skipped": True,
                "reason": "system_panel",
            })
            self.emit("run.finished", {
                "status": state.status,
                "attempts": 0,
                "repairs": 0,
                "steps": 0,
                "validation_passed": True,
                "chars": len(WHITESPACE_RE.sub("", state.draft)),
                "usage": state.usage,
                "note": "系统提示/选项面板段落原样保留，不参与润色",
            })
            self._close(state)
            return state

        if system_panel_lines(state.source_text):
            state.constraints["system_panel_notice"] = True

        node = resume_node or "prepare"
        if resume_node:
            self.emit("run.resumed", {"from_node": resume_node, "checkpoint_seq": checkpoint_seq})
        while node:
            if self._db_available and self.runs_repo is not None:
                try:
                    if self.runs_repo.is_cancel_requested(state.run_id):
                        state.status = STATUS_CANCELLED
                        state.error_code = "cancelled"
                        state.error_message = "用户取消运行"
                        self.emit("run.cancelled", {"status": STATUS_CANCELLED})
                        break
                except Exception as error:
                    logger.warning("取消标记检查失败，继续运行：%s", error)
            handler = getattr(self, f"node_{node}", None)
            if handler is None:
                state.status = STATUS_FAILED
                state.error_code = "internal"
                state.error_message = f"未知节点：{node}"
                self.emit("run.failed", {"error_code": state.error_code, "error_message": state.error_message})
                break
            try:
                next_node = handler(state, approve_fn)
            except Exception as error:  # 任何异常都要落状态，不能把异常文案当正文
                from engine import DeepSeekError

                state.status = STATUS_FAILED
                state.error_code = "llm" if isinstance(error, DeepSeekError) else "internal"
                state.error_message = f"{type(error).__name__}: {error}"
                self.emit("run.failed", {"error_code": state.error_code, "error_message": state.error_message})
                break
            if self.pause_for_approval and next_node is None and state.status == STATUS_WAITING_HUMAN:
                self._save_checkpoint(state, "human_review")
                break
            node = next_node
            if node:
                self._save_checkpoint(state, node)

        self._close(state)
        return state

    def _save_checkpoint(self, state: AgentState, next_node: Optional[str]) -> None:
        if not self._db_available or self.runs_repo is None:
            return
        self._checkpoint_seq += 1
        try:
            self.runs_repo.save_checkpoint(
                state.run_id,
                self._checkpoint_seq,
                next_node,
                state.to_dict(include_source=True),
            )
        except Exception as error:
            logger.warning("checkpoint 写入失败，后续无法崩溃恢复：%s", error)

    def _update_status(self, state: AgentState, status: str) -> None:
        """把中途状态写进 agent_runs，供轮询接口看到 waiting_human。"""
        if not self._db_available or self.runs_repo is None:
            return
        try:
            self.runs_repo.update_run_status(state.run_id, status, state.error_code, state.error_message)
        except Exception as error:
            logger.warning("agent_runs 状态更新失败：%s", error)
            self._db_available = False

    def _close(self, state: AgentState) -> None:
        waiting = self.pause_for_approval and state.status == STATUS_WAITING_HUMAN
        if not waiting:
            state.finished_at = datetime.now().astimezone().isoformat(timespec="seconds")
        if self._db_available and self.runs_repo is not None:
            try:
                if waiting:
                    self._save_checkpoint(state, "human_review")
                    self.runs_repo.update_run_status(
                        state.run_id, STATUS_WAITING_HUMAN, state.error_code, state.error_message
                    )
                    self.runs_repo.release_run(state.run_id)
                else:
                    self._save_checkpoint(state, None)
                    self.runs_repo.finish_run(
                        state.run_id,
                        status=state.status,
                        error_code=state.error_code,
                        error_message=state.error_message,
                        token_in=int(state.usage.get("prompt_tokens") or 0),
                        token_out=int(state.usage.get("completion_tokens") or 0),
                        cost_usd=float(state.usage.get("cost_usd") or 0),
                    )
            except Exception as error:
                logger.warning("agent_runs 收口失败：%s", error)
                self._db_available = False
        if self.out_dir is not None:
            self._write_artifacts(state)
        self.tools.shutdown()

    # ------------------------------------------------------------------ 节点

    def node_prepare(self, state: AgentState, approve_fn=None) -> Optional[str]:
        if not state.source_text.strip():
            state.status = STATUS_FAILED
            state.error_code = "invalid_input"
            state.error_message = "原文为空，无法运行"
            self.emit("run.failed", {"error_code": state.error_code, "error_message": state.error_message})
            return None

        styles = self.engine.get_all_styles()
        fusion_styles = list((state.config.style_weights or {}).keys())
        missing_styles = [style for style in fusion_styles if style not in styles]
        if not missing_styles and state.config.style not in styles:
            missing_styles = [state.config.style]
        if missing_styles:
            state.status = STATUS_FAILED
            state.error_code = "style_not_found"
            state.error_message = (
                f"风格【{'、'.join(missing_styles)}】不在库内，可选：{'、'.join(styles)}"
            )
            self.emit("run.failed", {"error_code": state.error_code, "error_message": state.error_message})
            return None

        self.emit("run.started", {
            "goal": state.goal,
            "style": state.config.style,
            "style_weights": state.config.style_weights,
            "polish_mode": state.config.polish_mode,
            "source_chars": len(WHITESPACE_RE.sub("", state.source_text)),
            "max_steps": state.config.max_steps,
            "max_repairs": state.config.max_repairs,
            "budget_tokens": state.config.budget_tokens,
            "constraints": state.constraints,
        })
        return "plan"

    def node_plan(self, state: AgentState, approve_fn=None) -> Optional[str]:
        source = state.source_text.strip()
        queries = [source[:120]]
        tail = source[-120:]
        if len(source) > 160 and tail != queries[0]:
            queries.append(tail)

        state.plan = [
            "核对原文与目标风格，确定篇幅/实体/禁用词约束",
            f"按原文前后两段各检索一次{style_goal_label(state.config.style, state.config.style_weights)}参考片段",
            "生成受约束初稿（参考资料只提供节奏与手法）",
            "结构化自检：篇幅、句长、对话占比、通顺与语气/回忆框架",
            "确定性门禁：语义保真、照抄、实体、禁用词、语气与回忆框架",
            f"未通过则定向修复，最多 {state.config.max_repairs} 次",
            "人工批准后落盘导出",
        ]
        state.queries = queries
        self.emit("plan.created", {"plan": state.plan, "queries": [q[:40] for q in queries]})
        return "research"

    def node_research(self, state: AgentState, approve_fn=None) -> Optional[str]:
        guarded = self._guard(state)
        if guarded:
            return guarded

        for query in state.queries:
            if not state.can_afford_step():
                return self._budget_stop(state, "step_budget_exhausted")
            state.spend_step()
            self.emit("tool.started", {
                "tool": "search_style",
                "style": state.config.style,
                "style_weights": state.config.style_weights,
                "k": max(state.config.top_k, get_style_reference_k()),
            })
            result = self.tools.call("search_style", query=query, style=state.config.style, k=state.config.top_k)
            self.emit("tool.finished", {
                "tool": "search_style",
                "ok": result.ok,
                "latency_ms": result.latency_ms,
                "count": len(result.evidence),
                "error": result.error,
                "evidence": [
                    {"chunk_id": item.chunk_id, "score": item.score, "style": item.style}
                    for item in result.evidence
                ],
            })
            if self.verbose and result.evidence:
                for item in result.evidence:
                    print(f"        参考 {item.chunk_id} score={item.score}：{_preview(item.text, 60)}")
            if result.ok:
                self._merge_evidence(state, result.evidence)

        if state.config.memory_id:
            if not state.can_afford_step():
                return self._budget_stop(state, "step_budget_exhausted")
            state.spend_step()
            self.emit("tool.started", {"tool": "search_memory", "memory_id": state.config.memory_id})
            memory = self.tools.call("search_memory", query=state.source_text[:200], memory_id=state.config.memory_id)
            self.emit("tool.finished", {
                "tool": "search_memory",
                "ok": memory.ok,
                "latency_ms": memory.latency_ms,
                "count": len(memory.evidence),
                "error": memory.error,
                "evidence": [
                    {"chunk_id": item.chunk_id, "score": item.score, "reason": item.reason}
                    for item in memory.evidence
                ],
            })
            if memory.ok:
                self._merge_evidence(state, memory.evidence)

        # 分类器不再每段调用：段落风格推荐只在「分析段落」阶段使用，润色阶段以用户确认的风格为准。
        state.critique = {}

        if not state.evidence:
            self.emit("retrieval.empty", {"note": "无足够相关的参考片段，初稿将只依据原文与约束"})
        return "draft"

    def node_draft(self, state: AgentState, approve_fn=None) -> Optional[str]:
        guarded = self._guard(state)
        if guarded:
            return guarded

        prompt = self._build_draft_prompt(state)
        system = self._build_system_prompt(state)
        state.spend_step()
        started = time.perf_counter()
        usage: Dict[str, Any] = {}
        raw = self.engine.call_deepseek(
            prompt,
            temperature=state.config.temperature,
            task_type="agent_draft",
            trace_id=state.run_id[:12],
            system=system,
            metadata={
                "baseline": "agent",
                "node": "draft",
                "retrieval_mode": (
                    ("style_first" if getattr(self.engine, "get_retrieval_mode", lambda: "style")() == "style" else "hybrid_rrf")
                    if state.evidence else "none"
                ),
                "top_k": state.config.top_k,
                "evidence_count": len(state.evidence),
                "polish_mode": state.config.polish_mode,
                "quality_gate": state.config.quality_gate,
                "style": state.config.style,
                "style_weights": state.config.style_weights,
            },
            usage_sink=usage,
        )
        state.record_usage(usage)
        state.attempts += 1
        state.draft = _clean_output(raw)
        self.emit("draft.created", {
            "attempt": state.attempts,
            "chars": len(WHITESPACE_RE.sub("", state.draft)),
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "total_tokens": state.usage.get("total_tokens"),
        })
        if self.verbose:
            print(f"      初稿预览：{_preview(state.draft, 160)}")
        return "style_critic" if state.config.multi_agent else ("review" if state.config.style_review else "critique")

    @staticmethod
    def _parse_review_response(raw: str) -> Dict[str, Any]:
        """解析风格审稿返回的 JSON；整体解析失败时尽量只把 revised 字段救出来。"""
        text = str(raw or "").strip()
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
        text = re.sub(r"\s*```$", "", text)
        data = None
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            try:
                data = json.loads(text[start:end + 1])
            except ValueError:
                data = None
        if not isinstance(data, dict):
            match = re.search(r'"revised"\s*:\s*', text)
            if match:
                try:
                    revised, _ = json.JSONDecoder().raw_decode(text[match.end():])
                    if isinstance(revised, str):
                        return {"revised": revised, "scores": {}, "weakest": [], "parse_fallback": True}
                except ValueError:
                    pass
            return {"revised": "", "scores": {}, "weakest": [], "parse_fallback": True}

        raw_scores = data.get("scores") if isinstance(data.get("scores"), dict) else {}
        scores = {
            dim: raw_scores[dim]
            for dim in REVIEW_DIMENSIONS
            if isinstance(raw_scores.get(dim), (int, float))
        }
        raw_weakest = data.get("weakest") if isinstance(data.get("weakest"), list) else []
        weakest = [str(item).strip() for item in raw_weakest if str(item).strip()][:2]
        revised = data.get("revised") if isinstance(data.get("revised"), str) else ""
        return {"revised": revised.strip(), "scores": scores, "weakest": weakest}

    def node_review(self, state: AgentState, approve_fn=None) -> Optional[str]:
        """风格审稿修订：按文风卡 7 个维度打分，只改最弱 2 项，输出完整修订稿。"""
        guarded = self._guard(state)
        if guarded:
            return guarded
        if not state.draft.strip():
            return "critique"

        prompt = self._build_review_prompt(state)
        state.spend_step()
        started = time.perf_counter()
        usage: Dict[str, Any] = {}
        raw = self.engine.call_deepseek(
            prompt,
            temperature=state.config.temperature,
            task_type="agent_style_review",
            trace_id=state.run_id[:12],
            system=REVIEW_SYSTEM_PROMPT,
            metadata={
                "baseline": "agent",
                "node": "style_review",
                "style": state.config.style,
                "style_weights": state.config.style_weights,
            },
            usage_sink=usage,
            response_format={"type": "json_object"},
        )
        state.record_usage(usage)
        state.attempts += 1
        parsed = self._parse_review_response(raw)
        revised = _clean_output(parsed.get("revised") or "")
        rejected_reason = ""
        if revised:
            current_quotes = DIALOGUE_RE.findall(state.draft)
            revised_quotes = DIALOGUE_RE.findall(revised)
            current_quoted_chars = sum(len(item) for item in current_quotes)
            revised_quoted_chars = sum(len(item) for item in revised_quotes)
            current_chars = len(WHITESPACE_RE.sub("", state.draft))
            revised_chars = len(WHITESPACE_RE.sub("", revised))
            placeholders = ("某人", "某地")
            if (state.constraints or {}).get("system_panel_notice") and any(
                line not in revised for line in system_panel_lines(state.source_text)
            ):
                rejected_reason = "system_panel_modified"
            elif any(word in revised for word in placeholders) and not any(
                word in state.source_text for word in placeholders
            ):
                rejected_reason = "placeholder_leak"
            elif current_quotes and revised_quoted_chars > current_quoted_chars * 1.3 + 5:
                rejected_reason = "added_dialogue"
            elif not current_quotes and revised_quotes:
                rejected_reason = "added_dialogue"
            elif current_chars and revised_chars > int(current_chars * 1.15) + 12:
                # 审稿只做最小必要修订：超出当前稿 1.15 倍（留 12 字余量）直接拒收，防止硬加戏/扩写
                rejected_reason = "too_long"
        accepted = bool(revised) and not rejected_reason
        review = {
            "scores": parsed.get("scores") or {},
            "weakest": parsed.get("weakest") or [],
            "parse_fallback": bool(parsed.get("parse_fallback")),
            "revised_chars": len(WHITESPACE_RE.sub("", revised)),
            "changed": accepted and revised != state.draft,
            "rejected_reason": rejected_reason,
        }
        if accepted:
            state.previous_draft = state.draft
            state.draft = revised
        state.critique = {**(state.critique or {}), "style_review": review}
        self.emit("review.finished", {
            **review,
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "total_tokens": state.usage.get("total_tokens"),
        })
        if self.verbose:
            print(f"      风格审稿：最弱 {review['weakest']}，修订={review['changed']}")
        return "critique"

    # ---------------------------------------------------- 多 Agent 编排节点（默认关闭）

    def node_style_critic(self, state: AgentState, approve_fn=None) -> Optional[str]:
        from agent import multi_agent

        return multi_agent.node_style_critic(self, state)

    def node_continuity_critic(self, state: AgentState, approve_fn=None) -> Optional[str]:
        from agent import multi_agent

        return multi_agent.node_continuity_critic(self, state)

    def node_supervisor(self, state: AgentState, approve_fn=None) -> Optional[str]:
        from agent import multi_agent

        return multi_agent.node_supervisor(self, state)

    def node_multi_revision(self, state: AgentState, approve_fn=None) -> Optional[str]:
        from agent import multi_agent

        return multi_agent.node_multi_revision(self, state)

    def node_critique(self, state: AgentState, approve_fn=None) -> Optional[str]:
        original_stats = _text_stats(state.source_text)
        draft_stats = _text_stats(state.draft)
        ratio = round(draft_stats["chars"] / original_stats["chars"], 4) if original_stats["chars"] else 0.0
        issues = []

        if not state.draft.strip():
            issues.append({"type": "empty", "severity": "blocker", "message": "初稿为空"})
        if ratio and ratio > 1.8 and state.config.polish_mode == "normal":
            issues.append({"type": "length", "severity": "warning",
                           "message": f"初稿是原文的 {ratio} 倍，正常模式通常不该超过 1.8 倍"})
        if original_stats["dialogue_ratio"] and draft_stats["dialogue_ratio"] < original_stats["dialogue_ratio"] * 0.4:
            issues.append({"type": "dialogue", "severity": "warning",
                           "message": "对话占比大幅下降，注意别把人物对白改写成转述"})
        if original_stats["avg_sentence_length"] and draft_stats["avg_sentence_length"] > original_stats["avg_sentence_length"] * 2:
            issues.append({"type": "sentence", "severity": "warning",
                           "message": "平均句长翻倍，可能把短句拼成了长句"})
        for item in self._coherence_failures(state.source_text, state.draft):
            issues.append({
                "type": item["code"],
                "severity": item["severity"],
                "message": item["message"],
            })
        if not state.evidence:
            issues.append({"type": "retrieval", "severity": "info",
                           "message": "本次没有参考片段，风格只能靠提示词约束"})

        existing_critique = state.critique or {}
        state.critique = {
            "source_stats": original_stats,
            "draft_stats": draft_stats,
            "length_ratio": ratio,
            "issues": issues,
            "style_signal": existing_critique.get("source_style"),
        }
        for key in ("style_review", "style_critic", "continuity_critic", "multi_agent"):
            if existing_critique.get(key):
                state.critique[key] = existing_critique[key]
        self.emit("critique.created", {"length_ratio": ratio, "issues": issues})
        return "validate"

    def node_validate(self, state: AgentState, approve_fn=None) -> Optional[str]:
        result = self.tools.call(
            "validate",
            original_text=state.source_text,
            draft=state.draft,
            constraints=state.constraints,
            polish_mode=state.config.polish_mode,
            quality_gate=state.config.quality_gate,
            target_style=state.config.style,
        )
        if not result.ok:
            state.validation = {"passed": False, "failures": [
                {"code": "validator_error", "severity": "blocker", "message": result.error, "fix": "重试校验"}
            ]}
        else:
            state.validation = result.data

        failures = state.validation.get("failures")
        if not isinstance(failures, list):
            failures = []
            state.validation["failures"] = failures
        existing_codes = {item.get("code") for item in failures if isinstance(item, dict)}
        for item in self._coherence_failures(state.source_text, state.draft):
            if item["code"] not in existing_codes:
                failures.append(item)
                existing_codes.add(item["code"])
        if (state.constraints or {}).get("system_panel_notice"):
            missing_panel_lines = [
                line for line in system_panel_lines(state.source_text) if line not in state.draft
            ]
            if missing_panel_lines and "system_panel_modified" not in existing_codes:
                failures.append({
                    "code": "system_panel_modified",
                    "severity": "blocker",
                    "message": "原文的系统提示/选项面板行被改写、合并或删除",
                    "fix": "逐字原样保留所有【】系统提示/选项面板行，只润色面板外的叙述文字",
                })
                existing_codes.add("system_panel_modified")
        # 上下文串入确定性检查：润色稿不得包含上一段整句/长片段
        previous_context = extract_previous_context(state.constraints)
        if previous_context and "context_leak" not in existing_codes:
            leaks = find_context_leaks(state.source_text, state.draft, previous_context)
            if leaks:
                failures.append({
                    "code": "context_leak",
                    "severity": "blocker",
                    "message": build_leak_message(leaks),
                    "fix": leak_fix_instruction(),
                })
                existing_codes.add("context_leak")
        # 作品记忆简单矛盾检查：人物关系/称谓/已知地点被改写
        if state.config.memory_id and "memory_contradiction" not in existing_codes:
            profile = self._get_work_memory_profile()
            for issue in check_work_memory_contradictions(state.source_text, state.draft, profile):
                code = issue.get("code") or "memory_contradiction"
                if code in existing_codes:
                    continue
                failures.append({
                    "code": code,
                    "severity": "blocker",
                    "message": issue.get("message") or "与作品记忆不一致",
                    "fix": issue.get("fix") or "按原文与作品记忆保持一致",
                })
                existing_codes.add(code)
        if failures:
            state.validation["passed"] = False

        passed = bool(state.validation.get("passed"))
        self.emit("validation.passed" if passed else "validation.failed", {
            "failures": [item["code"] for item in state.validation.get("failures", [])],
            "metrics": state.validation.get("metrics"),
            "thresholds": state.validation.get("thresholds"),
        })
        if self.verbose:
            for item in state.validation.get("failures", []):
                print(f"        门禁：{item['code']} / {item['message']}")

        if passed:
            return "human_review"
        if state.repairs < state.config.max_repairs:
            return "repair"
        state.status = STATUS_WAITING_HUMAN
        state.error_code = "validation_failed"
        state.error_message = "修复次数用尽仍未通过门禁，等待人工决定"
        return "human_review"

    def node_repair(self, state: AgentState, approve_fn=None) -> Optional[str]:
        guarded = self._guard(state)
        if guarded:
            return guarded

        failures = (state.validation or {}).get("failures") or []
        state.previous_draft = state.draft
        prompt = self._build_repair_prompt(state, failures)
        # 与初稿共用同一段 system 前缀，修复调用也能命中前缀缓存
        system = self._build_system_prompt(state)
        state.spend_step()
        started = time.perf_counter()
        usage: Dict[str, Any] = {}
        raw = self.engine.call_deepseek(
            prompt,
            temperature=state.config.temperature,
            task_type="agent_repair",
            trace_id=state.run_id[:12],
            system=system,
            metadata={
                "baseline": "agent",
                "node": "repair",
                "repair_no": state.repairs + 1,
                "failures": [item["code"] for item in failures],
                "style": state.config.style,
                "style_weights": state.config.style_weights,
            },
            usage_sink=usage,
        )
        state.record_usage(usage)
        state.attempts += 1
        state.repairs += 1
        state.draft = _clean_output(raw)
        self.emit("repair.finished", {
            "repair_no": state.repairs,
            "failures": [item["code"] for item in failures],
            "chars": len(WHITESPACE_RE.sub("", state.draft)),
            "latency_ms": int((time.perf_counter() - started) * 1000),
        })
        if self.verbose:
            print(f"      修复稿预览：{_preview(state.draft, 160)}")
        return "validate"

    def node_human_review(self, state: AgentState, approve_fn=None) -> Optional[str]:
        passed = bool((state.validation or {}).get("passed"))
        if self.pause_for_approval and not state.config.auto_approve:
            decision = None
            if self._db_available and self.runs_repo is not None:
                try:
                    decision = self.runs_repo.take_approval(state.run_id)
                except Exception as error:
                    logger.warning("读取人工审批结果失败：%s", error)
            if decision is None:
                state.status = STATUS_WAITING_HUMAN
                self._update_status(state, STATUS_WAITING_HUMAN)
                self.emit("approval.required", {
                    "validation_passed": passed,
                    "failures": [item["code"] for item in (state.validation or {}).get("failures", [])],
                    "repairs": state.repairs,
                })
                return None
            state.status = STATUS_RUNNING
            self._update_status(state, STATUS_RUNNING)
        else:
            self._update_status(state, STATUS_WAITING_HUMAN)
            self.emit("approval.required", {
                "validation_passed": passed,
                "failures": [item["code"] for item in (state.validation or {}).get("failures", [])],
                "repairs": state.repairs,
            })
            if approve_fn is not None:
                decision = approve_fn(state) or {}
            elif state.config.auto_approve:
                decision = {"decision": "approve" if passed else "reject", "decided_by": "auto"}
            else:
                decision = {"decision": "approve" if passed else "reject", "decided_by": "default"}

        approved = str(decision.get("decision")) == "approve"
        state.approvals.append({
            "node": "human_review",
            "decision": "approve" if approved else "reject",
            "feedback": decision.get("feedback") or "",
            "decided_by": decision.get("decided_by") or "unknown",
            "decided_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        })
        self.emit("approval.decided", {"decision": state.approvals[-1]["decision"],
                                       "decided_by": state.approvals[-1]["decided_by"]})
        if not self.pause_for_approval or state.config.auto_approve:
            self._update_status(state, STATUS_RUNNING)

        if approved:
            state.error_code = None
            state.error_message = None
            return "finalize"

        feedback = str(decision.get("feedback") or "")
        budget_stop = str(state.error_code or "").endswith("budget_exhausted")
        if state.repairs < state.config.max_repairs and not budget_stop:
            if feedback:
                state.queries = [feedback[:120]]
            # 人工退回视为一次修复机会：把反馈并进门禁失败清单
            failures = list((state.validation or {}).get("failures") or [])
            if feedback:
                failures.append({
                    "code": "human_feedback",
                    "severity": "blocker",
                    "message": feedback,
                    "fix": "按人工反馈修改",
                })
            state.validation = {"passed": False, "failures": failures, "metrics": (state.validation or {}).get("metrics")}
            return "repair"

        # 无修复机会：自动模式/审批超时/队列模式下的退回直接判失败，交互同步模式停在等待人工，不假装成功
        if self.pause_for_approval:
            state.status = STATUS_FAILED
        else:
            state.status = STATUS_FAILED if decision.get("decided_by") in ("auto", "timeout") else STATUS_WAITING_HUMAN
        state.error_code = "approval_rejected"
        state.error_message = "退回且修复次数已用尽（或预算已耗尽）"
        return "finalize"

    def node_finalize(self, state: AgentState, approve_fn=None) -> Optional[str]:
        passed = bool((state.validation or {}).get("passed"))
        fatal = state.error_code in ("invalid_input", "style_not_found", "llm", "internal")
        approved = bool(state.approvals) and state.approvals[-1]["decision"] == "approve"

        if fatal:
            state.status = STATUS_FAILED
        elif approved:
            state.status = STATUS_SUCCEEDED
        elif state.status != STATUS_WAITING_HUMAN:
            state.status = STATUS_FAILED

        payload = {
            "status": state.status,
            "attempts": state.attempts,
            "repairs": state.repairs,
            "steps": state.steps,
            "validation_passed": passed,
            "chars": len(WHITESPACE_RE.sub("", state.draft)),
            "usage": state.usage,
        }
        if approved and not passed:
            payload["note"] = "人工批准了未通过门禁的稿子（人工覆盖）"
        if state.error_code:
            payload["error_code"] = state.error_code
        self.emit("run.finished", payload)
        return None

    # ------------------------------------------------------------------ 预算与证据

    def _guard(self, state: AgentState) -> Optional[str]:
        if state.budget_exhausted():
            return self._budget_stop(state, "token_budget_exhausted")
        if not state.can_afford_step():
            return self._budget_stop(state, "step_budget_exhausted")
        return None

    def _budget_stop(self, state: AgentState, code: str) -> str:
        state.status = STATUS_WAITING_HUMAN
        state.error_code = code
        state.error_message = "预算/步数用尽，停在人工审查，不静默继续"
        self.emit("budget.exhausted", {"error_code": code, "steps": state.steps,
                                       "total_tokens": state.usage.get("total_tokens")})
        return "human_review"

    @staticmethod
    def _merge_evidence(state: AgentState, evidence: List[Evidence]) -> None:
        seen = {item.chunk_id for item in state.evidence}
        for item in evidence:
            if item.chunk_id not in seen:
                state.evidence.append(item)
                seen.add(item.chunk_id)

    # ------------------------------------------------------------------ Prompt

    @staticmethod
    def _creativity_level(state: AgentState) -> str:
        constraints = state.constraints or {}
        level = constraints.get("creativity_level") or getattr(state.config, "creativity_level", "")
        return normalize_creativity_level(level)

    def _length_line(self, state: AgentState) -> str:
        source_chars = len(WHITESPACE_RE.sub("", state.source_text))
        min_ratio = float(state.constraints.get("min_ratio"))
        max_ratio = float(state.constraints.get("max_ratio"))
        return f"篇幅：{int(source_chars * min_ratio)}~{int(source_chars * max_ratio)}字（原文{source_chars}字）"

    def _fixed_constraint_lines(self, state: AgentState) -> List[str]:
        """与原文长度无关的固定约束（跨段落可缓存），供系统提示词复用。"""
        constraints = state.constraints
        entities = constraints.get("preserve_entities") or []
        forbidden = constraints.get("forbidden_terms")
        forbidden_text = "、".join(forbidden) if forbidden else "心中一紧、嘴角勾起、瞳孔一缩等"
        level = self._creativity_level(state)
        allowed_entities = [str(item) for item in (constraints.get("allowed_new_entities") or []) if str(item).strip()]
        allow_new_settings = bool(constraints.get("allow_new_settings"))
        if allow_new_settings:
            entity_rule = "可新增合理人物/设定，核心情节与人物关系不变"
        elif allowed_entities:
            allowed_text = "、".join(allowed_entities[:12])
            entity_rule = f"不新增人物/称谓/地名/器物；上文已有如{allowed_text}不算新增"
        else:
            entity_rule = "不新增人物/称谓/地名/器物"
        if level == "conservative":
            mode_line = "基本保留原句与细节，只改措辞、句式、节奏"
        elif level == "standard":
            mode_line = "可按文风卡使用风格性修辞，可小幅补动作/环境/感官细节，不新增情节、人物、设定"
        elif level == "bold":
            mode_line = "可按文风卡使用比喻/意象/心理吐槽/感官细节，核心情节、动作顺序、人物关系、必保实体不变"
        else:
            mode_line = {
                "normal": "保原意，按文风卡可扩写/用修辞，篇幅按区间",
                "expand": "可补感官/动作细节与风格修辞，不新增情节设定",
                "condense": "压缩冗余，保留核心动作，不超过原文85%",
            }.get(state.config.polish_mode, "保持原意")
        if level and state.config.polish_mode == "condense":
            mode_line = "当前为精简模式，先满足压缩后的字数区间，再兼顾档位要求；" + mode_line
        lines = [
            f"实体：保留{'、'.join(entities) if entities else '人名/地名/器物'}，{entity_rule}",
            f"禁用套话：{forbidden_text}",
            f"改写：{mode_line}；须改句式不只删虚词",
            "短句：约20字内（如短对白）以自然为先，可原样或微调",
            "新增：不新增情节、人物/关系/设定；可加修辞、内心吐槽、感官细节",
            "通顺原意：主谓完整、指代清楚、连贯；保留疑问/反问语气；心理/回忆保留“想着/想起”框架，不写成现实场景",
        ]
        if level:
            lines.append(CREATIVITY_GUIDES[level])
        return lines

    def _constraint_lines(self, state: AgentState) -> List[str]:
        return [self._length_line(state)] + self._fixed_constraint_lines(state)

    def _build_system_prompt(self, state: AgentState) -> str:
        """固定前缀（系统消息）：角色 + 与原文长度无关的规则 + 输出要求。

        同一章内各段落完全一致，放到 system 消息里，配合 DeepSeek 前缀缓存
        在后续段落命中缓存，降低重复计费。
        """
        role = str(self.engine.build_system_role_section(state.config.system_role) or "").strip()
        role = role.replace("【AI 角色定位】：", "").strip()
        if role.startswith("你是"):
            role = role[2:].strip()
        lines = "；".join(self._fixed_constraint_lines(state))
        return (
            f"{role}\n【规则】{lines}。\n"
            "【输出】只输出润色正文，无标题/解释/代码围栏。"
        )

    @staticmethod
    def _coherence_failures(source_text: str, draft: str) -> List[Dict[str, Any]]:
        """高置信度的通顺/原意约束检查：语气与回忆框架是否被改写丢失。"""
        source = str(source_text or "")
        output = str(draft or "")
        if not source.strip() or not output.strip():
            return []

        failures: List[Dict[str, Any]] = []
        source_questions = len(re.findall(r"[？?]", source))
        draft_questions = len(re.findall(r"[？?]", output))
        if source_questions and not draft_questions:
            failures.append({
                "code": "tone_shift",
                "severity": "blocker",
                "message": "原文带有问句/反问语气，润色稿没有任何问句，疑似被改成了陈述句",
                "fix": "保留原文的疑问或反问语气，不要改成肯定陈述或认命式断言，保持原意与情绪强度",
            })

        memory_markers = re.compile(r"想起|记起|回忆起|回忆|追忆|念起|(?<!没)想到")
        # 人称一致性：原文叙述没有第一人称时，润色稿叙述部分不得改成“我/咱”
        source_narration = QUOTE_SPAN_RE.sub("", source)
        draft_narration = QUOTE_SPAN_RE.sub("", output)
        if (not NARRATION_FIRST_PERSON_RE.search(source_narration)
                and NARRATION_FIRST_PERSON_RE.search(draft_narration)):
            failures.append({
                "code": "pov_shift",
                "severity": "blocker",
                "message": "原文叙述是第三人称，润色稿叙述部分出现第一人称（我/咱），人称视角跑偏",
                "fix": "叙述部分保持原文人称：第三人称用他/她/角色名，第一人称只能出现在引号对白内",
            })
        if memory_markers.search(source):
            frame_markers = (
                "想起", "记起", "回忆起", "回忆", "想到", "追忆", "念起",
                "浮现", "浮上", "浮起", "涌上", "涌来", "心头", "眼前",
                "仿佛", "好像", "梦里", "记忆中", "脑海里", "恍惚", "念头", "思绪",
                "心想", "想着",
            )
            if not any(marker in output for marker in frame_markers):
                failures.append({
                    "code": "frame_shift",
                    "severity": "blocker",
                    "message": "原文是“想起/回忆”的心理活动，润色稿丢失了回忆或心理框架，容易被读成现实场景",
                    "fix": "补回“想起/回忆起/脑海里/记忆中”等心理或回忆框架，不要把回忆内容改成正在发生的事实",
                })
        return failures

    @staticmethod
    def _clip_evidence_text(text: str, limit: int) -> str:
        compact = WHITESPACE_RE.sub("", str(text or ""))
        if len(compact) <= limit:
            return compact
        head = compact[:limit]
        cut = max(head.rfind("。"), head.rfind("！"), head.rfind("？"), head.rfind("；"))
        if cut >= max(40, limit // 2):
            return head[:cut + 1]
        return head

    def _evidence_section(self, state: AgentState, limit: int = 80, max_items: int = 2) -> str:
        if not state.evidence:
            level = self._creativity_level(state)
            if level == "bold":
                return "【样例】暂无样例；放开档可适度用比喻/意象/感官，但不得改核心情节、人物关系与必保实体，不新增人物设定。\n"
            if level == "standard":
                return "【样例】暂无样例；标准档可按文风卡用风格修辞，可小幅补动作/环境/感官细节，不新增情节、人物、设定。\n"
            return "【样例】暂无样例，只按原文与约束润色，不凭空添加情节、人物关系与设定。\n"
        lines = [
            "【样例】只学写法，勿改剧情、勿照抄人名地名情节。"
        ]
        for index, item in enumerate(state.evidence[:max_items], start=1):
            text = self._clip_evidence_text(item.text, limit)
            label = f"[E{index}]" if item.source == "styles" else f"[E{index}:{item.source}]"
            lines.append(f"{label}{text}")
        return "\n".join(lines) + "\n"

    def _chapter_context_block(self, state: AgentState, max_chars: int = 160) -> str:
        context = str((state.constraints or {}).get("chapter_context") or "").strip()
        if not context:
            return ""
        if len(context) > max_chars:
            context = context[:max_chars] + "…"
        if "不要为了衔接" not in context:
            context += (
                "\n衔接：仅核对人物/场景/称谓；禁止照抄上一段原句或长片段，不把上文写进输出；"
                "不加过渡词；不确定不补主语人名；只输出当前段。"
            )
        return context + "\n"

    def _get_work_memory_profile(self) -> Dict[str, Any]:
        """读取当前作品的结构化记忆（同一次运行内缓存）。"""
        memory_id = str(self.config.memory_id or "").strip()
        if not memory_id:
            return {}
        if memory_id in self._work_memory_profile:
            return self._work_memory_profile[memory_id]
        profile: Dict[str, Any] = {}
        getter = getattr(self.engine, "get_work_memory", None)
        if callable(getter):
            try:
                profile = getter(memory_id, refresh_if_missing=True) or {}
            except Exception as error:  # noqa: BLE001 记忆读取失败不阻塞润色
                logger.warning("读取作品记忆失败（%s）：%s", memory_id, error)
                profile = {}
        self._work_memory_profile[memory_id] = profile
        return profile

    def _work_memory_block(self, state: AgentState) -> str:
        memory_id = str(state.config.memory_id or "").strip()
        if not memory_id:
            return ""
        if memory_id in self._work_memory_cache:
            return self._work_memory_cache[memory_id]
        block = ""
        builder = getattr(self.engine, "build_work_memory_prompt", None)
        if callable(builder):
            try:
                block = str(builder(memory_id, query_text=state.source_text) or "").strip()
            except Exception as error:  # noqa: BLE001 作品记忆不可用不阻塞润色
                logger.warning("生成作品记忆提示失败（%s）：%s", memory_id, error)
                block = ""
        self._work_memory_cache[memory_id] = block
        return block

    def _style_prompt_parts(self, state: AgentState) -> tuple[str, str, str]:
        """返回 (目标风格行, 风格特征词行, 融合要求行)，单风格与多风格共用。"""
        weights = dict(state.config.style_weights or {})
        if len(weights) >= 2:
            desc = " 和 ".join(
                f"{int(round(float(weight) * 100))}%的【{style}】"
                for style, weight in weights.items()
                if float(weight) > 0
            )
            style_line = f"【目标风格】：复合风格（{desc}），主风格为【{state.config.style}】"
            feature_lines = []
            for style in weights:
                try:
                    keywords = self.engine.get_style_keywords(style, top_n=4) or []
                except Exception as error:
                    logger.warning("风格【%s】特征词获取失败：%s", style, error)
                    keywords = []
                parts = []
                if keywords:
                    parts.append(f"风格词：{'、'.join(keywords)}")
                profile_description = self._style_profile_description(style)
                if profile_description:
                    parts.append(profile_description)
                style_card = self._style_card(style)
                if style_card:
                    parts.append(f"文风说明书：{style_card}")
                if parts:
                    feature_lines.append(f"【{style}】" + "；".join(parts))
            keyword_line = "\n".join(feature_lines) + "\n" if feature_lines else ""
            if any("文风说明书：" in line for line in feature_lines):
                keyword_line += "注意：按文风说明书还原风格，可适度使用其招牌修辞（夸张、吐槽、反讽等）与内心活动；不要堆砌口头禅或粗口，不要新增剧情、人物关系与设定，篇幅按字数区间控制。\n"
            guidance = (
                "【融合要求】：按权重主次融合，突出主风格并融入其余特征；不得改变剧情人物。\n"
            )
            return style_line, keyword_line, guidance

        try:
            keywords = self.engine.get_style_keywords(state.config.style, top_n=6)
        except Exception as error:
            logger.warning("风格特征词获取失败：%s", error)
            keywords = []
        style_line = f"风格：{state.config.style}"
        lines = []
        style_card = self._style_card(state.config.style)
        if style_card:
            # 完整文风卡全文进入提示词，保证用户修改完整卡后立即生效；不再重复风格词/画像
            lines.append(f"【文风卡】\n{style_card}")
        else:
            if keywords:
                lines.append(f"风格词：{'、'.join(keywords)}")
            profile_description = self._style_profile_description(state.config.style)
            if profile_description:
                lines.append(profile_description)
        keyword_line = "\n".join(lines) + "\n" if lines else ""
        return style_line, keyword_line, ""

    def _style_profile_description(self, style: str) -> str:
        getter = getattr(self.engine, "get_style_profile_description", None)
        if not callable(getter):
            return ""
        try:
            return str(getter(style) or "")
        except Exception as error:  # noqa: BLE001 风格画像失败不影响润色
            logger.warning("风格【%s】画像获取失败：%s", style, error)
            return ""

    def _style_card(self, style: str) -> str:
        getter = getattr(self.engine, "get_style_card", None)
        if not callable(getter):
            return ""
        try:
            return str(getter(style) or "")
        except Exception as error:  # noqa: BLE001 文风说明书失败不影响润色
            logger.warning("风格【%s】文风说明书获取失败：%s", style, error)
            return ""

    @staticmethod
    def _system_panel_notice(state: AgentState) -> str:
        if not (state.constraints or {}).get("system_panel_notice"):
            return ""
        return (
            "【系统提示段保护】：原文包含【】系统提示/选项面板行，这些行必须逐字原样保留"
            "（包括【】、编号、选项、数字、换行与标点），不得改写、合并、翻译成对白或新增剧情；"
            "只润色面板之外的叙述文字。\n"
        )

    def _build_draft_prompt(self, state: AgentState) -> str:
        style_line, keyword_line, fusion_guidance = self._style_prompt_parts(state)
        chapter_context = self._chapter_context_block(state)
        work_memory = self._work_memory_block(state)
        work_memory_section = f"{work_memory}\n" if work_memory else ""
        style_extra = "" if state.config.style in state.goal else f"{style_line}\n"
        return (
            f"目标：{state.goal}\n"
            f"{style_extra}"
            f"{keyword_line}{fusion_guidance}"
            f"{self._length_line(state)}\n"
            f"{self._system_panel_notice(state)}"
            f"{chapter_context}{work_memory_section}{self._evidence_section(state)}"
            f"【原文】\n{state.source_text}\n"
        )

    def _build_review_prompt(self, state: AgentState) -> str:
        style_line, keyword_line, fusion_guidance = self._style_prompt_parts(state)
        current_chars = len(WHITESPACE_RE.sub("", state.draft))
        source_chars = len(WHITESPACE_RE.sub("", state.source_text))
        min_chars = int(source_chars * float(state.constraints.get("min_ratio")))
        max_chars = int(source_chars * float(state.constraints.get("max_ratio")))
        dimensions = "、".join(REVIEW_DIMENSIONS)
        return f"""你是严格但克制的风格审稿编辑。下面有【文风卡】和一段已经润色过的【当前稿】，请先审稿、再定向修订一次。

{style_line}
{keyword_line}{fusion_guidance}{self._system_panel_notice(state)}【审稿要求】
1. 按文风卡的 7 个维度逐项打 1~10 分（10 分最符合）：{dimensions}；只判断写法是否符合文风卡，不评价剧情好坏。
2. 适用性：原文没有对话的段落，不要给“对话”打低分，也不要把它选为最弱；没有明显修辞空间的短叙述同理，按中性分处理。绝对不能为了给某个维度提分而补写原文没有的对白。
3. 找出真正最弱的 2 个适用维度，只针对这 2 项做最小必要修订：只动相关句子，其余句子尽量原样保留；不要整段重写。
4. 内容红线：以当前稿为底稿，不得新增原文没有的对白、人物、动作情节、人物关系与设定；不得凭空添加整段心理独白；不得把文风卡里的“某人/某地”等占位词写进正文；人名、地名、专有名词与原文保持一致；不得堆砌网络热词，不得照抄文风卡里的具体意象与情节。
5. 字数控制：原文 {source_chars} 字，合格区间 {min_chars}~{max_chars} 字；当前稿 {current_chars} 字，修订稿必须与当前稿字数接近（不超过当前稿的 1.15 倍，超出会被系统直接拒收），并且必须落在合格区间内。
6. 只输出一个合法 JSON 对象，不要代码围栏、不要解释，格式固定：
{{"scores": {{"用词": 0, "句式": 0, "语气": 0, "叙事": 0, "对话": 0, "修辞": 0, "节奏与排版": 0}}, "weakest": ["最弱维度1", "最弱维度2"], "revised": "修订后的完整正文"}}
其中 revised 必须是可直接使用的完整正文（保留原文分段与对话引号，JSON 字符串内换行写成 \\n）。

【原文】：
{state.source_text}

【当前稿】：
{state.draft}
"""

    def _build_repair_prompt(self, state: AgentState, failures: List[Dict[str, Any]]) -> str:
        failure_lines = "\n".join(
            f"{index}. [{item.get('code')}] {item.get('message')} → 修改要求：{item.get('fix')}"
            for index, item in enumerate(failures, start=1)
        ) or "1. 未提供具体失败项，请按硬约束整体检查"
        constraint_lines = "\n".join(f"- {line}" for line in self._constraint_lines(state))
        chapter_context = self._chapter_context_block(state)
        work_memory = self._work_memory_block(state)
        work_memory_section = f"{work_memory}\n" if work_memory else ""
        style_line, keyword_line, fusion_guidance = self._style_prompt_parts(state)
        evidence = self._evidence_section(state)

        current_chars = len(WHITESPACE_RE.sub("", state.draft))
        source_chars = len(WHITESPACE_RE.sub("", state.source_text))
        min_chars = int(source_chars * float(state.constraints.get("min_ratio")))
        max_chars = int(source_chars * float(state.constraints.get("max_ratio")))
        length_codes = {item.get("code") for item in failures}
        if "length_ratio" in length_codes:
            if current_chars > max_chars:
                count_line = f"【字数硬指标】：当前 {current_chars} 字，必须压到 {max_chars} 字以内（删整句，不要逐字抠）。"
            else:
                count_line = f"【字数硬指标】：当前 {current_chars} 字，必须补到 {min_chars} 字以上（补动作与细节，不要新增情节）。"
        else:
            count_line = f"【字数参考】：当前 {current_chars} 字，合格区间 {min_chars}~{max_chars} 字。"

        level = self._creativity_level(state)
        if level == "bold":
            rewrite_rule = "3. 放开档可保留合理的比喻、意象、心理吐槽与感官细节，但不得新增原文没有的人物、改写核心情节或改变人物关系；"
        elif level == "standard":
            rewrite_rule = "3. 标准档可按文风卡保留风格性修辞与小幅动作、环境、感官细节，但不得新增原文没有的情节、人物、新设定或堆砌粗口；"
        else:
            rewrite_rule = "3. 不得新增原文没有的情节、人物关系与设定，不得照搬样例具体意象；可按文风说明书保留风格性修辞、夸张与内心吐槽；"

        return f"""你是一个严谨的小说编辑。上一版润色稿没有通过系统门禁，请做「定向修复」，不要整段重写。

【必须解决的问题】：
{failure_lines}

{count_line}

{style_line}
{keyword_line}{fusion_guidance}【硬约束】：
{constraint_lines}

{self._system_panel_notice(state)}{chapter_context}{work_memory_section}{evidence}
【原文】：
{state.source_text}

【上一版（未通过）】：
{state.previous_draft or state.draft}

【修复要求】：
1. 只针对上面的问题做最小必要修改，其他合格的部分尽量保留；
2. 修改后重新数一遍字数，确保落在硬指标区间内；
{rewrite_rule}
4. 原文的专有名词必须原样保留；
5. 输出完整正文，不要解释、不要标题、不要代码围栏；
6. 同步检查通顺与原意：保留反问/疑问语气与回忆/心理框架，不新增原文没有的情节与设定，每句主谓搭配自然、前后连贯。
"""

    # ------------------------------------------------------------------ 产物

    def _write_artifacts(self, state: AgentState) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "draft.txt").write_text(state.draft, encoding="utf-8")
        (self.out_dir / "source.txt").write_text(state.source_text, encoding="utf-8")
        (self.out_dir / "state.json").write_text(
            json.dumps(state.to_dict(include_source=False), ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        with open(self.out_dir / "events.jsonl", "w", encoding="utf-8") as handle:
            for event in self.events:
                handle.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")


# ---------------------------------------------------------------------- 命令行


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Agent 阶段 A：命令行跑通一章")
    parser.add_argument("--text-file", default="", help="章节原文文件（txt，UTF-8/GB18030 自动尝试）")
    parser.add_argument("--text", default="", help="直接传原文（短片段调试用）")
    parser.add_argument("--task-id", default="", help="从评测集取一道题作为原文")
    parser.add_argument("--dataset", default=str(BASE_DIR / "eval" / "tasks_v2.jsonl"))
    parser.add_argument("--chars", type=int, default=0, help="截断原文到 N 字（0 表示不截断）")
    parser.add_argument("--style", default="冷峻·白描", help="目标风格，必须在风格库内")
    parser.add_argument("--goal", default="", help="任务目标；留空则按风格自动生成")
    parser.add_argument("--mode", default="normal", choices=["normal", "expand", "condense"])
    parser.add_argument("--memory", default="", help="记忆库 ID（可选）")
    parser.add_argument("--gate", default="medium", choices=["high", "medium", "low"])
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--system-role", default="master_writer",
                        choices=["master_writer", "strict_editor", "shuangwen_writer"])
    parser.add_argument("--creativity-level", default="", choices=["", "conservative", "standard", "bold"],
                        help="创作档位：保守/标准/放开；留空沿用旧规则")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--min-relevance", type=float, default=None,
                        help="参考片段相关性下限；不传用配置 0.6，传 0 关闭过滤")
    parser.add_argument("--diversify", action="store_true", help="开启检索随机采样（默认关闭）")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--max-repairs", type=int, default=2)
    parser.add_argument("--budget-tokens", type=int, default=20000)
    parser.add_argument("--constraints", default="",
                        help='额外约束 JSON 字符串或文件路径，如 {"max_ratio": 1.05, "preserve_entities": ["林凡"]}')
    parser.add_argument("--auto-approve", action="store_true", help="不交互：门禁通过就批准，不通过就退回")
    parser.add_argument("--out", default="", help="产物目录；留空写 agent/output/<时间戳>")
    parser.add_argument("--no-db", action="store_true", help="不写 agent_runs/agent_events")
    return parser


def _read_text_file(path: Path) -> str:
    for encoding in ("utf-8", "gb18030"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"无法识别文件编码：{path}")


def _load_source(args) -> str:
    if args.text:
        return args.text
    if args.text_file:
        return _read_text_file(Path(args.text_file))
    if args.task_id:
        with open(args.dataset, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                task = json.loads(line)
                if task.get("id") == args.task_id:
                    if not args.style:
                        args.style = task.get("target_style", "")
                    if args.mode == "normal" and task.get("polish_mode"):
                        args.mode = task["polish_mode"]
                    return task.get("text", "")
        raise SystemExit(f"数据集里没有任务：{args.task_id}")
    raise SystemExit("请用 --text-file / --text / --task-id 提供原文")


def _interactive_approval(state: AgentState) -> Dict[str, Any]:
    print("\n===== 人工审查 =====")
    print(f"门禁通过：{bool((state.validation or {}).get('passed'))}")
    for item in (state.validation or {}).get("failures", []):
        print(f"  - [{item['code']}] {item['message']}")
    print(f"\n原文（前 300 字）：\n{state.source_text[:300]}")
    print(f"\n润色稿（前 300 字）：\n{state.draft[:300]}")
    while True:
        answer = input("\n批准吗？[y]批准 / [n]退回并修复 / [q]直接结束：").strip().lower()
        if answer in ("y", "yes"):
            return {"decision": "approve", "decided_by": "cli"}
        if answer in ("n", "no"):
            feedback = input("退回理由（可留空）：").strip()
            return {"decision": "reject", "decided_by": "cli", "feedback": feedback}
        if answer in ("q", "quit"):
            return {"decision": "reject", "decided_by": "cli", "feedback": "人工中止"}


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")

    source_text = _load_source(args)
    if args.chars and args.chars > 0:
        source_text = source_text[: args.chars]

    constraints: Dict[str, Any] = {}
    if args.constraints:
        raw_constraints = args.constraints
        constraint_path = Path(raw_constraints)
        if constraint_path.exists():
            raw_constraints = constraint_path.read_text(encoding="utf-8")
        constraints = json.loads(raw_constraints)
        if not isinstance(constraints, dict):
            raise SystemExit("--constraints 必须是 JSON 对象")

    from engine import PolishingEngine

    engine = PolishingEngine(os.getenv("DEEPSEEK_API_KEY"))

    out_dir = Path(args.out) if args.out else BASE_DIR / "agent" / "output" / datetime.now().strftime("%Y%m%d_%H%M%S")
    config = RunConfig(
        goal=args.goal,
        style=args.style,
        polish_mode=args.mode,
        memory_id=args.memory or None,
        quality_gate=args.gate,
        temperature=args.temperature,
        system_role=args.system_role,
        creativity_level=getattr(args, "creativity_level", ""),
        top_k=args.top_k,
        min_relevance=args.min_relevance,
        diversify=args.diversify,
        max_steps=args.max_steps,
        max_repairs=args.max_repairs,
        budget_tokens=args.budget_tokens,
        auto_approve=args.auto_approve,
        constraints=constraints,
    )
    runtime = AgentRuntime(engine, config, out_dir=out_dir, persist=not args.no_db)
    approve_fn = None if args.auto_approve else _interactive_approval

    print(f"运行 Agent：style={config.style} mode={config.polish_mode} "
          f"source={len(WHITESPACE_RE.sub('', source_text))} 字")
    state = runtime.run(source_text, approve_fn=approve_fn)

    print("\n===== 运行结果 =====")
    print(f"run_id：{state.run_id}")
    print(f"状态：{state.status}  尝试：{state.attempts}  修复：{state.repairs}  步数：{state.steps}")
    print(f"用量：{state.usage}")
    if state.error_code:
        print(f"错误：{state.error_code} / {state.error_message}")
    if state.evidence:
        print("参考片段：")
        for index, item in enumerate(state.evidence, start=1):
            print(f"  [E{index}] {item.chunk_id} score={item.score} {_preview(item.text, 50)}")
    print(f"产物目录：{out_dir}")
    if state.status == STATUS_SUCCEEDED:
        return 0
    return 2 if state.status == STATUS_WAITING_HUMAN else 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    raise SystemExit(main())
