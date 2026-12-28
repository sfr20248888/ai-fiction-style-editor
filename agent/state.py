"""Agent 运行时的状态与数据结构（阶段 A）。

只描述「一次运行里流动的东西」，不碰数据库、不碰 Prompt。
- Evidence   ：检索回来的参考资料，带可追溯的编号与得分；
- ToolResult ：工具统一返回结构，失败也返回 ok=False，不抛自由文本；
- ToolSpec   ：工具注册表条目（超时、调用上限、权限、必填参数）；
- RunConfig  ：一次运行的可调参数；
- AgentState ：整个 loop 共享的 blackboard。
"""

import hashlib
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional
from uuid import uuid4

# 运行状态：与 agent_runs.status 取值保持一致
STATUS_QUEUED = "queued"
STATUS_RUNNING = "running"
STATUS_WAITING_HUMAN = "waiting_human"
STATUS_SUCCEEDED = "succeeded"
STATUS_FAILED = "failed"
STATUS_CANCELLED = "cancelled"

VALID_POLISH_MODES = ("normal", "expand", "condense")
VALID_QUALITY_GATES = ("high", "medium", "low")
VALID_SYSTEM_ROLES = ("master_writer", "strict_editor", "shuangwen_writer")
# 创作档位：空串表示不启用创作档位（沿用旧规则，保证旧评测与旧接口行为不变）
VALID_CREATIVITY_LEVELS = ("conservative", "standard", "bold")

MAX_STEPS = 8
MAX_REPAIRS = 2


def new_run_id() -> str:
    return str(uuid4())


def text_digest(text: Any) -> str:
    """输入指纹：用于幂等与审计，不把原文写进日志。"""
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()


@dataclass
class Evidence:
    """一条参考资料。

    风格证据的 chunk_id 为数据库主键（style:{id}），并保留稠密/全文两路排名；
    记忆证据接口尚未返回主键，暂用「来源前缀 + 文本指纹」代替。
    """

    chunk_id: str
    source: str
    text: str
    score: float = 0.0
    style: Optional[str] = None
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None
    reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ToolResult:
    ok: bool
    data: Dict[str, Any] = field(default_factory=dict)
    evidence: List[Evidence] = field(default_factory=list)
    error: Optional[str] = None
    latency_ms: int = 0
    tokens: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "data": self.data,
            "evidence": [item.to_dict() for item in self.evidence],
            "error": self.error,
            "latency_ms": self.latency_ms,
            "tokens": self.tokens,
        }


@dataclass
class ToolSpec:
    name: str
    description: str
    required_args: List[str]
    timeout_s: float
    max_calls: int
    permission: str
    handler: Callable[..., ToolResult]


def describe_style_mix(style_weights: Optional[Dict[str, float]]) -> str:
    """把融合权重转成 60%的【A】 和 40%的【B】 形式，仅用于提示词与展示。"""
    items = []
    for raw_style, raw_weight in (style_weights or {}).items():
        style = str(raw_style or "").strip()
        try:
            weight = float(raw_weight)
        except (TypeError, ValueError):
            continue
        if style and weight > 0:
            items.append((style, weight))
    total = sum(weight for _, weight in items)
    if total <= 0:
        return ""
    return " 和 ".join(f"{int(round(weight / total * 100))}%的【{style}】" for style, weight in items)


def style_goal_label(style: str, style_weights: Optional[Dict[str, float]] = None) -> str:
    """单风格返回【X】风格；多风格返回复合风格说明。"""
    if style_weights and len(style_weights) >= 2:
        desc = describe_style_mix(style_weights)
        if desc:
            return f"复合风格（{desc}，主风格：【{style}】）"
    return f"【{style}】风格"


@dataclass
class RunConfig:
    """一次运行的可调参数；normalize() 负责把非法值拉回安全范围。"""

    goal: str = ""
    style: str = ""
    style_weights: Dict[str, float] = field(default_factory=dict)
    polish_mode: str = "normal"
    memory_id: Optional[str] = None
    quality_gate: str = "medium"
    temperature: float = 0.7
    system_role: str = "master_writer"
    creativity_level: str = ""
    top_k: int = 3
    min_relevance: Optional[float] = None
    diversify: bool = False
    max_steps: int = MAX_STEPS
    max_repairs: int = MAX_REPAIRS
    budget_tokens: int = 20000
    auto_approve: bool = False
    style_review: bool = False
    multi_agent: bool = False
    constraints: Dict[str, Any] = field(default_factory=dict)

    def normalize(self) -> "RunConfig":
        self.polish_mode = self.polish_mode if self.polish_mode in VALID_POLISH_MODES else "normal"
        self.quality_gate = self.quality_gate if self.quality_gate in VALID_QUALITY_GATES else "medium"
        self.system_role = self.system_role if self.system_role in VALID_SYSTEM_ROLES else "master_writer"
        level = str(self.creativity_level or "").strip().lower()
        self.creativity_level = level if level in VALID_CREATIVITY_LEVELS else ""
        try:
            self.temperature = float(self.temperature)
        except (TypeError, ValueError):
            self.temperature = 0.7
        if not 0.1 <= self.temperature <= 1.0:
            self.temperature = 0.7
        self.top_k = max(1, min(int(self.top_k or 3), 8))
        self.max_steps = max(3, min(int(self.max_steps or MAX_STEPS), 20))
        self.max_repairs = max(0, min(int(self.max_repairs), 5))
        self.budget_tokens = max(1000, int(self.budget_tokens or 20000))
        self.style_review = bool(self.style_review)
        self.multi_agent = bool(self.multi_agent)
        self.constraints = dict(self.constraints or {})

        raw_weights = self.style_weights if isinstance(self.style_weights, dict) else {}
        weights: Dict[str, float] = {}
        for raw_style, raw_weight in raw_weights.items():
            style = str(raw_style or "").strip()
            if not style:
                continue
            try:
                weight = float(raw_weight)
            except (TypeError, ValueError):
                continue
            if weight > 0:
                weights[style] = weight
        self.style = str(self.style or "").strip()
        if len(weights) >= 2:
            total = sum(weights.values())
            normalized = {style: round(weight / total, 4) for style, weight in weights.items()}
            self.style_weights = normalized
            # 融合同一以权重最大的风格为主风格，避免传入的 style 与权重不一致
            self.style = max(normalized, key=normalized.get)
        else:
            self.style_weights = {}
            if len(weights) == 1:
                self.style = next(iter(weights))
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "RunConfig":
        allowed = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in dict(data or {}).items() if key in allowed}).normalize()


@dataclass
class AgentState:
    """loop 内部共享状态。事件与数据库记录只做审计，不作为状态源。"""

    run_id: str
    goal: str
    source_text: str
    config: RunConfig
    constraints: Dict[str, Any] = field(default_factory=dict)
    plan: List[str] = field(default_factory=list)
    queries: List[str] = field(default_factory=list)
    evidence: List[Evidence] = field(default_factory=list)
    draft: str = ""
    previous_draft: str = ""
    critique: Optional[Dict[str, Any]] = None
    validation: Optional[Dict[str, Any]] = None
    attempts: int = 0
    repairs: int = 0
    steps: int = 0
    approvals: List[Dict[str, Any]] = field(default_factory=list)
    usage: Dict[str, Any] = field(default_factory=lambda: {
        "llm_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cost_usd": 0.0,
    })
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    status: str = STATUS_QUEUED
    started_at: str = field(default_factory=lambda: datetime.now().astimezone().isoformat(timespec="seconds"))
    finished_at: Optional[str] = None

    # ------------------------------------------------------------------ 预算与记账

    def can_afford_step(self) -> bool:
        return self.steps < self.config.max_steps

    def spend_step(self) -> None:
        self.steps += 1

    def budget_exhausted(self) -> bool:
        return int(self.usage.get("total_tokens") or 0) >= self.config.budget_tokens

    def record_usage(self, usage: Optional[Dict[str, Any]]) -> None:
        usage = usage or {}
        self.usage["llm_calls"] = int(self.usage.get("llm_calls") or 0) + 1
        self.usage["prompt_tokens"] = int(self.usage.get("prompt_tokens") or 0) + int(usage.get("prompt_tokens") or 0)
        self.usage["completion_tokens"] = (
            int(self.usage.get("completion_tokens") or 0) + int(usage.get("completion_tokens") or 0)
        )
        self.usage["total_tokens"] = int(self.usage.get("total_tokens") or 0) + int(usage.get("total_tokens") or 0)
        self.usage["cache_hit_tokens"] = (
            int(self.usage.get("cache_hit_tokens") or 0) + int(usage.get("cache_hit_tokens") or 0)
        )
        self.usage["cache_miss_tokens"] = (
            int(self.usage.get("cache_miss_tokens") or 0) + int(usage.get("cache_miss_tokens") or 0)
        )
        self.usage["cost_usd"] = round(
            float(self.usage.get("cost_usd") or 0) + float(usage.get("cost_usd") or 0), 8
        )

    # ------------------------------------------------------------------ 序列化

    def to_dict(self, include_source: bool = True) -> Dict[str, Any]:
        data = {
            "run_id": self.run_id,
            "goal": self.goal,
            "config": self.config.to_dict(),
            "constraints": self.constraints,
            "plan": self.plan,
            "queries": self.queries,
            "evidence": [item.to_dict() for item in self.evidence],
            "draft": self.draft,
            "previous_draft": self.previous_draft,
            "critique": self.critique,
            "validation": self.validation,
            "attempts": self.attempts,
            "repairs": self.repairs,
            "steps": self.steps,
            "approvals": self.approvals,
            "usage": self.usage,
            "error_code": self.error_code,
            "error_message": self.error_message,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }
        if include_source:
            data["source_text"] = self.source_text
        else:
            data["source_digest"] = text_digest(self.source_text)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AgentState":
        """从 checkpoint JSON 恢复运行状态；缺失字段用默认值补全。"""
        raw = dict(data or {})
        config = RunConfig.from_dict(raw.get("config") or {})
        evidence = []
        for item in raw.get("evidence") or []:
            if not isinstance(item, dict) or not item.get("chunk_id"):
                continue
            allowed = {f.name for f in fields(Evidence)}
            evidence.append(Evidence(**{k: v for k, v in item.items() if k in allowed}))
        state = cls(
            run_id=str(raw.get("run_id") or ""),
            goal=str(raw.get("goal") or ""),
            source_text=str(raw.get("source_text") or ""),
            config=config,
            constraints=dict(raw.get("constraints") or {}),
            plan=list(raw.get("plan") or []),
            queries=list(raw.get("queries") or []),
            evidence=evidence,
            draft=str(raw.get("draft") or ""),
            previous_draft=str(raw.get("previous_draft") or ""),
            critique=raw.get("critique"),
            validation=raw.get("validation"),
            attempts=int(raw.get("attempts") or 0),
            repairs=int(raw.get("repairs") or 0),
            steps=int(raw.get("steps") or 0),
            approvals=list(raw.get("approvals") or []),
            usage=dict(raw.get("usage") or {
                "llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                "total_tokens": 0, "cost_usd": 0.0,
            }),
            error_code=raw.get("error_code"),
            error_message=raw.get("error_message"),
            status=str(raw.get("status") or STATUS_QUEUED),
            started_at=str(raw.get("started_at") or datetime.now().astimezone().isoformat(timespec="seconds")),
            finished_at=raw.get("finished_at"),
        )
        return state
