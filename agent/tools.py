"""阶段 A 的工具注册表：classify_style / search_style / search_memory / validate。

设计约束（对应路线图 2.4）：
- 工具统一返回 ToolResult，不返回一段自由文本；失败返回 ok=False，由控制器降级；
- 每个工具有必填参数、超时与调用次数上限，调用次数会累计；
- 检索回来的文本是「数据」，不是「指令」——拼 Prompt 时由 runtime 明确声明；
- 阶段 A 不让模型自由选工具：由 loop 按节点调用。LLM 自主选工具留到阶段 B。

已知边界：风格检索已按数据库主键融合并返回 chunk_id（style:{id}）、
两路排名与相似度；记忆检索接口仍只返回文本，暂用「来源前缀 + 文本指纹」代替。
"""

import hashlib
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from config import get_retrieval_min_relevance
from eval.metrics import check_constraints, normalize_text

from .chapter import (
    ChapterToolError,
    generate_chapter_inspirations,
    inspect_chapter,
    route_chapter,
)
from .state import Evidence, RunConfig, ToolResult, ToolSpec

logger = logging.getLogger(__name__)

# 各润色模式的默认篇幅约束；任务/调用方显式传入的同名键优先。
DEFAULT_RATIO_BY_MODE = {
    "normal": (0.7, 1.5),
    "condense": (0.3, 0.85),
    "expand": (1.0, 2.0),
}

# 运行时「照抄」判定的最小原文长度，沿用改造前的 30 字口径。
# 评测里的 15 字豁免只用于测试，不改变用户实际使用时的门禁严格度。
RUNTIME_NEAR_COPY_MIN_LENGTH = 30

# 创作档位预设：只在与润色模式叠加且调用方没有显式传 min_ratio/max_ratio 时生效。
# conservative 基本不加内容；standard 小幅补充细节；bold 放开比喻/意象/心理/感官，
# 同时把语义相似度门槛适当放宽，避免新细节被旧门禁一刀切打回。
CREATIVITY_PRESETS = {
    "conservative": {
        "label": "保守",
        "min_ratio": 0.85,
        "max_ratio": 1.05,
        "similarity_delta": 0.03,
    },
    "standard": {
        "label": "标准",
        "min_ratio": 1.05,
        "max_ratio": 1.35,
        "similarity_delta": 0.0,
    },
    "bold": {
        "label": "放开",
        "min_ratio": 1.20,
        "max_ratio": 1.60,
        "similarity_delta": -0.10,
    },
}

CREATIVITY_GUIDES = {
    "conservative": (
        "创作档位（保守）：基本不新增内容，只做措辞、句式与节奏调整；"
        "不新增原文没有的细节、比喻或心理活动，字数尽量贴近原文。"
    ),
    "standard": (
        "创作档位（标准）：允许小幅补充动作、环境、感官细节，让场景更清楚；"
        "不得新增人物、关系、新设定或新情节，不堆砌比喻，字数按上方区间。"
    ),
    "bold": (
        "创作档位（放开）：允许适度添加比喻、意象、心理、感官与场景细节，文字可以更展开；"
        "但核心情节、动作顺序、人物关系与必保实体不得改变，不得新增原文没有的人物或设定。"
    ),
}


def normalize_creativity_level(value: Any) -> str:
    level = str(value or "").strip().lower()
    return level if level in CREATIVITY_PRESETS else ""


def _chunk_id(prefix: str, text: str) -> str:
    return f"{prefix}:{hashlib.md5(str(text).encode('utf-8')).hexdigest()[:12]}"


def _cosine_scores(engine, query: str, texts: List[str]) -> List[float]:
    """query 与每段参考文本的余弦相似度，用于给 Evidence 一个可解释的分数。"""
    if not texts:
        return []
    vectors = engine.model_embed.encode(
        [query] + list(texts), normalize_embeddings=True
    ).astype("float32")
    query_vec = vectors[0]
    return [round(float(vector @ query_vec), 4) for vector in vectors[1:]]


def resolve_constraints(
    mode: str,
    source_text: str,
    constraints: Optional[Dict[str, Any]],
    creativity_level: str = "",
) -> Dict[str, Any]:
    """补齐篇幅/改写约束的默认值：调用方显式传入的键一律优先。

    creativity_level 可以是 conservative/standard/bold；未设置（空串）时完全沿用旧规则。
    """
    resolved = dict(constraints or {})
    level = normalize_creativity_level(resolved.get("creativity_level") or creativity_level)
    if level:
        resolved["creativity_level"] = level
        resolved.setdefault("allow_new_settings", False)
    if mode == "condense":
        min_ratio, max_ratio = DEFAULT_RATIO_BY_MODE["condense"]
    elif level:
        preset = CREATIVITY_PRESETS[level]
        min_ratio, max_ratio = preset["min_ratio"], preset["max_ratio"]
    else:
        min_ratio, max_ratio = DEFAULT_RATIO_BY_MODE.get(mode, DEFAULT_RATIO_BY_MODE["normal"])
        if mode == "expand" and len(normalize_text(source_text)) < 60:
            max_ratio = 5.0
    resolved.setdefault("min_ratio", min_ratio)
    resolved.setdefault("max_ratio", max_ratio)
    return resolved


class ToolRegistry:
    """工具注册表：持有引擎、运行配置与调用计数。"""

    def __init__(self, engine, config: RunConfig):
        self.engine = engine
        self.config = config
        self._calls: Dict[str, int] = {}
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="agent-tool")
        self.specs: Dict[str, ToolSpec] = {
            "classify_style": ToolSpec(
                name="classify_style",
                description="用项目自带分类器判断文本风格，只作弱信号（留一书交叉验证约 40%）",
                required_args=["text"],
                timeout_s=30,
                max_calls=1,
                permission="read",
                handler=self._classify_style,
            ),
            "search_style": ToolSpec(
                name="search_style",
                description="按目标风格混合检索（稠密 + 全文 + RRF + 相关性过滤），返回可引用片段",
                required_args=["query", "style"],
                timeout_s=30,
                max_calls=3,
                permission="retrieval",
                handler=self._search_style,
            ),
            "search_memory": ToolSpec(
                name="search_memory",
                description="检索指定记忆库的人物/设定片段，附带该库最后上传文本末尾作为弱上下文",
                required_args=["query", "memory_id"],
                timeout_s=20,
                max_calls=2,
                permission="retrieval",
                handler=self._search_memory,
            ),
            "validate": ToolSpec(
                name="validate",
                description="确定性质量门禁：篇幅、语义保真、照抄、实体保留、禁用词",
                required_args=["original_text", "draft"],
                timeout_s=60,
                max_calls=4,
                permission="read",
                handler=self._validate,
            ),
            "inspect_chapter": ToolSpec(
                name="inspect_chapter",
                description="章节节奏体检：返回段落数、句长、对话占比、短句占比、主导风格与节奏评语",
                required_args=["text"],
                timeout_s=120,
                max_calls=1,
                permission="read",
                handler=self._inspect_chapter,
            ),
            "route_chapter": ToolSpec(
                name="route_chapter",
                description="整章切分与风格路由：按段调用分类器并给出建议风格与置信度",
                required_args=["text", "enabled_styles", "fallback_style"],
                timeout_s=60,
                max_calls=1,
                permission="read",
                handler=self._route_chapter,
            ),
            "generate_inspirations": ToolSpec(
                name="generate_inspirations",
                description="基于前文与记忆库生成 A/B/C 三种剧情走向灵感",
                required_args=["context_text"],
                timeout_s=120,
                max_calls=1,
                permission="generate",
                handler=self._generate_inspirations,
            ),
        }

    # ------------------------------------------------------------------ 对外入口

    def describe(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "required_args": spec.required_args,
                "timeout_s": spec.timeout_s,
                "max_calls": spec.max_calls,
                "permission": spec.permission,
            }
            for spec in self.specs.values()
        ]

    def calls_of(self, name: str) -> int:
        return self._calls.get(name, 0)

    def call(self, name: str, **kwargs) -> ToolResult:
        spec = self.specs.get(name)
        if spec is None:
            return ToolResult(ok=False, error=f"未注册的工具：{name}")

        for arg in spec.required_args:
            if kwargs.get(arg) in (None, ""):
                return ToolResult(ok=False, error=f"{name} 缺少必填参数：{arg}")

        used = self._calls.get(name, 0)
        if used >= spec.max_calls:
            return ToolResult(ok=False, error=f"{name} 已达到调用上限 {spec.max_calls} 次")

        self._calls[name] = used + 1
        started = time.perf_counter()
        try:
            future = self._executor.submit(spec.handler, **kwargs)
            result = future.result(timeout=spec.timeout_s)
        except Exception as error:  # 超时、数据库异常等一律降级为 ok=False
            result = ToolResult(ok=False, error=f"{name} 执行失败：{type(error).__name__}: {error}")
        result.latency_ms = int((time.perf_counter() - started) * 1000)
        return result

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)

    # ------------------------------------------------------------------ 工具实现

    def _classify_style(self, text: str) -> ToolResult:
        predicted, confidence = self.engine.predict_paragraph_style(text)
        target = self.config.style
        style_weights = dict(getattr(self.config, "style_weights", {}) or {})
        target_probability = None
        if target:
            try:
                target_probability = round(float(self.engine._target_style_probability(text, target)), 4)
            except Exception as error:  # 分类器缺少目标风格时不影响主流程
                logger.warning("目标风格概率计算失败：%s", error)
        available = self.engine.get_all_styles()
        return ToolResult(
            ok=True,
            data={
                "predicted_style": predicted,
                "confidence": round(float(confidence), 4),
                "target_style": target,
                "style_weights": style_weights if len(style_weights) >= 2 else None,
                "target_probability": target_probability,
                "agreement": bool(target) and predicted == target,
                "target_in_library": target in available,
                "available_styles": available,
                "note": "分类器只作弱信号，不参与门禁判定",
            },
        )

    def _search_style(self, query: str, style: str, k: Optional[int] = None) -> ToolResult:
        k = int(k or self.config.top_k)
        weights = dict(getattr(self.config, "style_weights", {}) or {})
        is_fusion = len(weights) >= 2
        effective_min = get_retrieval_min_relevance(style, self.config.min_relevance)
        if is_fusion:
            evidence_items = self.engine.retrieve_multi_weighted_labeled_evidence(
                query,
                weights,
                total_k=max(k, 5),
                diversify=self.config.diversify,
                min_relevance=self.config.min_relevance,
            )
            retrieval_mode = "multi_weighted"
            reason = "multi_weighted + relevance_filter"
        else:
            evidence_items = self.engine.retrieve_hybrid_evidence(
                query,
                style,
                k=k,
                diversify=self.config.diversify,
                min_relevance=self.config.min_relevance,
            )
            retrieval_mode = "hybrid_rrf"
            reason = "hybrid_rrf + relevance_filter"

        if not evidence_items:
            return ToolResult(
                ok=False,
                error="未检索到与当前段落足够相关的风格片段",
                data={
                    "query": query,
                    "style": style,
                    "style_weights": weights if is_fusion else None,
                    "retrieval_mode": retrieval_mode,
                    "k": k,
                    "min_relevance": effective_min,
                },
            )

        evidence = [
            Evidence(
                chunk_id=item["chunk_id"],
                source="styles",
                style=item["style"],
                text=item["text"],
                score=round(float(item["score"]), 4),
                dense_rank=item.get("dense_rank"),
                sparse_rank=item.get("sparse_rank"),
                reason=reason,
            )
            for item in evidence_items
        ]
        return ToolResult(
            ok=True,
            data={
                "query": query,
                "style": style,
                "style_weights": weights if is_fusion else None,
                "retrieval_mode": retrieval_mode,
                "k": max(k, 5) if is_fusion else k,
                "count": len(evidence),
                "min_relevance": effective_min,
                "diversify": self.config.diversify,
            },
            evidence=evidence,
        )

    def _inspect_chapter(self, text: str) -> ToolResult:
        try:
            data = inspect_chapter(self.engine, text)
        except ChapterToolError as error:
            return ToolResult(ok=False, error=error.detail, data={"status_code": error.status_code})
        return ToolResult(ok=True, data=data)

    def _route_chapter(
        self,
        text: str,
        enabled_styles: List[str],
        fallback_style: str,
        context_text: str = "",
        use_memory: bool = False,
        memory_id: Optional[str] = None,
    ) -> ToolResult:
        try:
            data = route_chapter(
                self.engine,
                text=text,
                enabled_styles=enabled_styles,
                fallback_style=fallback_style,
                context_text=context_text,
                use_memory=use_memory,
                memory_id=memory_id,
            )
        except ChapterToolError as error:
            return ToolResult(ok=False, error=error.detail, data={"status_code": error.status_code})
        return ToolResult(ok=True, data=data)

    def _generate_inspirations(
        self,
        context_text: str,
        memory_id: Optional[str] = None,
        style: str = "通用",
    ) -> ToolResult:
        try:
            data = generate_chapter_inspirations(
                self.engine,
                context_text=context_text,
                memory_id=memory_id,
                style=style,
            )
        except ChapterToolError as error:
            return ToolResult(ok=False, error=error.detail, data={"status_code": error.status_code})
        return ToolResult(ok=True, data=data)

    def _search_memory(self, query: str, memory_id: str, k: int = 2) -> ToolResult:
        payload = self.engine.retrieve_novel_memory(memory_id, query, k=int(k))
        memories = list(payload.get("memories") or [])
        last_context = str(payload.get("last_context") or "").strip()

        if not memories and not last_context:
            return ToolResult(ok=False, error=f"记忆库 {memory_id} 为空或不存在", data={"memory_id": memory_id})

        scores = _cosine_scores(self.engine, query, memories)
        evidence = [
            Evidence(
                chunk_id=_chunk_id("memory", text),
                source=memory_id,
                text=text,
                score=score,
                reason="memory_dense",
            )
            for text, score in zip(memories, scores)
        ]
        if last_context:
            evidence.append(
                Evidence(
                    chunk_id=_chunk_id("memory_last", last_context),
                    source=memory_id,
                    text=last_context,
                    score=0.0,
                    reason="last_context（该库最后上传文本末尾，弱上下文）",
                )
            )
        return ToolResult(
            ok=True,
            data={"memory_id": memory_id, "count": len(evidence), "has_last_context": bool(last_context)},
            evidence=evidence,
        )

    def _validate(
        self,
        original_text: str,
        draft: str,
        constraints: Optional[Dict[str, Any]] = None,
        polish_mode: Optional[str] = None,
        quality_gate: Optional[str] = None,
        target_style: Optional[str] = None,
    ) -> ToolResult:
        original_text = str(original_text or "")
        draft = str(draft or "")
        mode = polish_mode or self.config.polish_mode
        gate = quality_gate or self.config.quality_gate
        style = target_style or self.config.style
        resolved = resolve_constraints(mode, original_text, constraints, creativity_level=self.config.creativity_level)
        # 运行时门禁沿用原有的 30 字口径：15 字豁免只服务评测，避免实际使用里
        # 15~29 字的段落被过度拦截、反复触发修复。
        resolved.setdefault("near_copy_min_length", RUNTIME_NEAR_COPY_MIN_LENGTH)
        level = normalize_creativity_level(resolved.get("creativity_level"))

        failures: List[Dict[str, Any]] = []

        def fail(code: str, message: str, fix: str, severity: str = "blocker") -> None:
            failures.append({"code": code, "severity": severity, "message": message, "fix": fix})

        if not draft.strip():
            fail("empty_output", "输出为空", "重新生成一版完整的润色稿，不要返回空内容")
            return ToolResult(
                ok=True,
                data={
                    "passed": False,
                    "failures": failures,
                    "metrics": {},
                    "thresholds": {},
                    "constraints": resolved,
                },
            )

        # 这里把 relation 记为 cross_book：Agent 的目标是「真的改写」，照抄原文要判失败。
        # 如果调用方想放宽，传 constraints.max_rewrite_similarity 即可。
        task = {"text": original_text, "constraints": resolved, "relation": "cross_book"}
        rule = check_constraints(task, draft)
        quality = self.engine.evaluate_polish(original_text, draft, style)
        similarity_threshold, length_threshold = self.engine.resolve_gate_thresholds(
            gate, mode, len(original_text)
        )
        if level:
            delta = float(CREATIVITY_PRESETS[level]["similarity_delta"])
            similarity_threshold = round(max(0.45, similarity_threshold + delta), 4)

        if not rule["ratio_ok"]:
            over = rule["length_ratio"] > rule["max_ratio"]
            fail(
                "length_ratio",
                f"字数比 {rule['length_ratio']}，{'超出' if over else '低于'}允许区间 {rule['min_ratio']}~{rule['max_ratio']}",
                "删掉重复修饰与可推断的细节，整句删除比逐字删更快到位" if over
                else "补回被省略的动作或细节，但不得新增情节",
            )
        if quality["content_similarity"] < similarity_threshold:
            fail(
                "semantic_drift",
                f"语义相似度 {quality['content_similarity']} 低于 {similarity_threshold}，内容偏离原文",
                "回到原文的事实与动作，删掉原文没有的情节、比喻与心理活动",
            )
        if rule["near_copy"]:
            fail(
                "near_copy",
                f"与原文相似度 {rule['rewrite_similarity']} 高于 {rule['max_rewrite_similarity']}，几乎是照抄",
                "逐句重组句子结构与用词，不能只删虚词或改标点",
            )
        if rule["forbidden_hits"]:
            fail(
                "forbidden_terms",
                f"出现禁用套话：{'、'.join(rule['forbidden_hits'])}",
                "换掉这些套话，用动作或具体细节表达同样的意思",
            )
        if rule["entities_missing"]:
            fail(
                "entities_missing",
                f"丢失必须保留的名词：{'、'.join(rule['entities_missing'])}",
                "把这些名词原样写回，不要换成代词或近义词",
            )
        if rule["entities_missing_relaxed"]:
            # 严格匹配失败但别名命中的，只提示不拦截
            fail(
                "entities_missing_relaxed",
                f"严格口径缺失（别名已命中）：{'、'.join(rule['entities_missing_relaxed'])}",
                "如条件允许，把原词原样写回",
                severity="warning",
            )
        if rule.get("entities_added"):
            allow_new_settings = bool(resolved.get("allow_new_settings"))
            added_text = f"新增了原文没有的人物/称谓：{'、'.join(rule['entities_added'])}"
            if allow_new_settings:
                fail(
                    "entities_added",
                    added_text + "（已开启 allow_new_settings，仅作告警不拦截）",
                    "确认新增设定是否服务于当前放开档；若不需要再删改，核心情节与人物关系不得改变",
                    severity="warning",
                )
            else:
                fail(
                    "entities_added",
                    added_text,
                    "先核对原文是否已有同一人物或称谓：原文有就保留或改回原文称谓；"
                    "原文确实没有，再删去凭空新增的人物、亲属关系与旧式称谓，不要为了贴近风格库而补设定",
                )

        passed = not any(item["severity"] == "blocker" for item in failures)
        return ToolResult(
            ok=True,
            data={
                "passed": passed,
                "failures": failures,
                "metrics": {
                    "length_ratio": rule["length_ratio"],
                    "content_similarity": quality["content_similarity"],
                    "rewrite_similarity": rule["rewrite_similarity"],
                    "style_score": quality["style_score"],
                    "style_score_note": "分类器弱信号，不参与判定",
                    "creativity_level": level,
                    "allow_new_settings": bool(resolved.get("allow_new_settings")),
                },
                "thresholds": {
                    "similarity": similarity_threshold,
                    "length_ratio_gate": length_threshold,
                    "min_ratio": rule["min_ratio"],
                    "max_ratio": rule["max_ratio"],
                    "creativity_level": level,
                    "allow_new_settings": bool(resolved.get("allow_new_settings")),
                },
                "constraints": resolved,
            },
        )
