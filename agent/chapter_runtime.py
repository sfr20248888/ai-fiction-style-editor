"""章节级运行器：按段落调用单段真 Agent，并把章节状态注入每一段。

本模块把 agent/chapter_state.py 的状态层和 agent/controller.py 的单段控制器接起来：
- 每段仍由同一个 ControllerRuntime 完成（动作选择、门禁、局部修补、候选池不变）；
- 第 1 段没有前文时不注入上下文；从第 2 段起，把上一段润色结尾、滚动摘要、
  已出场人物称谓、场景锚点、风格锚点和未解决线索写进 constraints["chapter_context"]；
- 每段结束后更新章节状态，并做确定性一致性诊断（时间冲突、开篇重复、人物缺失）。
"""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional, Sequence

from agent.chapter_state import ChapterState, split_novel_chapters, split_paragraphs
from agent.controller import ControllerRuntime
from agent.state import RunConfig


def _mean(values: Sequence[Any], digits: int = 4) -> float:
    clean = [float(value) for value in values if isinstance(value, (int, float))]
    if not clean:
        return 0.0
    return round(mean(clean), digits)


class ChapterRunner:
    """In-process chapter runner，评测与命令行都复用这一层。"""

    def __init__(
        self,
        engine: Any,
        style: str = "冷峻·白描",
        polish_mode: str = "normal",
        quality_gate: str = "medium",
        temperature: float = 0.7,
        system_role: str = "master_writer",
        creativity_level: str = "",
        seed_entities: Optional[Dict[str, List[str]]] = None,
        use_context: bool = True,
        max_steps: int = 8,
        budget_tokens: int = 20000,
        min_paragraph_chars: int = 6,
    ) -> None:
        self.engine = engine
        self.style = style
        self.polish_mode = polish_mode
        self.quality_gate = quality_gate
        self.temperature = temperature
        self.system_role = system_role
        self.creativity_level = creativity_level
        self.seed_entities = dict(seed_entities or {})
        self.use_context = use_context
        self.max_steps = max_steps
        self.budget_tokens = budget_tokens
        self.min_paragraph_chars = min_paragraph_chars

    def _select_paragraphs(self, chapter: Dict[str, Any], limit: Optional[int]) -> List[str]:
        paragraphs = list(chapter.get("paragraphs") or [])
        paragraphs = [p for p in paragraphs if len(p.strip()) >= self.min_paragraph_chars]
        if limit is not None:
            paragraphs = paragraphs[:limit]
        return paragraphs

    def run_chapter(
        self,
        chapter: Dict[str, Any],
        limit: Optional[int] = None,
        chapter_state: Optional[ChapterState] = None,
    ) -> Dict[str, Any]:
        paragraphs = self._select_paragraphs(chapter, limit)
        state = chapter_state or ChapterState(
            chapter_title=str(chapter.get("title") or ""),
            chapter_index=int(chapter.get("index") or 0),
            seed_entities=self.seed_entities,
        )
        records: List[Dict[str, Any]] = []
        for index, paragraph in enumerate(paragraphs, start=1):
            entities = state.entity_surfaces_in_text(paragraph)
            constraints: Dict[str, Any] = {}
            if entities:
                constraints["preserve_entities"] = entities
            known_surfaces: List[str] = []
            for canonical, info in state.entity_sheet.items():
                for surface in [canonical] + list(info.get("aliases") or []):
                    if surface and surface not in known_surfaces:
                        known_surfaces.append(surface)
            if known_surfaces:
                # 章节上下文里已出现的人物/称谓，跨段用来明确指代不算新增
                constraints["allowed_new_entities"] = known_surfaces
            context = ""
            if self.use_context and state.paragraph_count > 0:
                context = state.context_block(paragraph)
                if context:
                    constraints["chapter_context"] = context
            config = RunConfig(
                goal=f"把这一段润色为【{self.style}】风格，并保持与章节上下文衔接",
                style=self.style,
                polish_mode=self.polish_mode,
                quality_gate=self.quality_gate,
                temperature=self.temperature,
                system_role=self.system_role,
                creativity_level=self.creativity_level,
                top_k=3,
                diversify=False,
                max_steps=self.max_steps,
                max_repairs=2,
                budget_tokens=self.budget_tokens,
                auto_approve=True,
                constraints=constraints,
            )
            runtime = ControllerRuntime(self.engine, config, out_dir=None, persist=False, verbose=False)
            started = time.perf_counter()
            try:
                result = runtime.run(paragraph)
                elapsed_ms = int((time.perf_counter() - started) * 1000)
                polished = result.draft or ""
                validation = result.validation or {}
                error = result.error_message or ""
                stats = dict(runtime.last_stats or {})
                usage = dict(result.usage or {})
                status = result.status
            except Exception as exc:  # 单段失败不拖垮整章
                elapsed_ms = int((time.perf_counter() - started) * 1000)
                polished = paragraph
                validation = {}
                error = f"{type(exc).__name__}: {exc}"
                stats = {}
                usage = {}
                status = "failed"

            warnings = state.check_paragraph(paragraph, polished, validation)
            metrics = validation.get("metrics") or {}
            passed = bool(validation.get("passed")) if validation else False
            record = {
                "index": index,
                "original": paragraph,
                "polished": polished,
                "passed": passed,
                "status": status,
                "error": error,
                "warnings": warnings,
                "context_used": bool(context),
                "context_chars": len(context),
                "context_preview": context[:260],
                "chars_original": len(paragraph),
                "chars_polished": len(polished),
                "length_ratio": metrics.get("length_ratio"),
                "content_similarity": metrics.get("content_similarity"),
                "rewrite_similarity": metrics.get("rewrite_similarity"),
                "style_score": metrics.get("style_score"),
                "tokens": int(usage.get("total_tokens") or 0),
                "elapsed_ms": elapsed_ms,
                "controller": stats,
            }
            records.append(record)
            state.update_after_paragraph(paragraph, polished, style=self.style, validation=validation)

        return {
            "chapter": {
                "index": chapter.get("index"),
                "title": chapter.get("title") or chapter.get("heading") or "",
            },
            "use_context": self.use_context,
            "paragraphs": records,
            "state": state.snapshot(),
            "summary": self.summarize(records),
        }

    @staticmethod
    def summarize(records: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not records:
            return {
                "paragraph_count": 0,
                "passed": 0,
                "pass_rate": 0.0,
                "total_tokens": 0,
                "avg_tokens": 0.0,
                "avg_elapsed_ms": 0.0,
                "avg_content_similarity": 0.0,
                "avg_rewrite_similarity": 0.0,
                "avg_style_score": 0.0,
                "warning_count": 0,
                "warning_types": {},
                "context_used_count": 0,
            }
        warning_types: Counter = Counter()
        warning_count = 0
        for record in records:
            for item in record.get("warnings") or []:
                warning_types[str(item.get("type"))] += 1
                warning_count += 1
        passed = sum(1 for record in records if record.get("passed"))
        return {
            "paragraph_count": len(records),
            "passed": passed,
            "pass_rate": round(passed / len(records), 4),
            "total_tokens": sum(int(record.get("tokens") or 0) for record in records),
            "avg_tokens": _mean([record.get("tokens") for record in records], 1),
            "avg_elapsed_ms": _mean([record.get("elapsed_ms") for record in records], 1),
            "avg_content_similarity": _mean([record.get("content_similarity") for record in records], 4),
            "avg_rewrite_similarity": _mean([record.get("rewrite_similarity") for record in records], 4),
            "avg_style_score": _mean([record.get("style_score") for record in records], 4),
            "warning_count": warning_count,
            "warning_types": dict(warning_types),
            "context_used_count": sum(1 for record in records if record.get("context_used")),
        }


def load_chapters_for_test(
    novel_path: Path,
    chapter_numbers: Sequence[int],
) -> List[Dict[str, Any]]:
    chapters = split_novel_chapters(Path(novel_path))
    by_number = {int(chapter.get("index") or 0): chapter for chapter in chapters}
    selected = []
    for number in chapter_numbers:
        if int(number) not in by_number:
            raise SystemExit(f"找不到第 {number} 章（文件共 {len(chapters)} 章）：{novel_path}")
        selected.append(by_number[int(number)])
    return selected


__all__ = [
    "ChapterRunner",
    "ChapterState",
    "load_chapters_for_test",
    "split_novel_chapters",
    "split_paragraphs",
]
