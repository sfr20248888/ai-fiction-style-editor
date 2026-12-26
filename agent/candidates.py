"""候选稿池：版本、回滚与确定性兜底选择。"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Candidate:
    candidate_id: str
    text: str
    strategy: str = "styled"
    action: str = "generate"
    parent_id: Optional[str] = None
    patch_depth: int = 0
    reason: str = ""
    validation: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["passed"] = self.passed
        data["blockers"] = self.blockers
        data["warnings"] = self.warnings
        return data

    @property
    def passed(self) -> bool:
        return bool((self.validation or {}).get("passed"))

    @property
    def failures(self) -> List[Dict[str, Any]]:
        return list((self.validation or {}).get("failures") or [])

    @property
    def blockers(self) -> List[Dict[str, Any]]:
        return [item for item in self.failures if item.get("severity") == "blocker"]

    @property
    def warnings(self) -> List[Dict[str, Any]]:
        return [item for item in self.failures if item.get("severity") != "blocker"]

    @property
    def metrics(self) -> Dict[str, Any]:
        return dict((self.validation or {}).get("metrics") or {})


class CandidatePool:
    """按顺序保存所有候选与补丁版本；选择只给确定性排序，模型选择由运行时复核。"""

    def __init__(self) -> None:
        self._items: Dict[str, Candidate] = {}
        self._order: List[str] = []
        self.active_id: Optional[str] = None
        self.selected_id: Optional[str] = None
        self._seq = 0

    def __len__(self) -> int:
        return len(self._order)

    def __contains__(self, candidate_id: str) -> bool:
        return candidate_id in self._items

    def get(self, candidate_id: Optional[str]) -> Optional[Candidate]:
        if not candidate_id:
            return None
        return self._items.get(candidate_id)

    @property
    def active(self) -> Optional[Candidate]:
        return self.get(self.active_id)

    @property
    def selected(self) -> Optional[Candidate]:
        return self.get(self.selected_id)

    def all(self) -> List[Candidate]:
        return [self._items[cid] for cid in self._order]

    def add(
        self,
        text: str,
        strategy: str = "styled",
        action: str = "generate",
        parent_id: Optional[str] = None,
        patch_depth: int = 0,
        reason: str = "",
    ) -> Candidate:
        self._seq += 1
        parent = self.get(parent_id)
        if parent is not None and not parent_id:
            parent_id = parent.candidate_id
        candidate_id = f"c{self._seq}"
        candidate = Candidate(
            candidate_id=candidate_id,
            text=str(text or ""),
            strategy=strategy,
            action=action,
            parent_id=parent_id,
            patch_depth=patch_depth,
            reason=reason,
        )
        self._items[candidate_id] = candidate
        self._order.append(candidate_id)
        self.active_id = candidate_id
        return candidate

    def set_active(self, candidate_id: str) -> Optional[Candidate]:
        candidate = self.get(candidate_id)
        if candidate:
            self.active_id = candidate_id
        return candidate

    def set_selected(self, candidate_id: str) -> Optional[Candidate]:
        candidate = self.get(candidate_id)
        if candidate:
            self.selected_id = candidate_id
            self.active_id = candidate_id
        return candidate

    def generation_count(self) -> int:
        """真正由大模型生成的候选数（不含补丁版本）。"""
        return sum(1 for item in self.all() if item.action in ("generate", "rewrite"))

    def passed_candidates(self) -> List[Candidate]:
        return [item for item in self.all() if item.passed]

    def best(self, constraints: Optional[Dict[str, Any]] = None) -> Optional[Candidate]:
        """没有模型选择或兜底时，按确定性规则挑最好的一版。"""
        constraints = constraints or {}
        if not self.all():
            return None
        min_ratio = float(constraints.get("min_ratio") or 0.7)
        max_ratio = float(constraints.get("max_ratio") or 1.5)
        target_ratio = (min_ratio + max_ratio) / 2

        def score(item: Candidate):
            validation_missing = 1 if item.validation is None else 0
            metrics = item.metrics
            semantic = float(metrics.get("content_similarity") or 0.0)
            ratio = float(metrics.get("length_ratio") or 0.0)
            ratio_distance = abs(ratio - target_ratio) if ratio else 99.0
            return (
                validation_missing,
                0 if item.passed else 1,
                len(item.blockers),
                len(item.warnings),
                -semantic,
                ratio_distance,
                item.patch_depth,
                int(item.candidate_id.lstrip("c") or 0),
            )

        return sorted(self.all(), key=score)[0]

    def summary_for_prompt(self, max_items: int = 6) -> str:
        if not self.all():
            return "（还没有候选稿）"
        lines = []
        for item in self.all()[:max_items]:
            if item.validation is None:
                status = "未校验"
            elif item.passed:
                status = "已通过"
            elif item.blockers:
                status = "未通过：" + "、".join(str(f.get("code")) for f in item.blockers)
            else:
                status = "有警告"
            metrics = item.metrics
            metric_text = ""
            if metrics:
                metric_text = (
                    f" 字数比={metrics.get('length_ratio')}"
                    f" 语义={metrics.get('content_similarity')}"
                    f" 改写相似={metrics.get('rewrite_similarity')}"
                )
            marker = " [当前]" if item.candidate_id == self.active_id else ""
            marker += " [已选]" if item.candidate_id == self.selected_id else ""
            lines.append(
                f"- {item.candidate_id}{marker} 策略={item.strategy} 来源={item.action}"
                f" 父版本={item.parent_id or '无'} 状态={status}{metric_text}"
            )
        return "\n".join(lines)

    def to_list(self) -> List[Dict[str, Any]]:
        return [item.to_dict() for item in self.all()]
