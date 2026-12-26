"""控制器动作的解析与参数校验。

控制器只输出一个 JSON 动作；这里负责：
- 从模型输出里提取 JSON（容忍代码围栏/前后解释文字）；
- 检查动作名是否合法、必填参数是否齐全、参数类型与范围；
- 把常见同义写法规范化（如 compress -> compress_span）。
"""

import json
import re
from typing import Any, Dict, Optional, Tuple

STRATEGIES = ("faithful", "styled", "compact", "expand")
PATCH_OPERATIONS = ("compress_span", "expand_span", "rewrite_span", "replace_span")
ACTION_NAMES = (
    "search_style",
    "search_memory",
    "generate",
    "validate",
    "patch",
    "rewrite",
    "select",
    "finish",
    "ask_human",
)

ACTION_HELP = """可用动作（每次只输出一个 JSON 对象）：
1. search_style: {"action":"search_style","args":{"query":"8~40字检索词","k":3},"reason":"..."}
   - 自己根据场景和风格拟查询词，不要直接复制整段原文；同一 query 不要重复。
2. search_memory: {"action":"search_memory","args":{"query":"...","memory_id":"..."},"reason":"..."}
3. generate: {"action":"generate","args":{"strategy":"styled|faithful|compact|expand","instructions":"可选补充","evidence_ids":["E1","E2"]},"reason":"..."}
4. validate（可选，通常无需调用）：{"action":"validate","args":{"candidate_id":"c1"},"reason":"..."}
   - generate / rewrite / patch 后运行时会自动校验并把结果放进观察，直接看 passed/failures 决定下一步即可。
5. patch: {"action":"patch","args":{"candidate_id":"c1","span_text":"必须从候选中原样复制且唯一","operation":"compress_span|expand_span|rewrite_span|replace_span","goal":"修改目标","new_text":"可选；不填则由局部编辑模型按 goal 改写"},"reason":"..."}
   - 只能改局部片段，不能借补丁换掉整段事实。
6. rewrite: {"action":"rewrite","args":{"candidate_id":"c1","strategy":"faithful|styled|compact|expand","instructions":"..."},"reason":"..."}
7. select: {"action":"select","args":{"candidate_id":"c1"},"reason":"..."}
8. finish: {"action":"finish","args":{"candidate_id":"c1","summary":"..."},"reason":"..."}
9. ask_human: {"action":"ask_human","args":{"question":"具体问题","options":["A...","B..."]},"reason":"..."}
"""

_OPERATION_ALIASES = {
    "compress": "compress_span",
    "shorten": "compress_span",
    "expand": "expand_span",
    "lengthen": "expand_span",
    "rewrite": "rewrite_span",
    "replace": "replace_span",
    "patch": "rewrite_span",
}
_STRATEGY_ALIASES = {
    "faithful": "faithful",
    "保真": "faithful",
    "贴原文": "faithful",
    "styled": "styled",
    "风格": "styled",
    "风格优先": "styled",
    "compact": "compact",
    "压缩": "compact",
    "concise": "compact",
    "expand": "expand",
    "扩写": "expand",
}


def extract_json_object(raw: Any) -> Optional[Dict[str, Any]]:
    text = str(raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    candidate = text[start:end + 1]
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        # 常见小问题：尾逗号；只做一次轻量清理
        cleaned = re.sub(r",\s*([}\]])", r"\1", candidate)
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            return None
    return data if isinstance(data, dict) else None


def _as_int(value: Any, default: int, low: int, high: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = default
    return max(low, min(number, high))


def normalize_action(raw: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """返回 (规范化动作, 错误信息)。"""
    if isinstance(raw, dict):
        obj = raw
    else:
        obj = extract_json_object(raw)
    if obj is None:
        return None, "输出不是合法 JSON 对象"

    action = str(obj.get("action") or "").strip().lower()
    if action not in ACTION_NAMES:
        return None, f"未知动作：{action or '空'}；可用动作：{'、'.join(ACTION_NAMES)}"

    raw_args = obj.get("args")
    if not isinstance(raw_args, dict):
        raw_args = {
            key: value for key, value in obj.items()
            if key not in ("action", "reason", "args", "thought", "explanation")
        }
    args: Dict[str, Any] = {}
    reason = str(obj.get("reason") or obj.get("thought") or "").strip()

    if action == "search_style":
        query = str(raw_args.get("query") or "").strip()
        if not query:
            return None, "search_style 缺少 args.query"
        if len(query) > 80:
            return None, "search_style 的 query 太长（最多 80 字），请改成更聚焦的检索词"
        args["query"] = query
        args["k"] = _as_int(raw_args.get("k", 3), 3, 1, 5)

    elif action == "search_memory":
        query = str(raw_args.get("query") or "").strip()
        memory_id = str(raw_args.get("memory_id") or "").strip()
        if not query:
            return None, "search_memory 缺少 args.query"
        if not memory_id:
            return None, "search_memory 缺少 args.memory_id"
        args["query"] = query
        args["memory_id"] = memory_id

    elif action == "generate":
        raw_strategy = str(raw_args.get("strategy") or "styled").strip()
        strategy_key = raw_strategy.lower()
        strategy = _STRATEGY_ALIASES.get(strategy_key, strategy_key)
        if strategy not in STRATEGIES:
            return None, f"generate.strategy 必须是 {'/'.join(STRATEGIES)}"
        args["strategy"] = strategy
        args["instructions"] = str(raw_args.get("instructions") or "").strip()[:600]
        evidence_ids = raw_args.get("evidence_ids")
        if isinstance(evidence_ids, list):
            args["evidence_ids"] = [str(item).strip() for item in evidence_ids if str(item).strip()]
        else:
            args["evidence_ids"] = []

    elif action == "validate":
        candidate_id = str(raw_args.get("candidate_id") or "").strip()
        if not candidate_id:
            return None, "validate 缺少 args.candidate_id"
        args["candidate_id"] = candidate_id

    elif action == "patch":
        candidate_id = str(raw_args.get("candidate_id") or "").strip()
        span_text = str(raw_args.get("span_text") or "")
        if not candidate_id:
            return None, "patch 缺少 args.candidate_id"
        if not span_text.strip():
            return None, "patch 缺少 args.span_text"
        operation = str(raw_args.get("operation") or "rewrite_span").strip().lower()
        operation = _OPERATION_ALIASES.get(operation, operation)
        if operation not in PATCH_OPERATIONS:
            return None, f"patch.operation 必须是 {'/'.join(PATCH_OPERATIONS)}"
        new_text = raw_args.get("new_text")
        if new_text is not None:
            new_text = str(new_text)
            if operation == "compress_span" and new_text == "":
                new_text = ""  # 允许整句删除
            elif not new_text.strip():
                return None, "patch.new_text 为空；如果不确定怎么改，请省略 new_text 并写 goal"
        args.update({
            "candidate_id": candidate_id,
            "span_text": span_text,
            "operation": operation,
            "goal": str(raw_args.get("goal") or "").strip()[:500],
        })
        if new_text is not None:
            args["new_text"] = new_text

    elif action == "rewrite":
        candidate_id = str(raw_args.get("candidate_id") or "").strip()
        if not candidate_id:
            return None, "rewrite 缺少 args.candidate_id"
        raw_strategy = str(raw_args.get("strategy") or "faithful").strip()
        strategy_key = raw_strategy.lower()
        strategy = _STRATEGY_ALIASES.get(strategy_key, strategy_key)
        if strategy not in STRATEGIES:
            return None, f"rewrite.strategy 必须是 {'/'.join(STRATEGIES)}"
        args.update({
            "candidate_id": candidate_id,
            "strategy": strategy,
            "instructions": str(raw_args.get("instructions") or "").strip()[:600],
        })

    elif action == "select":
        candidate_id = str(raw_args.get("candidate_id") or "").strip()
        if not candidate_id:
            return None, "select 缺少 args.candidate_id"
        args["candidate_id"] = candidate_id

    elif action == "finish":
        candidate_id = str(raw_args.get("candidate_id") or "").strip()
        args["candidate_id"] = candidate_id
        args["summary"] = str(raw_args.get("summary") or raw_args.get("reason") or "").strip()[:500]

    elif action == "ask_human":
        question = str(raw_args.get("question") or "").strip()
        if not question:
            return None, "ask_human 缺少 args.question"
        options = raw_args.get("options")
        if isinstance(options, list):
            args["options"] = [str(item)[:200] for item in options[:4]]
        else:
            args["options"] = []
        args["question"] = question[:500]

    return {"action": action, "args": args, "reason": reason}, None


def action_signature(action: Dict[str, Any]) -> str:
    """用于检测重复动作；query 做归一化，避免同义空格反复查。"""
    name = action.get("action")
    args = dict(action.get("args") or {})
    if name == "search_style":
        args["query"] = re.sub(r"\s+", "", str(args.get("query") or ""))
        args["k"] = args.get("k", 3)
    return json.dumps({"action": name, "args": args}, ensure_ascii=False, sort_keys=True)
