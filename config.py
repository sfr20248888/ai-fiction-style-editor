"""全局可调配置：LLM 价格与观测默认值。

价格通过环境变量注入，单位为「美元 / 百万 Token」；未配置或配置非法时按 0 计算，不报错。
"""

import json
import os


def _read_price(name: str) -> float:
    raw = os.getenv(name, "")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 0.0
    return value if value >= 0 else 0.0


def _read_float(name: str, default: float) -> float:
    raw = os.getenv(name, "")
    if not str(raw).strip():
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


DEEPSEEK_INPUT_PRICE_PER_M = _read_price("DEEPSEEK_INPUT_PRICE_PER_M")
DEEPSEEK_OUTPUT_PRICE_PER_M = _read_price("DEEPSEEK_OUTPUT_PRICE_PER_M")
# 命中前缀缓存的输入单价（通常远低于未命中单价）；未配置时按普通输入价计算，不做折扣
DEEPSEEK_CACHE_HIT_PRICE_PER_M = _read_price("DEEPSEEK_CACHE_HIT_PRICE_PER_M")

# 检索内容相关性下限：参考片段与原文的余弦相似度低于该值时不再注入 Prompt。
# 0.6 依据实测分布选定：真正相关的语料通常 ≥0.65，而「风格像但内容跑题」的片段集中在 0.5~0.6。
# 设为 0 可关闭该过滤（用于 A/B 对比）。
RETRIEVAL_MIN_RELEVANCE = _read_float("NOVEL_RETRIEVAL_MIN_RELEVANCE", 0.6)


def _read_style_thresholds(name: str) -> dict:
    """按风格覆盖相关性下限；支持 JSON 对象或「风格=数值;风格=数值」。"""
    raw = str(os.getenv(name, "") or "").strip()
    if not raw:
        return {}
    data = None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            data = parsed
    except (TypeError, ValueError):
        data = None
    if data is None:
        data = {}
        for part in raw.replace(",", ";").split(";"):
            if "=" not in part:
                continue
            style, value = part.rsplit("=", 1)
            style = style.strip()
            if style:
                data[style] = value.strip()
    result = {}
    for style, value in data.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number >= 0:
            result[str(style).strip()] = number
    return result


STYLE_RETRIEVAL_MIN_RELEVANCE = _read_style_thresholds("NOVEL_RETRIEVAL_MIN_RELEVANCE_BY_STYLE")


def get_retrieval_min_relevance(style: str, override=None) -> float:
    """显式传入的 min_relevance 优先；否则查风格专属阈值，再回退到全局默认。"""
    if override is not None:
        return float(override)
    name = str(style or "").strip()
    if name in STYLE_RETRIEVAL_MIN_RELEVANCE:
        return STYLE_RETRIEVAL_MIN_RELEVANCE[name]
    return RETRIEVAL_MIN_RELEVANCE


def _read_int(name: str, default: int) -> int:
    raw = os.getenv(name, "")
    if not str(raw).strip():
        return default
    try:
        return int(float(raw))
    except (TypeError, ValueError):
        return default


# 阶段 B 接口保护：/api/v1/runs 每分钟最多创建多少个任务（按用户；0 表示不限）
AGENT_RATE_LIMIT_PER_MINUTE = _read_int("AGENT_RATE_LIMIT_PER_MINUTE", 30)
# 每日 Token 上限（0 表示不限）；待执行任务按单任务 budget_tokens 预留
AGENT_DAILY_TOKEN_CAP = _read_int("AGENT_DAILY_TOKEN_CAP", 300000)
AGENT_GLOBAL_DAILY_TOKEN_CAP = _read_int("AGENT_GLOBAL_DAILY_TOKEN_CAP", 3000000)
# 每日成本上限（美元，0 表示不限）；未配置 Token 单价时成本按 0 计，由 Token 上限兜底
AGENT_DAILY_COST_CAP_USD = _read_float("AGENT_DAILY_COST_CAP_USD", 5.0)
AGENT_GLOBAL_DAILY_COST_CAP_USD = _read_float("AGENT_GLOBAL_DAILY_COST_CAP_USD", 50.0)


def estimate_cost_usd(prompt_tokens, completion_tokens, cache_hit_tokens=0) -> float:
    """按百万 Token 单价估算单次调用成本；未配置价格时返回 0。

    cache_hit_tokens 为命中前缀缓存的输入 token 数，按缓存单价计费，
    其余输入 token 按普通输入价计费。
    """
    try:
        prompt = float(prompt_tokens or 0)
        completion = float(completion_tokens or 0)
        hit = float(cache_hit_tokens or 0)
    except (TypeError, ValueError):
        return 0.0

    hit = min(max(hit, 0.0), max(prompt, 0.0))
    hit_price = DEEPSEEK_CACHE_HIT_PRICE_PER_M or DEEPSEEK_INPUT_PRICE_PER_M
    miss = max(prompt - hit, 0.0)
    cost = (
        miss * DEEPSEEK_INPUT_PRICE_PER_M
        + hit * hit_price
        + completion * DEEPSEEK_OUTPUT_PRICE_PER_M
    ) / 1_000_000
    return round(cost, 8)
