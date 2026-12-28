"""全局可调配置：LLM 价格与观测默认值。

价格通过环境变量注入，单位为「美元 / 百万 Token」；未配置或配置非法时按 0 计算，不报错。
"""

import json
import os

_DEEPSEEK_KEY_PLACEHOLDERS = {
    "your_deepseek_api_key_here",
    "sk-xxxxxxxxxxxxxxxx",
    "change-me",
}


def normalize_deepseek_key(value: str = "") -> str:
    """把空值和 .env 模板占位符统一视为「未配置」，避免误以为已配置 Key。"""
    key = str(value or "").strip()
    if not key or key.lower() in _DEEPSEEK_KEY_PLACEHOLDERS:
        return ""
    return key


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

# 检索模式：style = 文风优先（默认）；hybrid = 旧的向量+关键词混合检索，留作对比
RETRIEVAL_MODE = str(os.getenv("NOVEL_RETRIEVAL_MODE", "style") or "style").strip().lower()

# 记忆库检索最低语义相似度；命中人名/设定词时不受这个门槛限制
MEMORY_MIN_RELEVANCE = float(os.getenv("NOVEL_MEMORY_MIN_RELEVANCE", "0.35"))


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


# 单风格每段注入的风格参考条数（默认 4 条；可在 .env 用 NOVEL_STYLE_REFERENCE_K 调整）
STYLE_REFERENCE_K = max(1, min(_read_int("NOVEL_STYLE_REFERENCE_K", 4), 8))
# 多风格融合时每段注入的参考总条数（默认 7 条）
STYLE_MULTI_REFERENCE_K = max(2, min(_read_int("NOVEL_STYLE_MULTI_REFERENCE_K", 7), 12))


def get_style_reference_k(default: int = STYLE_REFERENCE_K) -> int:
    return max(1, min(int(default or 4), 8))


def get_multi_style_reference_k(default: int = STYLE_MULTI_REFERENCE_K) -> int:
    return max(2, min(int(default or 7), 12))


# 阶段 B 接口保护：/api/v1/runs 每分钟最多创建多少个任务（按用户；0 表示不限）
AGENT_RATE_LIMIT_PER_MINUTE = _read_int("AGENT_RATE_LIMIT_PER_MINUTE", 30)
# 每日 Token / 成本上限：默认 0（不限），不限制一天能润色多少段；
# 只有在对外提供服务、需要成本兜底时才在 .env 里显式配置。
AGENT_DAILY_TOKEN_CAP = _read_int("AGENT_DAILY_TOKEN_CAP", 0)
AGENT_GLOBAL_DAILY_TOKEN_CAP = _read_int("AGENT_GLOBAL_DAILY_TOKEN_CAP", 0)
AGENT_DAILY_COST_CAP_USD = _read_float("AGENT_DAILY_COST_CAP_USD", 0.0)
AGENT_GLOBAL_DAILY_COST_CAP_USD = _read_float("AGENT_GLOBAL_DAILY_COST_CAP_USD", 0.0)
# 单章 Token 上限：整章润色按每段 5000 预留，默认最多 80 段（80 × 5000 = 40 万）
AGENT_CHAPTER_TOKEN_CAP = _read_int("AGENT_CHAPTER_TOKEN_CAP", 400000)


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
