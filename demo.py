"""在线演示模式：开关、限额、公版演示数据与受限润色。

演示模式与本地完整版共用同一套代码，通过环境变量 ``DEMO_MODE=1`` 开启：

- 访客在页面填写自己的 DeepSeek Key，只保存在浏览器里，随请求头传给后端；
- 后端只用不存：不写入数据库、不写入日志、不保存润色结果；
- 只开放 ``/api/health``、``/api/demo/*`` 和演示页面静态资源，其余接口一律拒绝；
- 演示数据放在独立数据库里，首次启动自动写入公版风格与只读演示作品；
- 限额默认每 IP 每日 20 次、单次最多 500 字、最多 10 段、并发 2。
"""

import copy
import hmac
import logging
import os
import re
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from config import normalize_deepseek_key
from database import (
    add_records as db_add_records,
    count_records_by_style as db_count_records_by_style,
    create_memory as db_create_memory,
    create_memory_chapter as db_create_memory_chapter,
    get_memory_list as db_get_memory_list,
    get_style_card as db_get_style_card,
    list_memory_chapters_for_export as db_list_memory_chapters_for_export,
    save_style_card as db_save_style_card,
)
from library_manager import encode_texts_batched
from quality_gate import evaluate_gate_reasons

logger = logging.getLogger(__name__)

_TRUE_VALUES = {"1", "true", "yes", "on"}

DEMO_WORK_NAME = "演示作品·渡口"
DEMO_CHAPTER_TITLE = "第一章 渡口"

# 输入框默认预填的演示文字：原创短段落，适合改成任意演示风格
DEMO_TEXT = """天还没有亮透，河面上浮着一层薄薄的白雾。
阿青把包袱放在脚边，蹲在渡口的石阶上，看船夫慢吞吞地解缆绳。
她想起三年前离开家的那个早晨，母亲把两个热鸡蛋塞进她手里，只说了一句：路上小心。
如今渡口还是老样子，只是岸边的柳树高了许多。
船夫把竹篙往水里一点，小船轻轻离了岸。
阿青回头望了一眼，村子还睡在雾里，一点声音也没有。"""

# 只读演示作品章节：比预填文字长一些，用来展示“已保存章节”的只读状态
DEMO_CHAPTER_CONTENT = """天还没有亮透，河面上浮着一层薄薄的白雾。
阿青把包袱放在脚边，蹲在渡口的石阶上，看船夫慢吞吞地解缆绳。
她想起三年前离开家的那个早晨，母亲把两个热鸡蛋塞进她手里，只说了一句：路上小心。
那时候她以为，只要过了这条河，日子就会变得不一样。
如今渡口还是老样子，只是岸边的柳树高了许多，石阶上的青苔也厚了。
船夫把竹篙往水里一点，小船轻轻离了岸。
阿青回头望了一眼，村子还睡在雾里，一点声音也没有。
河面上起了细小的波纹，像有人在水底轻轻翻了个身。
她把包袱抱紧了些，低头看见自己的鞋尖已经磨得发白。
船夫忽然开口说：“姑娘，坐稳了，前面水急。”
阿青应了一声，抬起头，看见对岸的轮廓正从雾里一点点显出来。"""

# 公版演示风格与文段：均为已进入公有领域的作品片段
DEMO_STYLES: Dict[str, Dict[str, Any]] = {
    "古典·三国演义": {
        "source": "三国演义",
        "source_file": "三国演义（公版）",
        "excerpts": [
            "话说天下大势，分久必合，合久必分。周末七国分争，并入于秦。及秦灭之后，楚、汉分争，又并入于汉。",
            "滚滚长江东逝水，浪花淘尽英雄。是非成败转头空。青山依旧在，几度夕阳红。",
            "玄德见孔明身长八尺，面如冠玉，头戴纶巾，身披鹤氅，飘飘然有神仙之概。",
            "孔明曰：“将军既帝室之胄，信义著于四海，总揽英雄，思贤如渴。”",
            "关公停盏施礼，曰：“酒且斟下，某去便来。”出帐提刀，飞身上马。",
            "云长曰：“吾视死如归，何惧之有！”",
            "曹操曰：“宁教我负天下人，休教天下人负我。”",
            "玄德曰：“操以急，吾以宽；操以暴，吾以仁；操以谲，吾以忠。”",
            "但见：杀气三时作阵云，寒声一夜传刁斗。",
            "玄德闻言，避席拱手谢曰：“先生之言，顿开茅塞，使备如拨云雾而睹青天。”",
            "玄德曰：“吾得孔明，犹鱼之得水也。”",
            "却说赵云纵马挺枪，杀入重围，左冲右突，如入无人之境。",
        ],
        "card": """【语言质感】
文白相间，简劲有力；叙述多用短句，人物对白多用“曰”“道”，庄重而不拖沓。
【句式节奏】
常用四字短语与对偶句，铺陈气势；战阵、外貌描写喜用整齐排比，读来铿锵。
【用词与意象】
多用“曰、遂、乃、之、者、也”等文言虚词；意象偏重刀马、旌旗、风云、山河，气象开阔。
【对话与叙述】
对白简洁，突出人物身份与性格；叙述客观，少作长篇心理描写，以行动和对白推进情节。""",
    },
    "古典·西游记": {
        "source": "西游记",
        "source_file": "西游记（公版）",
        "excerpts": [
            "混沌未分天地乱，茫茫渺渺无人见。自从盘古破鸿蒙，开辟从兹清浊辨。",
            "那猴王不慌不忙，掣出金箍棒，迎风一晃，碗来粗细。",
            "行者道：“师父，你莫怕，有老孙在此。”",
            "唐僧道：“悟空，出家人慈悲为本，方便为门。”",
            "八戒道：“哥哥，你倒说得轻巧，这担子千斤重，怎生挑得起？”",
            "沙僧道：“大师兄，师父被妖怪摄去了！”",
            "却说那怪把唐僧摄进洞中，叫道：“小的们，把唐僧绑在后洞，待我慢慢蒸了吃。”",
            "好大圣，摇身一变，变做个苍蝇儿，钉在门上听声。",
            "菩萨道：“你这泼猴，又闯祸了。”",
            "只见那山：峰岩重叠，涧壑湾环。虎狼成阵走，麂鹿作群行。",
            "行者道：“妖怪，你孙外公在此，快早送还我师父！”",
            "那呆子听说有吃，一骨碌爬起来，抖抖衣裳，跟着行者便走。",
        ],
        "card": """【语言质感】
口语鲜活，诙谐热闹；白话叙述里夹着韵文和俗语，带着说书人的腔调。
【句式节奏】
对话短促，动作连贯，常用“掣出”“摇身一变”“一骨碌”等动词串联；写景时忽然转入整齐韵语。
【用词与意象】
多神仙妖怪、金箍棒、筋斗云、洞府山岭等意象；称呼富有人情味，如“老孙”“呆子”“师父”。
【对话与叙述】
人物靠对白立住性格：行者机灵顽皮，八戒贪吃偷懒，唐僧迂执慈悲；叙述带调侃，节奏轻快。""",
    },
    "白话·鲁迅": {
        "source": "鲁迅",
        "source_file": "鲁迅（公版）",
        "excerpts": [
            "我翻开历史一查，这历史没有年代，歪歪斜斜的每页上都写着“仁义道德”几个字。",
            "凡事总须研究，才会明白。古来时常吃人，我也还记得，可是不甚清楚。",
            "阿Q没有家，住在未庄的土谷祠里；也没有固定的职业，只给人家做短工。",
            "深蓝的天空中挂着一轮金黄的圆月，下面是海边的沙地，都种着一望无际的碧绿的西瓜。",
            "我冒了严寒，回到相隔二千余里，别了二十余年的故乡去。",
            "时候既然是深冬；渐近故乡时，天气又阴晦了，冷风吹进船舱中，呜呜的响。",
            "孔乙己是站着喝酒而穿长衫的唯一的人。",
            "老栓也向那边看，却只见一堆人的后背；颈项都伸得很长，仿佛许多鸭，被无形的手捏住了的。",
            "希望本是无所谓有，无所谓无的。这正如地上的路；其实地上本没有路，走的人多了，也便成了路。",
            "真的猛士，敢于直面惨淡的人生，敢于正视淋漓的鲜血。",
            "我吃了一吓，赶忙抬起头，却见一个凸颧骨，薄嘴唇，五十岁上下的女人站在我面前。",
            "他只是摇头；脸上虽然刻着许多皱纹，却全然不动，仿佛石像一般。",
        ],
        "card": """【语言质感】
冷峻、克制、准确；白话里保留文言的骨力，不堆砌形容词，句子短而有分量。
【句式节奏】
多用短句和停顿，善用冒号、分号切开层次；叙述平静，结尾常留一句冷话或反问。
【用词与意象】
偏爱具体而略带荒寒的细节：深冬、冷风、破夹袄、石像般的脸；比喻新奇而贴切，常带讽刺。
【对话与叙述】
叙述者冷静观察，偶尔插入自嘲与反讽；人物对白简短，靠动作和神态显出愚昧、麻木或倔强。""",
    },
    "白话·萧红": {
        "source": "萧红",
        "source_file": "萧红（公版）",
        "excerpts": [
            "严冬一封锁了大地的时候，则大地满地裂着口。",
            "我家的院子是很荒凉的。",
            "祖父一天都在后园里边，我也跟着祖父在后园里边。",
            "花开了，就像花睡醒了似的。鸟飞了，就像鸟上天了似的。虫子叫了，就像虫子在说话似的。",
            "一切都活了。都有无限的本领，要做什么，就做什么。要怎么样，就怎么样。都是自由的。",
            "倭瓜愿意爬上架就爬上架，愿意爬上房就爬上房。",
            "黄瓜愿意开一个谎花，就开一个谎花，愿意结一个黄瓜，就结一个黄瓜。",
            "太阳在园子里是特大的，天空是特别高的。",
            "祖父戴一个大草帽，我戴一个小草帽；祖父栽花，我就栽花；祖父拔草，我就拔草。",
            "那河里的水，是常常涨的，一涨起来，两岸的庄稼就都淹了。",
            "小团圆媳妇躺在炕上，黑忽忽的，笑呵呵的。",
            "人生为了什么，才有这样凄凉的夜。",
        ],
        "card": """【语言质感】
朴素、天真、带着孩子气的重复；不雕琢辞藻，却有细密的观察和淡淡的悲凉。
【句式节奏】
句子短，常用“就……就……”“愿意……就……”的回环句式；段落之间留白多，节奏舒缓。
【用词与意象】
多用后园、花草、祖父、太阳、河水等日常意象；颜色和温度写得具体，画面明亮里藏着荒凉。
【对话与叙述】
常以孩童视角叙述，语气亲昵而直白；写人写景不急着评判，让细节自己说话。""",
    },
}


class DemoError(RuntimeError):
    """演示接口可预期的错误，带中文提示和错误码。"""

    def __init__(self, message: str, code: str = "demo_error", status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code


# ------------------------------------------------------------------ 环境配置

def is_demo_mode() -> bool:
    return str(os.getenv("DEMO_MODE", "") or "").strip().lower() in _TRUE_VALUES


def _env_int(name: str, default: int, minimum: int = 0) -> int:
    raw = str(os.getenv(name, "") or "").strip()
    if not raw:
        return default
    try:
        value = int(float(raw))
    except (TypeError, ValueError):
        return default
    return max(minimum, value)


def daily_limit() -> int:
    return _env_int("DEMO_DAILY_LIMIT", 20, minimum=1)


def max_chars() -> int:
    return _env_int("DEMO_MAX_CHARS", 500, minimum=1)


def max_paragraphs() -> int:
    return _env_int("DEMO_MAX_PARAGRAPHS", 10, minimum=1)


def concurrency_limit() -> int:
    return _env_int("DEMO_CONCURRENCY", 2, minimum=1)


def access_code() -> str:
    return str(os.getenv("DEMO_ACCESS_CODE", "") or "").strip()


def trust_proxy() -> bool:
    return str(os.getenv("DEMO_TRUST_PROXY", "") or "").strip().lower() in _TRUE_VALUES


def access_code_ok(code: str) -> bool:
    expected = access_code()
    if not expected:
        return True
    return hmac.compare_digest(str(code or ""), expected)


def client_ip(request: Any) -> str:
    """取访客 IP；只有显式信任反向代理时才读 X-Forwarded-For。"""
    if trust_proxy():
        forwarded = str(request.headers.get("x-forwarded-for", "") or "").strip()
        if forwarded:
            return forwarded.split(",")[0].strip() or "unknown"
    client = getattr(request, "client", None)
    return str(getattr(client, "host", "") or "unknown")


# ------------------------------------------------------------------ 限额与并发

_rate_lock = threading.Lock()
_usage: Dict[str, Dict[str, int]] = {}
_slot_lock = threading.Lock()
_slot_semaphore: Optional[threading.BoundedSemaphore] = None
_slot_limit: Optional[int] = None


def _today_key() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def quota_snapshot(ip: str) -> Dict[str, int]:
    limit = daily_limit()
    with _rate_lock:
        used = int(_usage.get(_today_key(), {}).get(ip, 0))
    return {"daily_limit": limit, "used_today": used, "remaining": max(limit - used, 0)}


def reserve_quota(ip: str) -> Tuple[bool, Dict[str, int]]:
    """检查并占用一次每日额度；超限返回 (False, 当前快照)。"""
    limit = daily_limit()
    today = _today_key()
    with _rate_lock:
        day = _usage.setdefault(today, {})
        used = int(day.get(ip, 0))
        if used >= limit:
            return False, {"daily_limit": limit, "used_today": used, "remaining": 0}
        day[ip] = used + 1
        for key in list(_usage.keys()):
            if key != today:
                _usage.pop(key, None)
        return True, {
            "daily_limit": limit,
            "used_today": used + 1,
            "remaining": max(limit - used - 1, 0),
        }


def release_quota(ip: str) -> None:
    """上游调用失败时退回本次额度，避免访客因 Key 填错被白白扣次数。"""
    with _rate_lock:
        day = _usage.get(_today_key(), {})
        if int(day.get(ip, 0)) > 0:
            day[ip] = int(day.get(ip, 0)) - 1


def _get_semaphore() -> threading.BoundedSemaphore:
    global _slot_semaphore, _slot_limit
    limit = concurrency_limit()
    with _slot_lock:
        if _slot_semaphore is None or _slot_limit != limit:
            _slot_semaphore = threading.BoundedSemaphore(limit)
            _slot_limit = limit
        return _slot_semaphore


def acquire_slot() -> bool:
    return _get_semaphore().acquire(blocking=False)


def release_slot() -> None:
    semaphore = _slot_semaphore
    if semaphore is None:
        return
    try:
        semaphore.release()
    except ValueError:
        pass


def reset_demo_runtime_state() -> None:
    """测试用：清空内存里的每日计数与并发信号量。"""
    global _slot_semaphore, _slot_limit
    with _rate_lock:
        _usage.clear()
    with _slot_lock:
        _slot_semaphore = None
        _slot_limit = None


# ------------------------------------------------------------------ 演示数据

_seed_lock = threading.Lock()


def demo_style_names() -> List[str]:
    return list(DEMO_STYLES.keys())


def list_demo_styles(engine: Any) -> List[Dict[str, Any]]:
    existing = set(engine.get_all_styles())
    styles = []
    for name, info in DEMO_STYLES.items():
        if name not in existing:
            continue
        styles.append({
            "name": name,
            "source": info["source"],
            "excerpt_count": len(info["excerpts"]),
        })
    return styles


def load_demo_work() -> Dict[str, Any]:
    """读取只读演示作品；数据库还没写入时回退到内置文本。"""
    fallback = {
        "name": DEMO_WORK_NAME,
        "chapter_title": DEMO_CHAPTER_TITLE,
        "content": DEMO_CHAPTER_CONTENT,
        "readonly": True,
    }
    try:
        work = next(
            (item for item in db_get_memory_list() if item.get("name") == DEMO_WORK_NAME),
            None,
        )
        if not work:
            return fallback
        chapters = db_list_memory_chapters_for_export(work["id"])
        if not chapters:
            return fallback
        chapter = chapters[0]
        return {
            "name": DEMO_WORK_NAME,
            "chapter_title": str(chapter.get("title") or DEMO_CHAPTER_TITLE),
            "content": str(chapter.get("content") or DEMO_CHAPTER_CONTENT),
            "readonly": True,
        }
    except Exception:  # noqa: BLE001 演示数据读取失败时不影响页面打开
        return fallback


def ensure_demo_seed(engine: Any) -> None:
    """在演示库里写入公版风格、文风卡和只读演示作品；可重复调用。"""
    with _seed_lock:
        added = 0
        for style, info in DEMO_STYLES.items():
            if db_count_records_by_style(style) > 0:
                continue
            excerpts = list(info["excerpts"])
            vectors = encode_texts_batched(engine.model_embed, excerpts, normalize_embeddings=True)
            records = [
                {
                    "excerpt": text,
                    "style_tag": style,
                    "source": info["source"],
                    "source_file": info["source_file"],
                    "added_by": "demo_seed",
                    "embedding": vector,
                }
                for text, vector in zip(excerpts, vectors)
            ]
            added += db_add_records(records)
        if added:
            engine.invalidate_caches()

        for style, info in DEMO_STYLES.items():
            try:
                stored = db_get_style_card(style)
            except Exception:  # noqa: BLE001 读取失败时按未写入处理
                stored = None
            if not stored or not str(stored.get("content") or "").strip():
                db_save_style_card(style, info["card"], "demo_seed")

        work = next(
            (item for item in db_get_memory_list() if item.get("name") == DEMO_WORK_NAME),
            None,
        )
        if not work:
            work = db_create_memory(DEMO_WORK_NAME)
            db_create_memory_chapter(work["id"], DEMO_CHAPTER_TITLE, DEMO_CHAPTER_CONTENT)
        elif not db_list_memory_chapters_for_export(work["id"]):
            db_create_memory_chapter(work["id"], DEMO_CHAPTER_TITLE, DEMO_CHAPTER_CONTENT)


# ------------------------------------------------------------------ 受限润色

def split_demo_paragraphs(text: str) -> List[str]:
    return [part.strip() for part in re.split(r"\n+", str(text or "").strip()) if part.strip()]


def _friendly_upstream_error(error_text: str) -> DemoError:
    raw = str(error_text or "")
    lowered = raw.lower()
    if "401" in raw or "unauthorized" in lowered or "invalid" in lowered:
        return DemoError("DeepSeek Key 无效或已过期，请检查后重试", "invalid_key", 400)
    if "402" in raw or "payment required" in lowered or "insufficient balance" in lowered:
        return DemoError("DeepSeek 账户余额不足，请充值或更换 Key 后重试", "insufficient_balance", 400)
    if "429" in raw:
        return DemoError("DeepSeek 接口请求太频繁（429），请稍等几秒再试", "upstream_busy", 502)
    return DemoError("大模型调用失败，请稍后重试", "upstream_error", 502)


def _evidence_view(items: List[Dict[str, Any]], limit: int = 4) -> List[Dict[str, Any]]:
    result = []
    for item in (items or [])[:limit]:
        result.append({
            "text": str(item.get("text") or ""),
            "source_book": str(item.get("source_book") or ""),
            "scene": str(item.get("scene") or ""),
            "score": round(float(item.get("score") or 0.0), 3),
            "style_fit": round(float(item.get("style_fit") or 0.0), 3),
        })
    return result


def polish_demo_text(
    engine: Any,
    api_key: str,
    text: str,
    style: str,
    polish_mode: str = "normal",
) -> Dict[str, Any]:
    """用访客 Key 在 API 进程内润色小段文字，不排队、不写库、不保存结果。"""
    key = normalize_deepseek_key(api_key)
    if not key:
        raise DemoError("请先填写你自己的 DeepSeek API Key，再点击开始润色", "missing_key", 400)
    if style not in DEMO_STYLES:
        raise DemoError("请选择一个演示风格", "unknown_style", 400)
    paragraphs = split_demo_paragraphs(text)
    if not paragraphs:
        raise DemoError("请先输入要润色的文字", "empty_text", 400)
    if len(text) > max_chars():
        raise DemoError(
            f"演示版单次最多 {max_chars()} 字，当前 {len(text)} 字，请精简后再试",
            "text_too_long",
            400,
        )
    if len(paragraphs) > max_paragraphs():
        raise DemoError(
            f"演示版一次最多 {max_paragraphs()} 段，当前 {len(paragraphs)} 段，请精简后再试",
            "too_many_paragraphs",
            400,
        )
    mode = polish_mode if polish_mode in {"normal", "expand", "condense"} else "normal"

    # 浅拷贝共享向量模型和检索缓存，只替换 Key 并关闭所有写库动作
    visitor_engine = copy.copy(engine)
    visitor_engine.api_key = key
    visitor_engine.persist_usage = False
    visitor_engine.read_only = True

    trace_id = f"demo-{datetime.now().strftime('%Y%m%d%H%M%S%f')}"
    quality_gate = "medium"
    results: List[Dict[str, Any]] = []
    totals = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "latency_ms": 0,
        "http_retries": 0,
        "quality_retries": 0,
    }
    passed_count = 0

    for index, paragraph in enumerate(paragraphs, start=1):
        args = (
            index,
            paragraph,
            style,
            style,
            None,
            "",
            False,
            None,
            mode,
            None,
            quality_gate,
            0.7,
            "master_writer",
        )
        try:
            item = visitor_engine.process_single_paragraph(
                args,
                task_type="demo_polish",
                trace_id=trace_id,
            )
        except Exception as error:  # noqa: BLE001 演示接口统一转成中文提示
            logger.warning("演示润色异常：%s", type(error).__name__)
            raise DemoError("演示润色暂时不可用，请稍后重试", "internal_error", 500) from error

        if item.get("error") and not item.get("polished"):
            raise _friendly_upstream_error(item.get("error") or "")

        evidence_items = []
        try:
            evidence_items = visitor_engine.retrieve_hybrid_evidence(
                paragraph,
                style,
                k=4,
                diversify=True,
            )
        except Exception:  # noqa: BLE001 证据展示失败不影响润色结果
            evidence_items = []

        metrics = item.get("quality_metrics") or {}
        final_reasons = evaluate_gate_reasons(paragraph, metrics, quality_gate, mode)
        passed = not final_reasons and not item.get("error")
        if passed:
            passed_count += 1

        usage = item.get("usage") or {}
        totals["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
        totals["completion_tokens"] += int(usage.get("completion_tokens") or 0)
        totals["total_tokens"] += int(usage.get("total_tokens") or 0)
        totals["latency_ms"] += int(usage.get("latency_ms") or 0)
        totals["http_retries"] += int(usage.get("http_retries") or 0)
        if item.get("auto_retried"):
            totals["quality_retries"] += 1

        results.append({
            "index": index,
            "original": paragraph,
            "polished": str(item.get("polished") or ""),
            "style": style,
            "polish_mode": mode,
            "evidence": _evidence_view(evidence_items),
            "quality_metrics": {
                "length_ratio": float(metrics.get("length_ratio") or 0.0),
                "content_similarity": float(metrics.get("content_similarity") or 0.0),
                "char_similarity": float(metrics.get("char_similarity") or 0.0),
            },
            "quality_passed": passed,
            "quality_reasons": final_reasons,
            "auto_retried": bool(item.get("auto_retried")),
            "retry_reasons": list(item.get("retry_reasons") or []),
            "usage": {
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "total_tokens": int(usage.get("total_tokens") or 0),
                "latency_ms": int(usage.get("latency_ms") or 0),
            },
            "error": str(item.get("error") or ""),
        })

    return {
        "style": style,
        "polish_mode": mode,
        "char_count": len(text),
        "paragraph_count": len(results),
        "passed_count": passed_count,
        "quality_retries": totals["quality_retries"],
        "http_retries": totals["http_retries"],
        "usage": {
            "prompt_tokens": totals["prompt_tokens"],
            "completion_tokens": totals["completion_tokens"],
            "total_tokens": totals["total_tokens"],
            "latency_ms": totals["latency_ms"],
        },
        "paragraphs": results,
    }
