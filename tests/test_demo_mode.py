"""在线演示模式：限额、并发、访客 Key 只读润色与公版演示数据。"""

import pytest

import demo
import style_card_store


class FakeEngine:
    """模拟只读润色引擎：记录调用时使用的 Key，不接触真实数据库和模型。"""

    def __init__(self, error=""):
        self.api_key = "server-key"
        self.persist_usage = True
        self.read_only = False
        self.model_embed = object()
        self.calls = []
        self.error = error

    def process_single_paragraph(self, args, task_type="execute", trace_id=None):
        self.calls.append({
            "api_key": self.api_key,
            "persist_usage": self.persist_usage,
            "read_only": self.read_only,
            "args": args,
            "task_type": task_type,
            "trace_id": trace_id,
        })
        if self.error:
            return {
                "polished": "",
                "error": self.error,
                "quality_metrics": {},
                "auto_retried": False,
                "retry_reasons": [],
                "usage": {},
            }
        para = args[1]
        return {
            "polished": "改写后的段落：" + para,
            "quality_metrics": {
                "length_ratio": 1.2,
                "content_similarity": 0.92,
                "char_similarity": 0.35,
            },
            "auto_retried": False,
            "retry_reasons": [],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "latency_ms": 12,
                "http_retries": 0,
            },
            "error": "",
        }

    def retrieve_hybrid_evidence(self, query, style, k=4, diversify=True):
        return [
            {
                "text": "公版参考片段",
                "source_book": "三国演义",
                "scene": "对话",
                "score": 0.88,
                "style_fit": 0.7,
            }
        ]


def test_demo_mode_switch(monkeypatch):
    monkeypatch.delenv("DEMO_MODE", raising=False)
    assert demo.is_demo_mode() is False
    monkeypatch.setenv("DEMO_MODE", "1")
    assert demo.is_demo_mode() is True
    monkeypatch.setenv("DEMO_MODE", "off")
    assert demo.is_demo_mode() is False


def test_access_code_check(monkeypatch):
    monkeypatch.delenv("DEMO_ACCESS_CODE", raising=False)
    assert demo.access_code_ok("")
    assert demo.access_code_ok("anything")

    monkeypatch.setenv("DEMO_ACCESS_CODE", "let-me-in")
    assert demo.access_code_ok("let-me-in")
    assert not demo.access_code_ok("wrong")
    assert not demo.access_code_ok("")


def test_client_ip_trust_proxy(monkeypatch):
    class FakeRequest:
        headers = {"x-forwarded-for": "203.0.113.9, 10.0.0.1"}

        class client:
            host = "127.0.0.1"

    monkeypatch.delenv("DEMO_TRUST_PROXY", raising=False)
    assert demo.client_ip(FakeRequest()) == "127.0.0.1"
    monkeypatch.setenv("DEMO_TRUST_PROXY", "1")
    assert demo.client_ip(FakeRequest()) == "203.0.113.9"


def test_daily_quota_limit_and_refund(monkeypatch):
    monkeypatch.setenv("DEMO_DAILY_LIMIT", "2")
    demo.reset_demo_runtime_state()

    ok, quota = demo.reserve_quota("1.2.3.4")
    assert ok is True
    assert quota == {"daily_limit": 2, "used_today": 1, "remaining": 1}

    ok, quota = demo.reserve_quota("1.2.3.4")
    assert ok is True
    assert quota["remaining"] == 0

    ok, quota = demo.reserve_quota("1.2.3.4")
    assert ok is False
    assert quota["remaining"] == 0

    demo.release_quota("1.2.3.4")
    ok, quota = demo.reserve_quota("1.2.3.4")
    assert ok is True
    assert demo.quota_snapshot("5.6.7.8")["remaining"] == 2


def test_concurrency_limit(monkeypatch):
    monkeypatch.setenv("DEMO_CONCURRENCY", "2")
    demo.reset_demo_runtime_state()
    assert demo.acquire_slot() is True
    assert demo.acquire_slot() is True
    assert demo.acquire_slot() is False
    demo.release_slot()
    assert demo.acquire_slot() is True
    demo.release_slot()
    demo.release_slot()
    demo.release_slot()


def test_split_demo_paragraphs():
    assert demo.split_demo_paragraphs("第一段\n\n第二段\n  \n第三段") == ["第一段", "第二段", "第三段"]
    assert demo.split_demo_paragraphs("") == []


def test_demo_styles_are_public_domain_with_cards():
    assert len(demo.DEMO_STYLES) >= 4
    for name, info in demo.DEMO_STYLES.items():
        assert info["source"]
        assert len(info["excerpts"]) >= 10
        assert len(style_card_store.parse_card_sections(info["card"])) >= 3
        assert name
    assert len(demo.DEMO_TEXT) <= demo.max_chars()
    assert 5 <= len(demo.split_demo_paragraphs(demo.DEMO_TEXT)) <= 10


def test_polish_demo_text_uses_visitor_key_without_writing(monkeypatch):
    monkeypatch.delenv("DEMO_MAX_CHARS", raising=False)
    monkeypatch.delenv("DEMO_MAX_PARAGRAPHS", raising=False)
    engine = FakeEngine()
    result = demo.polish_demo_text(
        engine,
        "sk-visitor-secret",
        "第一段\n第二段",
        "古典·三国演义",
        "normal",
    )

    assert result["paragraph_count"] == 2
    assert result["passed_count"] == 2
    assert result["usage"]["total_tokens"] == 30
    assert result["paragraphs"][0]["evidence"][0]["source_book"] == "三国演义"
    assert result["paragraphs"][0]["quality_passed"] is True

    call = engine.calls[0]
    assert call["api_key"] == "sk-visitor-secret"
    assert call["persist_usage"] is False
    assert call["read_only"] is True
    assert call["args"][2] == "古典·三国演义"
    assert call["args"][3] == "古典·三国演义"
    # 原引擎不受访客 Key 影响
    assert engine.api_key == "server-key"
    assert engine.persist_usage is True
    assert engine.read_only is False


def test_polish_demo_text_validation_errors(monkeypatch):
    engine = FakeEngine()
    with pytest.raises(demo.DemoError) as missing:
        demo.polish_demo_text(engine, "", "第一段", "古典·三国演义")
    assert missing.value.code == "missing_key"

    with pytest.raises(demo.DemoError) as style_error:
        demo.polish_demo_text(engine, "sk-test", "第一段", "不存在的风格")
    assert style_error.value.code == "unknown_style"

    monkeypatch.setenv("DEMO_MAX_CHARS", "5")
    with pytest.raises(demo.DemoError) as too_long:
        demo.polish_demo_text(engine, "sk-test", "超过五个字的文本", "古典·三国演义")
    assert too_long.value.code == "text_too_long"

    monkeypatch.delenv("DEMO_MAX_CHARS", raising=False)
    monkeypatch.setenv("DEMO_MAX_PARAGRAPHS", "2")
    with pytest.raises(demo.DemoError) as too_many:
        demo.polish_demo_text(engine, "sk-test", "一\n二\n三", "古典·三国演义")
    assert too_many.value.code == "too_many_paragraphs"


def test_polish_demo_text_maps_upstream_key_error():
    engine = FakeEngine(error="大模型调用失败：401 Client Error: Unauthorized for url")
    with pytest.raises(demo.DemoError) as error:
        demo.polish_demo_text(engine, "sk-bad", "第一段", "古典·三国演义")
    assert error.value.code == "invalid_key"
    assert error.value.status_code == 400
    assert "Key 无效" in error.value.message
