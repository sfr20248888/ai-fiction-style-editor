"""质量门禁规则测试（纯规则，不调模型）。"""

from quality_gate import evaluate_gate_reasons, resolve_gate_thresholds


def test_gate_thresholds_high_and_medium():
    assert resolve_gate_thresholds("high", "normal", 100) == (0.85, 1.7)
    assert resolve_gate_thresholds("high", "condense", 100) == (0.65, 0.9)
    assert resolve_gate_thresholds("high", "expand", 40) == (0.75, 4.0)
    assert resolve_gate_thresholds("high", "expand", 100) == (0.75, 1.8)

    assert resolve_gate_thresholds("medium", "normal", 100) == (0.7, 1.8)
    assert resolve_gate_thresholds("medium", "condense", 100) == (0.5, 0.95)
    assert resolve_gate_thresholds("medium", "expand", 40) == (0.6, 5.0)
    assert resolve_gate_thresholds("medium", "expand", 100) == (0.6, 2.0)


def test_low_gate_never_retries():
    reasons = evaluate_gate_reasons(
        "原文" * 20,
        {"content_similarity": 0.1, "length_ratio": 9.0, "char_similarity": 1.0},
        "low",
        "normal",
    )
    assert reasons == []


def test_semantic_deviation_triggers_retry():
    reasons = evaluate_gate_reasons(
        "原文" * 20,
        {"content_similarity": 0.6, "length_ratio": 1.0, "char_similarity": 0.5},
        "medium",
        "normal",
    )
    assert len(reasons) == 1
    assert "语义相似度" in reasons[0]


def test_expand_overflow_uses_short_text_limit():
    short_source = "短句" * 10  # 20 字，小于 60
    # medium + expand 短文本上限 5 倍，6 倍应被拦下
    reasons = evaluate_gate_reasons(
        short_source,
        {"content_similarity": 0.9, "length_ratio": 6.0, "char_similarity": 0.2},
        "medium",
        "expand",
    )
    assert len(reasons) == 1
    assert "扩写失控" in reasons[0]

    long_source = "原文" * 50  # 100 字，上限 2 倍
    reasons = evaluate_gate_reasons(
        long_source,
        {"content_similarity": 0.9, "length_ratio": 2.1, "char_similarity": 0.2},
        "medium",
        "expand",
    )
    assert len(reasons) == 1
    assert "扩写失控" in reasons[0]


def test_condense_not_short_enough_triggers_retry():
    reasons = evaluate_gate_reasons(
        "原文" * 20,
        {"content_similarity": 0.8, "length_ratio": 0.99, "char_similarity": 0.9},
        "medium",
        "condense",
    )
    assert len(reasons) == 1
    assert "精简不足" in reasons[0]


def test_near_copy_blocked_only_for_long_enough_source():
    long_source = "原文" * 20  # 40 字，达到 30 字门槛
    reasons = evaluate_gate_reasons(
        long_source,
        {"content_similarity": 0.99, "length_ratio": 1.0, "char_similarity": 0.99},
        "high",
        "normal",
    )
    assert len(reasons) == 1
    assert "几乎照抄" in reasons[0]

    short_source = "原文" * 10  # 20 字，不足 30 字，不按照抄拦截
    reasons = evaluate_gate_reasons(
        short_source,
        {"content_similarity": 0.99, "length_ratio": 1.0, "char_similarity": 0.99},
        "high",
        "normal",
    )
    assert reasons == []


def test_prompt_style_rhetoric_allowed_without_plot_change():
    import engine as engine_module
    from agent.tools import CREATIVITY_PRESETS, resolve_constraints

    expand_rule = engine_module.PolishingEngine.build_polish_mode_constraint("expand")
    assert "风格性修辞" in expand_rule
    assert "严禁新增原文没有的情节与比喻" not in expand_rule

    resolved = resolve_constraints("normal", "原文" * 50, None)
    assert resolved["max_ratio"] == 1.8
    assert CREATIVITY_PRESETS["standard"]["max_ratio"] == 1.5
    assert CREATIVITY_PRESETS["bold"]["max_ratio"] == 1.8


def test_passing_metrics_no_retry():
    reasons = evaluate_gate_reasons(
        "原文" * 20,
        {"content_similarity": 0.9, "length_ratio": 1.1, "char_similarity": 0.6},
        "high",
        "normal",
    )
    assert reasons == []
