"""风格卡修改记录、冲突与保留条数的单元测试。"""

import style_card_store
from style_card_store import (
    active_edits,
    apply_choice_to_card,
    base_source_hash,
    clear_pending_conflicts,
    delete_style_record,
    history,
    load_record,
    parse_card_sections,
    pending_conflicts,
    record_edit,
    rename_style_record,
    resolve_conflict,
    section_diff,
    serialize_card_sections,
    set_pending_conflicts,
)

CARD_V1 = """【用词】
特征：口语化。
避免：堆砌辞藻。

【句式】
特征：长短句交替。
避免：通篇长句。"""

CARD_V2 = """【用词】
特征：更口语化，带调侃。
避免：堆砌辞藻。

【句式】
特征：长短句交替。
避免：通篇长句。"""

NEW_CARD = """【用词】
特征：新卡的口语化描述。
避免：堆砌网络词。

【句式】
特征：新卡句式描述。
避免：通篇长句。

【语气】
特征：冷幽默。"""


def test_parse_and_serialize_roundtrip():
    sections = parse_card_sections(CARD_V1)
    assert [item["title"] for item in sections] == ["用词", "句式"]
    assert serialize_card_sections(sections) == CARD_V1


def test_section_diff_only_reports_changed_section():
    changes = section_diff(CARD_V1, CARD_V2)
    assert len(changes) == 1
    assert changes[0]["section"] == "用词"
    assert "口语化。" in changes[0]["before"]
    assert "更口语化" in changes[0]["after"]


def test_record_edit_supersedes_previous_same_section(tmp_path):
    record_edit("风格A", CARD_V1, CARD_V2, source="user", base_dir=tmp_path)
    edits = active_edits("风格A", base_dir=tmp_path)
    assert len(edits) == 1
    assert edits[0]["section"] == "用词"

    CARD_V3 = CARD_V2.replace("更口语化，带调侃。", "最口语化。")
    record_edit("风格A", CARD_V2, CARD_V3, source="agent", base_dir=tmp_path)
    edits = active_edits("风格A", base_dir=tmp_path)
    assert len(edits) == 1
    assert "最口语化" in edits[0]["after"]
    all_edits = history("风格A", base_dir=tmp_path)
    statuses = {item["status"] for item in all_edits}
    assert "superseded" in statuses
    assert "active" in statuses


def test_pending_conflict_resolve_mine_and_new(tmp_path):
    record_edit("风格B", CARD_V1, CARD_V2, source="user", base_dir=tmp_path)
    edits = active_edits("风格B", base_dir=tmp_path)
    conflicts = set_pending_conflicts(
        "风格B",
        [{"edit_id": edits[0]["id"], "reason": "用词描述不同", "new_card_text": "新卡的口语化描述。"}],
        base_dir=tmp_path,
    )
    assert len(pending_conflicts("风格B", base_dir=tmp_path)) == 1
    conflict = conflicts[0]

    updated, remaining, resolved = resolve_conflict(
        "风格B", NEW_CARD, conflict["conflict_id"], "mine", base_dir=tmp_path
    )
    assert resolved["section"] == "用词"
    assert remaining == []
    assert "更口语化，带调侃" in updated
    assert "新卡的口语化描述" not in updated
    assert "冷幽默" in updated
    assert active_edits("风格B", base_dir=tmp_path)[0]["resolution"] == "mine"

    # 选择用新卡时，旧修改作废，不再参与后续合并
    record_edit("风格C", CARD_V1, CARD_V2, source="user", base_dir=tmp_path)
    edit_c = active_edits("风格C", base_dir=tmp_path)[0]
    conflict_c = set_pending_conflicts(
        "风格C",
        [{"edit_id": edit_c["id"], "reason": "冲突", "new_card_text": "新卡描述"}],
        base_dir=tmp_path,
    )[0]
    updated_c, remaining_c, _ = resolve_conflict(
        "风格C", NEW_CARD, conflict_c["conflict_id"], "new", base_dir=tmp_path
    )
    assert remaining_c == []
    assert updated_c == NEW_CARD
    assert active_edits("风格C", base_dir=tmp_path) == []


def test_apply_choice_both_appends_user_text():
    conflict = {
        "section": "用词",
        "user_change": {"before": "口语化。", "after": "特征：更口语化，带调侃。"},
    }
    merged = apply_choice_to_card(NEW_CARD, conflict, "both")
    assert "新卡的口语化描述" in merged
    assert "更口语化，带调侃" in merged


def test_history_limit_keeps_active_and_recent_resolved(tmp_path, monkeypatch):
    monkeypatch.setenv("STYLE_CARD_EDIT_HISTORY_LIMIT", "5")
    current = CARD_V1
    for index in range(8):
        updated = current.replace("口语化。", f"口语化{index}。")
        record_edit("风格D", current, updated, source="user", base_dir=tmp_path)
        current = updated
    record = load_record("风格D", base_dir=tmp_path)
    edits = record["edits"]
    assert len(edits) <= 6
    assert any(item["status"] == "active" for item in edits)


def test_clear_pending_conflicts_marks_conflict_superseded(tmp_path):
    record_edit("风格E", CARD_V1, CARD_V2, source="user", base_dir=tmp_path)
    edit = active_edits("风格E", base_dir=tmp_path)[0]
    set_pending_conflicts("风格E", [{"edit_id": edit["id"], "reason": "冲突"}], base_dir=tmp_path)
    clear_pending_conflicts("风格E", base_dir=tmp_path)
    assert pending_conflicts("风格E", base_dir=tmp_path) == []
    assert active_edits("风格E", base_dir=tmp_path) == []


def test_rename_and_delete_record(tmp_path):
    record_edit("旧风格", CARD_V1, CARD_V2, source="user", base_dir=tmp_path)
    rename_style_record("旧风格", "新风格", base_dir=tmp_path)
    assert load_record("旧风格", base_dir=tmp_path)["edits"] == []
    assert len(load_record("新风格", base_dir=tmp_path)["edits"]) == 1
    delete_style_record("新风格", base_dir=tmp_path)
    assert load_record("新风格", base_dir=tmp_path)["edits"] == []


def test_base_source_hash_strips_prefix():
    assert base_source_hash("manual:abc123:v4_concise") == "abc123:v4_concise"
    assert base_source_hash("pending:abc123:v4_concise") == "abc123:v4_concise"
    assert base_source_hash("abc123:v4_concise") == "abc123:v4_concise"
    assert style_card_store.section_diff(CARD_V1, CARD_V1) == []
