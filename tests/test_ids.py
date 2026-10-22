"""`lib.ids` 单元测试。撰写者：develop agent　时间：2026-09-10 18:42"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from lib import ids

REPO = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------ item_id 解析
def test_split_and_make_item_id():
    assert ids.split_item_id("zh_factqa_01_c01__strong") == ("zh_factqa_01_c01", "strong")
    assert ids.make_item_id("zh_factqa_01_c01", "weak") == "zh_factqa_01_c01__weak"


def test_split_item_id_rejects_missing_separator():
    with pytest.raises(ValueError):
        ids.split_item_id("zh_factqa_01_c01")


def test_make_item_id_rejects_bad_variant():
    with pytest.raises(ValueError):
        ids.make_item_id("zh_factqa_01_c01", "medium")


def test_variant_aliases_are_the_same_function():
    # variant / tier / strength 是同一件事的三个历史名字
    assert ids.variant_of is ids.tier_of is ids.strength_of
    assert ids.variant_of("zh_creative_10_M5_01__weak") == "weak"


def test_criterion_id_of_keeps_mutation_id_for_m5():
    assert ids.criterion_id_of("zh_creative_10_M5_01__strong") == "zh_creative_10_M5_01"


# --------------------------------------------------- variant_type / family
@pytest.mark.parametrize("any_id,expect", [
    ("zh_factqa_01_c01", "gold"),
    ("zh_factqa_01_c01__strong", "gold"),
    ("zh_creative_01_c01_M1", "M1"),
    ("zh_creative_01_c01_M4__weak", "M4"),
    ("zh_creative_10_M5_01", "M5"),
    ("zh_creative_10_M5_01__weak", "M5"),
    # M0 同义改写对照臂（2026-09-11）：加入前这两条会被误判为 gold
    ("zh_summ_13_c05_M0", "M0"),
    ("zh_summ_13_c05_M0__strong", "M0"),
])
def test_variant_type_of(any_id, expect):
    assert ids.variant_type_of(any_id) == expect


def test_m0_family_id_strips_suffix():
    """M0 的 family_id 必须回到 gold criterion_id，才能与 gold 配对相减。"""
    assert ids.family_id_of("zh_summ_13_c05_M0__strong") == "zh_summ_13_c05"
    assert ids.family_id_of("zh_summ_13_c05__strong") == "zh_summ_13_c05"


def test_m0_absent_from_shared_dicts():
    """M0 故意不进 VARIANT_TYPES / MUT_NAME_ZH —— 37 与 48 拿它们当行序/列名，
    加了会改动已验收的产出。等 M0 分析轮再连同回归一起加。"""
    assert "M0" not in ids.VARIANT_TYPES
    assert "M0" not in ids.MUT_NAME_ZH


@pytest.mark.parametrize("any_id,expect", [
    ("zh_factqa_01_c01", "zh_factqa_01_c01"),
    ("zh_creative_01_c01_M1", "zh_creative_01_c01"),
    ("zh_creative_01_c01_M2__strong", "zh_creative_01_c01"),
    ("zh_creative_10_M5_01", "zh_creative_10_grp"),
])
def test_family_id_of(any_id, expect):
    assert ids.family_id_of(any_id) == expect


# ------------------------------------------------------------- task / 类目
def test_task_domain_category_response():
    iid = "zh_emosupport_07_c03_M2__weak"
    assert ids.task_id_of(iid) == "zh_emosupport_07"
    assert ids.domain_of(iid) == "emosupport"
    assert ids.category_of(iid) == "情感支持"
    assert ids.response_id_of(iid) == "zh_emosupport_07_weak"


def test_task_id_of_rejects_foreign_id():
    with pytest.raises(ValueError):
        ids.task_id_of("en_factqa_01_c01")


# ==================== 已知坑：人工文件的 task_id 不是真 task ====================
def test_platform_task_id_detection():
    # 776 定版文件里 task_id 形如 769900（标注平台任务号）
    assert ids.is_platform_task_id(769900) is True
    assert ids.is_platform_task_id("769900") is True
    assert ids.is_platform_task_id("zh_factqa_01") is False
    assert ids.is_platform_task_id(True) is False      # bool 不算


def test_true_task_id_joins_items():
    items = {"zh_factqa_01_c01__strong": {"task_id": "zh_factqa_01"}}
    assert ids.true_task_id("zh_factqa_01_c01__strong", items) == "zh_factqa_01"


# ------------------------------------------------------------------- slug
def test_model_slug_keeps_dot_and_dash_but_column_slug_does_not():
    assert ids.model_slug("Gemini 3.7 Flash") == "Gemini_3.7_Flash"
    assert ids.model_slug("claude-haiku-4-5-20251001") == "claude-haiku-4-5-20251001"
    # 46 的列名 slug 连 . 和 - 一并替换，两者不可互换
    assert ids.column_slug("Gemini 3.7 Flash") == "Gemini_3_7_Flash"
    assert ids.column_slug("claude-opus-5") == "claude_opus_5"
    assert ids.column_slug("--x--") == "x"


# ------------------------------------------------------------ mutation_id
def test_parse_mutation_id_m1_and_m5():
    assert ids.parse_mutation_id("zh_creative_01_c01_M1") == {
        "task_id": "zh_creative_01", "criterion_id": "zh_creative_01_c01",
        "family_id": "zh_creative_01_c01", "variant_type": "M1"}
    # M5 在 mutations.jsonl 里 criterion_id 为空串，唯一键是 mutation_id
    assert ids.parse_mutation_id("zh_creative_10_M5_01") == {
        "task_id": "zh_creative_10", "criterion_id": None,
        "family_id": "zh_creative_10_grp", "variant_type": "M5"}


def test_parse_mutation_id_rejects_gold():
    with pytest.raises(ValueError):
        ids.parse_mutation_id("zh_factqa_01_c01")


# --------------------------- 与真实数据对账（8,762 条，0 例外） ---------------------------
@pytest.mark.skipif(not (REPO / "data/items.jsonl").exists(),
                    reason="items.jsonl 不在（脱敏发布版可能剔除）")
def test_derivations_match_items_jsonl():
    rows = [json.loads(l) for l in (REPO / "data/items.jsonl").open(encoding="utf-8") if l.strip()]
    assert len(rows) > 1000
    for d in rows:
        iid = d["item_id"]
        assert ids.criterion_id_of(iid) == d["criterion_id"]
        assert ids.variant_type_of(iid) == d["variant_type"]
        assert ids.family_id_of(iid) == d["family_id"]
        assert ids.task_id_of(iid) == d["task_id"]
        assert ids.response_id_of(iid) == d["response_id"]
