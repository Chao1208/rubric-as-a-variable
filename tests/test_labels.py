"""`lib.labels` 单元测试。撰写者：develop agent　时间：2026-09-10 18:44"""
from __future__ import annotations

import pytest

from lib import labels as L


# --------------------------------------------------------------- 标签映射
def test_to_zh_and_to_en_roundtrip():
    for en, zh in (("MET", "满足"), ("UNMET", "不满足"), ("CANNOT_ASSESS", "无法判定")):
        assert L.to_zh(en) == zh
        assert L.to_en(zh) == en


def test_to_zh_strict_and_lenient():
    with pytest.raises(KeyError):
        L.to_zh("WEIRD")
    assert L.to_zh("WEIRD", strict=False) is None
    assert L.to_zh("WEIRD", strict=False, default="无法判定") == "无法判定"


def test_to_en_extended_covers_discard():
    with pytest.raises(KeyError):
        L.to_en("弃用·有争议")
    assert L.to_en("弃用·有争议", extended=True) == "DISCARD"


def test_is_binary():
    assert L.is_binary("MET") and L.is_binary("不满足")
    assert not L.is_binary("CANNOT_ASSESS")
    assert not L.is_binary("平局")


# ----------------------------------------------------------------- 多数票
def test_majority_vote_clear_winner():
    assert L.majority_vote(["MET", "MET", "UNMET"]) == "MET"


def test_majority_vote_tie_semantics_differ():
    votes = ["UNMET", "MET"]           # 平票，且读入序把 UNMET 放在前面
    assert L.majority_vote(votes) == "CANNOT_ASSESS"                    # 48 口径
    assert L.majority_vote(votes, sentinel="平局") == "平局"             # 47 口径
    assert L.majority_vote(votes, tie="lexmin") == "MET"               # 34/35 口径：字典序最小
    assert L.majority_vote(votes, tie="first") == "UNMET"              # 38 口径：依赖读入顺序


def test_majority_vote_empty_and_bad_tie():
    assert L.majority_vote([]) is None
    with pytest.raises(ValueError):
        L.majority_vote(["MET"], tie="whatever")


def test_n_agree_unanimous_consensus_bin():
    assert L.n_agree(["满足"] * 4 + ["不满足"]) == 4
    assert L.n_agree([]) == 0
    assert L.unanimous(["满足"] * 5) is True
    assert L.unanimous(["满足", "不满足"]) is False
    assert L.unanimous([]) is False
    assert L.consensus_bin(3) == "3/5"


def test_panel_majority_skips_items_without_any_vote():
    preds = {"m1": {"a": "MET", "b": "UNMET"},
             "m2": {"a": "MET"},
             "m3": {"a": "UNMET", "b": "UNMET"}}
    out = L.panel_majority(preds)
    assert out == {"a": "MET", "b": "UNMET"}
    # 指定 item_ids 时，无人投票的 item 不出现在结果里
    assert L.panel_majority(preds, item_ids=["a", "zzz"]) == {"a": "MET"}
    # 限定 models 子集
    assert L.panel_majority(preds, models=["m1", "m3"]) == {
        "a": "CANNOT_ASSESS", "b": "UNMET"}


# --------------------------------------------- polarity 有向 credit（48 口径）
@pytest.mark.parametrize("verdict,polarity,expect", [
    ("MET", "positive", 1.0),
    ("UNMET", "positive", 0.0),
    ("MET", "negative", 0.0),        # negative 判据 MET = 确实犯了这个错 → 扣分
    ("UNMET", "negative", 1.0),
])
def test_credit_polarity_directed(verdict, polarity, expect):
    assert L.credit(verdict, polarity) == expect


def test_credit_accepts_chinese_labels():
    assert L.credit("满足", "positive") == 1.0
    assert L.credit("不满足", "negative") == 1.0


@pytest.mark.parametrize("ca,expect", [("zero", 0.0), ("half", 0.5), ("drop", None)])
def test_credit_cannot_assess_policies(ca, expect):
    assert L.credit("CANNOT_ASSESS", "positive", ca) == expect
    assert L.credit("无法判定", "negative", ca) == expect


def test_credit_rejects_bad_args():
    with pytest.raises(ValueError):
        L.credit("MET", "neutral")
    with pytest.raises(ValueError):
        L.credit("MET", "positive", "quarter")


def test_agreement_across_label_spaces():
    assert L.agreement("MET", "满足") is True
    assert L.agreement("UNMET", "满足") is False
    assert L.agreement("满足", "满足") is True
