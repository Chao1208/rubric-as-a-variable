"""`lib.io` 单元测试（全部在 tmp_path 上，不碰项目数据）。

撰写者：develop agent　时间：2026-09-10 18:47
"""
from __future__ import annotations

import csv
import json

import pytest

from lib import io as lio


def _write(p, lines):
    p.write_text("".join(l + "\n" for l in lines), encoding="utf-8")
    return p


# ------------------------------------------------------------------- jsonl
def test_read_jsonl_skips_blank_lines(tmp_path):
    p = _write(tmp_path / "a.jsonl", ['{"x":1}', "", '{"x":2}', "   "])
    assert lio.read_jsonl(p) == [{"x": 1}, {"x": 2}]


def test_read_jsonl_error_policies(tmp_path):
    p = _write(tmp_path / "a.jsonl", ['{"x":1}', "{半行", '{"x":2}'])
    with pytest.raises(json.JSONDecodeError):
        lio.read_jsonl(p)                              # 51 的严格口径
    assert lio.read_jsonl(p, on_error="skip") == [{"x": 1}, {"x": 2}]   # 49 的容忍口径
    with pytest.raises(ValueError):
        lio.read_jsonl(p, on_error="ignore")


def test_write_jsonl_and_atomic(tmp_path):
    p = tmp_path / "sub" / "out.jsonl"
    assert lio.write_jsonl(p, [{"a": "中"}, {"a": 2}], atomic=True) == 2
    assert lio.read_jsonl(p) == [{"a": "中"}, {"a": 2}]
    assert "中" in p.read_text(encoding="utf-8")        # ensure_ascii=False
    assert list(tmp_path.glob("sub/*.tmp")) == []       # 临时文件已清理


def test_jsonl_appender_resumes(tmp_path):
    p = tmp_path / "r.jsonl"
    with lio.JsonlAppender(p) as w:
        w.write({"i": 1})
        # flush 后即可被另一个读者看到（续跑的关键）
        assert lio.read_jsonl(p) == [{"i": 1}]
        w.write({"i": 2})
        assert w.n == 2
    with lio.JsonlAppender(p) as w:                     # 第二次进入是 append 而非覆盖
        w.write({"i": 3})
    assert [r["i"] for r in lio.read_jsonl(p)] == [1, 2, 3]


def test_jsonl_appender_requires_with_block(tmp_path):
    w = lio.JsonlAppender(tmp_path / "x.jsonl")
    with pytest.raises(AssertionError):
        w.write({"a": 1})


# --------------------------------------------------------------------- csv
def test_write_csv_union_covers_heterogeneous_rows(tmp_path):
    p = tmp_path / "u.csv"
    rows = [{"a": 1, "b": 2}, {"a": 3, "c": 4}]         # 48 的 ablation 场景
    assert lio.write_csv(p, rows) == 2
    with open(p, encoding="utf-8") as f:
        got = list(csv.DictReader(f))
    assert list(got[0].keys()) == ["a", "b", "c"]
    assert got[1] == {"a": "3", "b": "", "c": "4"}


def test_write_csv_fields_from_first_drops_extra_keys(tmp_path):
    p = tmp_path / "f.csv"
    rows = [{"a": 1}, {"a": 2, "b": 9}]
    lio.write_csv(p, rows, fields_from="first")         # 49 / G1 的旧行为
    assert p.read_text(encoding="utf-8").splitlines()[0] == "a"


def test_write_csv_explicit_fields_ignores_extras(tmp_path):
    p = tmp_path / "e.csv"
    lio.write_csv(p, [{"a": 1, "junk": 2}], ["a"])      # extrasaction="ignore" 必需
    assert p.read_text(encoding="utf-8").splitlines() == ["a", "1"]


def test_write_csv_empty_rows_creates_nothing(tmp_path):
    p = tmp_path / "none.csv"
    assert lio.write_csv(p, []) == 0
    assert not p.exists()


def test_write_csv_rejects_bad_fields_from(tmp_path):
    with pytest.raises(ValueError):
        lio.write_csv(tmp_path / "x.csv", [{"a": 1}], fields_from="last")


# ---------------------------------------------------------------- 原子写
def test_atomic_write_text_replaces_in_place(tmp_path):
    p = tmp_path / "t.txt"
    lio.atomic_write_text(p, "第一版")
    lio.atomic_write_text(p, "第二版")
    assert p.read_text(encoding="utf-8") == "第二版"
    assert [q.name for q in tmp_path.iterdir()] == ["t.txt"]


def test_atomic_write_json_uses_default_hook(tmp_path):
    import numpy as np
    p = tmp_path / "t.json"
    lio.atomic_write_json(p, {"v": np.float64(0.5)}, default=float)
    assert json.loads(p.read_text(encoding="utf-8")) == {"v": 0.5}


# ------------------------------------------------------------- 元数据 join
ITEMS = [
    {"item_id": "zh_factqa_01_c01__strong", "response_id": "zh_factqa_01_strong",
     "criterion_id": "zh_factqa_01_c01", "task_id": "zh_factqa_01",
     "family_id": "zh_factqa_01_c01", "variant_type": "gold"},
    {"item_id": "zh_creative_10_M5_01__weak", "response_id": "zh_creative_10_weak",
     "criterion_id": "zh_creative_10_M5_01", "task_id": "zh_creative_10",
     "family_id": "zh_creative_10_grp", "variant_type": "M5"},
]


def test_load_items_adds_strength(tmp_path):
    p = tmp_path / "items.jsonl"
    lio.write_jsonl(p, ITEMS)
    items = lio.load_items(p)
    assert items["zh_factqa_01_c01__strong"]["strength"] == "strong"
    assert items["zh_creative_10_M5_01__weak"]["strength"] == "weak"
    assert "strength" not in lio.load_items(p, add_strength=False)["zh_factqa_01_c01__strong"]


def test_join_items_prefix_protects_platform_task_id(tmp_path):
    p = tmp_path / "items.jsonl"
    lio.write_jsonl(p, ITEMS)
    items = lio.load_items(p)
    human = [{"item_id": "zh_factqa_01_c01__strong", "task_id": 769900}]
    out = lio.join_items(human, items, ("task_id",), prefix="item_")
    assert out[0]["task_id"] == 769900                  # 平台任务号原样保留
    assert out[0]["item_task_id"] == "zh_factqa_01"     # 真 task 落在带前缀的新列
    # 不加前缀就会被真 task 覆盖 —— 这正是必须显式传 prefix 的原因
    assert lio.join_items(human, items, ("task_id",))[0]["task_id"] == "zh_factqa_01"


def test_join_items_on_missing_modes(tmp_path):
    p = tmp_path / "items.jsonl"
    lio.write_jsonl(p, ITEMS)
    items = lio.load_items(p)
    rows = [{"item_id": "不存在"}]
    with pytest.raises(KeyError):
        lio.join_items(rows, items)
    assert lio.join_items(rows, items, on_missing="skip") == []
    assert lio.join_items(rows, items, ("task_id",), on_missing="none")[0]["task_id"] is None
    with pytest.raises(ValueError):
        lio.join_items(rows, items, on_missing="explode")


def test_load_criterion_text_prefers_gold(tmp_path):
    rub = tmp_path / "rubrics.jsonl"
    mut = tmp_path / "mutations.jsonl"
    lio.write_jsonl(rub, [{"criterion_id": "c1", "text": "gold 文本"}])
    lio.write_jsonl(mut, [{"mutation_id": "c1", "text": "撞名的 mutation"},
                          {"mutation_id": "c1_M1", "text": "M1 文本"}])
    txt = lio.load_criterion_text(rub, mut)
    assert txt["c1"] == "gold 文本"          # setdefault 不覆盖 gold
    assert txt["c1_M1"] == "M1 文本"


def test_load_polarity_anchor_m5_anchor_is_always_false(tmp_path):
    p, rub, mut = (tmp_path / "items.jsonl", tmp_path / "r.jsonl", tmp_path / "m.jsonl")
    lio.write_jsonl(p, ITEMS)
    lio.write_jsonl(rub, [{"criterion_id": "zh_factqa_01_c01", "polarity": "negative",
                           "has_fact_anchor": True}])
    lio.write_jsonl(mut, [{"mutation_id": "zh_creative_10_M5_01", "family_id":
                           "zh_creative_10_grp", "variant_type": "M5",
                           "polarity": "positive"}])
    pol, anch = lio.load_polarity_anchor(lio.load_items(p), rub, mut)
    assert pol["zh_factqa_01_c01__strong"] == "negative"
    assert anch["zh_factqa_01_c01__strong"] is True
    assert pol["zh_creative_10_M5_01__weak"] == "positive"
    assert anch["zh_creative_10_M5_01__weak"] is False


def test_load_responses(tmp_path):
    p = tmp_path / "resp.jsonl"
    lio.write_jsonl(p, [{"response_id": "r1", "task_id": "t1", "tier": "strong",
                         "model": "m", "text": "很长的正文"}])
    assert lio.load_responses(p) == {"r1": {"task_id": "t1", "tier": "strong", "model": "m"}}


# ------------------------------------------------------- judge 结果文件读取
JUDGE = [
    {"key": "k1", "item_id": "i1", "status": "ok", "verdict": "MET"},
    {"key": "k2", "item_id": "i2", "status": "error", "verdict": None},
    {"key": "k3", "item_id": "i3", "status": "ok", "verdict": "CANNOT_ASSESS"},
    {"key": "k1", "item_id": "i1", "status": "ok", "verdict": "UNMET"},   # 同键重跑，取最新
]


def test_latest_by_key_last_write_wins():
    got = lio.latest_by_key(JUDGE)
    assert got["k1"]["verdict"] == "UNMET"
    assert set(got) == {"k1", "k2", "k3"}


def test_load_judge_verdicts_default_matches_33_38_43(tmp_path):
    p = tmp_path / "results.jsonl"
    lio.write_jsonl(p, JUDGE)
    assert lio.load_judge_verdicts(p) == {"i1": "UNMET", "i3": "CANNOT_ASSESS"}


def test_load_judge_verdicts_keep_filter_and_zh_and_drop_ca(tmp_path):
    p = tmp_path / "results.jsonl"
    lio.write_jsonl(p, JUDGE)
    assert lio.load_judge_verdicts(p, keep={"i3"}) == {"i3": "CANNOT_ASSESS"}
    assert lio.load_judge_verdicts(p, label="zh") == {"i1": "不满足", "i3": "无法判定"}
    assert lio.load_judge_verdicts(p, label="zh", drop_ca=True) == {"i1": "不满足"}


def test_load_judge_verdicts_dedup_by_item_id_is_g1_behaviour(tmp_path):
    p = tmp_path / "results.jsonl"
    # 同一 item 两次抽样、两个不同 key（noisefloor 场景）
    lio.write_jsonl(p, [{"key": "a", "item_id": "i1", "status": "ok", "verdict": "MET"},
                        {"key": "b", "item_id": "i1", "status": "ok", "verdict": "UNMET"}])
    assert lio.load_judge_verdicts(p, dedup="item_id") == {"i1": "UNMET"}   # 只留最后一次
    assert lio.load_judge_verdicts(p, dedup="key")["i1"] in ("MET", "UNMET")
    with pytest.raises(ValueError):
        lio.load_judge_verdicts(p, dedup="hash")


def test_load_judge_verdicts_tolerates_broken_lines(tmp_path):
    p = tmp_path / "results.jsonl"
    p.write_text('{"key":"a","item_id":"i1","status":"ok","verdict":"MET"}\n{坏行\n',
                 encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        lio.load_judge_verdicts(p)
    assert lio.load_judge_verdicts(p, on_error="skip") == {"i1": "MET"}


def test_draws_by_item_collects_repeats(tmp_path):
    p = tmp_path / "results.jsonl"
    lio.write_jsonl(p, [{"key": "a", "item_id": "i1", "status": "ok", "verdict": "MET"},
                        {"key": "b", "item_id": "i1", "status": "ok", "verdict": "UNMET"},
                        {"key": "c", "item_id": "i1", "status": "error", "verdict": None},
                        {"key": "b", "item_id": "i1", "status": "ok", "verdict": "MET"}])
    got = lio.draws_by_item(p)
    assert sorted(got["i1"]) == ["MET", "MET"]         # key=b 被最新一条覆盖，error 不计
    assert lio.draws_by_item(p, keep={"其它"}) == {}


def test_status_counts_dedups_by_key(tmp_path):
    """缺口成因必须由数据算出：同 key 取最新，被覆盖的旧状态不计入。"""
    p = tmp_path / "results.jsonl"
    lio.write_jsonl(p, [{"key": "a", "item_id": "i1", "status": "ok"},
                        {"key": "b", "item_id": "i1", "status": "error"},
                        {"key": "b", "item_id": "i1", "status": "ok"},
                        {"key": "c", "item_id": "i2", "status": "invalid"}])
    # key=b 的 error 被后来的 ok 覆盖 → 只剩 2 个 ok + 1 个 invalid，error 归零
    assert lio.status_counts(p) == {"ok": 2, "invalid": 1}


# ------------------------------------------------------- 正式批解析件发现
def test_latest_batch_files_picks_latest_stamp_and_ignores_derived(tmp_path):
    for n in ["batch4k_g2_20260915.jsonl", "batch4k_g2_20260916.jsonl", "batch4k_g1_20260915.jsonl",
              "batch4k_g10_20261101.jsonl", "batch4k_g1g2_final.jsonl", "batch4k_g1g2_final_incl4.jsonl",
              "._batch4k_g3_20260921.jsonl", "trial100.jsonl"]:
        (tmp_path / n).write_text("", encoding="utf-8")
    got = lio.latest_batch_files(tmp_path)
    assert list(got) == ["G1", "G2", "G10"]                 # 按组号数值序，不是字典序
    assert got["G2"].name == "batch4k_g2_20260916.jsonl"     # 同组取最新日期戳
    assert list(lio.latest_batch_files(tmp_path, ["g2", "G1"])) == ["G1", "G2"]
    with pytest.raises(KeyError):
        lio.latest_batch_files(tmp_path, ["G7"])


# ------------------------------------------------------- 稳定性臂解析件 / 94 产出发现
def test_stability_wave_files_latest_stamp_numeric_order(tmp_path):
    for n in ["stability_wave2_20261009.jsonl", "stability_wave1_20260924.jsonl", "stability_wave10_20261201.jsonl",
              "stability_wave3_20261016.jsonl", "stability_wave3_20261017.jsonl", "._stability_wave4_20261021.jsonl",
              "stability_wave1_merged.jsonl"]:
        (tmp_path / n).write_text("", encoding="utf-8")
    got = lio.stability_wave_files(tmp_path)
    assert list(got) == [1, 2, 3, 10]                        # 按波号数值序
    assert got[3].name == "stability_wave3_20261017.jsonl"   # 同波取最新日期戳


def test_latest_fidelity_json_most_waves(tmp_path):
    for n in ["94_fidelity_v12_w1.json", "94_fidelity_v12_w12.json", "94_fidelity_v12_w123.json",
              "94_fidelity_v11_w1234.json", "._94_fidelity_v12_w1234.json"]:
        (tmp_path / n).write_text("{}", encoding="utf-8")
    assert lio.latest_fidelity_json(tmp_path).name == "94_fidelity_v12_w123.json"    # 面板不同的不取
    assert lio.latest_fidelity_json(tmp_path, "v11").name == "94_fidelity_v11_w1234.json"
    with pytest.raises(FileNotFoundError):
        lio.latest_fidelity_json(tmp_path, "v9")


# ------------------------------------------------------- 稳定性臂 (assignee, wave) 剔除（143，2026-10-21 develop agent（稳定性臂 a02 敏感性））
def _stab_rows():
    return [{"task_uid": "t1", "assignee": "a01", "wave": 1}, {"task_uid": "t2", "assignee": "a02", "wave": 1},
            {"task_uid": "t3", "assignee": "a02", "wave": 4}, {"task_uid": "t4", "assignee": "a03", "wave": 4},
            {"task_uid": "t5"}]                                    # 缺 assignee / wave 的行不剔除


def test_drop_assignee_wave_default_and_exclusion():
    rows = _stab_rows()
    assert list(lio.drop_assignee_wave(rows, None)) == rows        # 缺省 = 原样
    assert list(lio.drop_assignee_wave(rows, [])) == rows
    got = [r["task_uid"] for r in lio.drop_assignee_wave(rows, [("a02", 4)])]
    assert got == ["t1", "t2", "t4", "t5"]                          # 只去 a02 的第 4 波，原序保留
    got = [r["task_uid"] for r in lio.drop_assignee_wave(rows, [("a02", w) for w in (1, 2, 3, 4)])]
    assert got == ["t1", "t4", "t5"]
    assert [r["task_uid"] for r in lio.drop_assignee_wave(rows, [("a02", "4")])] == ["t1", "t2", "t4", "t5"]  # 波号字符串也认


def test_iter_jsonl_exclude_param_and_context(tmp_path):
    rows = _stab_rows()
    lines = [json.dumps(r) for r in rows]
    stab = _write(tmp_path / "stability_wave4_20261021.jsonl", lines)
    other = _write(tmp_path / "batch4k_g1_20260915.jsonl", lines)
    assert lio.read_jsonl(stab) == rows                             # 默认行为不变
    assert [r["task_uid"] for r in lio.iter_jsonl(stab, exclude=[("a02", 4)])] == ["t1", "t2", "t4", "t5"]
    assert [r["task_uid"] for r in lio.iter_jsonl(other, exclude=[("a02", 4)])] == ["t1", "t2", "t4", "t5"]  # 显式参数对任何文件生效
    with lio.stability_exclusion([("a02", 4)]) as ex:
        assert ex == frozenset({("a02", 4)})
        assert [r["task_uid"] for r in lio.read_jsonl(stab)] == ["t1", "t2", "t4", "t5"]
        assert lio.read_jsonl(other) == rows                        # 上下文只作用于稳定性臂解析件
    assert lio.read_jsonl(stab) == rows                             # 离开上下文即恢复
    with lio.stability_exclusion(None):
        assert lio.read_jsonl(stab) == rows                         # 空名单 = 不剔除
    with pytest.raises(RuntimeError):
        with lio.stability_exclusion([("a02", 4)]):
            raise RuntimeError("x")
    assert lio.read_jsonl(stab) == rows                             # 异常退出也恢复
    bad = _write(tmp_path / "stability_wave1_20260924.jsonl", [lines[0], "{半行", lines[1]])
    with lio.stability_exclusion([("a02", 1)]):
        with pytest.raises(json.JSONDecodeError):
            lio.read_jsonl(bad)                                     # 坏行策略不变
        assert [r["task_uid"] for r in lio.read_jsonl(bad, on_error="skip")] == ["t1"]
