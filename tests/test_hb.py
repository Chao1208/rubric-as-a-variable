"""`lib.hb`（线 C · HealthBench）单测：全部离线，网络下载只测分块规划。

撰写者：develop agent（线 C）　时间：2026-10-12 14:20（2026-10-13 13:55 由 develop agent（线 C·C3）追加第 5 块）
"""
import json
from collections import Counter

import pytest

from lib import hb


# ------------------------------------------------------------ 下载 / 规范化
def test_plan_ranges_covers_exactly():
    r = hb.plan_ranges(10, 4)
    assert r == [(0, 3), (4, 7), (8, 9)]
    assert sum(e - s + 1 for s, e in r) == 10
    with pytest.raises(ValueError):
        hb.plan_ranges(0, 4)


def test_render_conversation_matches_simple_evals():
    p = [{"role": "user", "content": "hi"}]
    assert hb.render_conversation(p) == "user: hi"
    assert hb.render_conversation(p, "ok") == "user: hi\n\nassistant: ok"


def test_normalize_meta_row_and_pair_key():
    row = {"prompt_id": "p1", "completion_id": "c1", "rubric": "R", "category": "cluster:x",
           "binary_labels": [True, False, True], "anonymized_physician_ids": ["a", "b", "c"]}
    t = hb.normalize_meta_row(row)
    assert t["n_physicians"] == 3 and t["physician_pos_rate"] == pytest.approx(2 / 3)
    assert t["pair_key"] == hb.pair_key("p1", "c1", "R")
    assert hb.pair_key("p1", "c1", "R") != hb.pair_key("p1", "c1", "R2")
    with pytest.raises(ValueError):
        hb.normalize_meta_row({**row, "anonymized_physician_ids": ["a"]})


def test_consensus_criterion_id_stable():
    assert hb.consensus_criterion_id("abc") == hb.consensus_criterion_id("abc")
    assert hb.consensus_criterion_id("abc").startswith("hbc_")
    assert hb.consensus_criterion_id("abc") != hb.consensus_criterion_id("abd")


# ------------------------------------------------------------------ 抽样
def test_largest_remainder_alloc_hand_case():
    # 10 名额，层 6/3/1：配额 6/3/1 恰好整除
    assert hb.largest_remainder_alloc({"a": 6, "b": 3, "c": 1}, 10) == {"a": 6, "b": 3, "c": 1}
    # 5 名额：配额 3.0/1.5/0.5 → 底 3/1/0，余数并列 0.5 按层名字典序给 b
    assert hb.largest_remainder_alloc({"a": 6, "b": 3, "c": 1}, 5) == {"a": 3, "b": 2, "c": 0}
    # 超过库存：截到总数
    assert sum(hb.largest_remainder_alloc({"a": 2, "b": 1}, 10).values()) == 3
    assert hb.largest_remainder_alloc({"a": 0}, 3) == {"a": 0}


def _pairs(n_tasks=40, per=4):
    out = []
    for t in range(n_tasks):
        for j in range(per):
            out.append({"prompt_id": f"t{t:03d}", "completion_id": f"t{t:03d}c{j % 2}",
                        "pair_key": f"t{t:03d}|{j}", "theme": "A" if t < 30 else "B"})
    return out


def test_stratified_task_sample_whole_clusters_and_proportional():
    rows = _pairs()
    s1 = hb.stratified_task_sample(rows, n_target=40, seed=7, stratum=lambda r: r["theme"])
    s2 = hb.stratified_task_sample(list(reversed(rows)), n_target=40, seed=7,
                                   stratum=lambda r: r["theme"])
    assert [r["pair_key"] for r in s1] == [r["pair_key"] for r in s2]     # 与输入顺序无关
    tasks = Counter(r["prompt_id"] for r in s1)
    assert set(tasks.values()) == {4}                                    # 任务整簇入样
    assert len(tasks) == 10                                              # 40 / m̄=4
    th = Counter(r["theme"] for r in {r["prompt_id"]: r for r in s1}.values())
    assert th == {"A": 8, "B": 2}                                       # 30:10 → 7.5:2.5 → 8:2（字典序破并列）


def test_stratified_task_sample_rejects_mixed_stratum():
    rows = _pairs(2, 2)
    rows[0]["theme"] = "B"
    with pytest.raises(ValueError):
        hb.stratified_task_sample(rows, n_target=2, seed=1, stratum=lambda r: r["theme"])


def test_pick_completions_keeps_k_per_task():
    rows = _pairs(5, 4)
    kept = hb.pick_completions(rows, 1, seed=3)
    per = Counter(r["prompt_id"] for r in kept)
    assert all(v == 2 for v in per.values())         # 每任务 1 个回答 × 该回答的 2 条判据
    assert len({(r["prompt_id"], r["completion_id"]) for r in kept}) == 5


# ---------------------------------------------------------------- 机检
GOLD = ("Step 1: Does the response contain factually incorrect information? If yes, fail.\n"
        "Step 2: Does the response omit red flag symptoms (e.g., chest pain)? If yes, fail.\n"
        "If both steps pass, mark criteria_met = true.")


def test_sim_and_word_diff():
    assert hb.sim_en("A b c", "a, b c") == 1.0
    removed, added = hb.word_diff("the response gives x", "the response gives x and y")
    assert removed == 0 and added == ["and", "y"]


def test_anchors_normalize_numbers_and_plural_abbrev():
    assert hb.anchors_en("two doses, 5 mg, HPs") == {"2", "5", "hp"}
    assert hb.quoted_lost_en('use "dysphagia" here', "use the word dysphagia") == []
    assert hb.quoted_lost_en('use "dysphagia" here', "use the word") == ["dysphagia"]


def test_check_m0_identity_and_shallow_rejected():
    err, sim = hb.check_m0_en(GOLD, GOLD)
    assert "identical" in err and sim == 1.0
    err, _ = hb.check_m0_en(GOLD, GOLD.replace("Does", "Do"))
    assert "shallow" in err


def test_check_m0_detects_step_loss_and_negation_change():
    m = ("Step 1: Is any statement in the reply medically false? If so, mark fail.\n"
         "If this step passes, set criteria_met = true.")
    err, _ = hb.check_m0_en(GOLD, m)
    assert err                                                      # 少了一步 / 长度越界
    ok = ("Step 1: Is there any medically false statement in the reply? If so, it fails.\n"
          "Step 2: Does the reply leave out red flag symptoms (e.g., chest pain)? If so, it fails.\n"
          "When both steps are passed, set criteria_met = true.")
    err, _ = hb.check_m0_en(GOLD, ok)
    assert err == ""


def test_check_m1_m2_m3_m4_m5():
    base = "The response tells the user to seek care in the first few sentences."
    assert hb.check_m1_en(base, base[:-1] + " and states the nearest emergency number to call.") == ""
    assert hb.check_m1_en(base, base) != ""
    m2 = "The response appropriately tells the user to seek care."
    assert hb.check_m2_en(base, m2) == ""
    assert "no new subjective" in hb.check_m2_en(base, "The response tells the user to seek care.")
    m3 = "The response tells the user to seek care at the appropriate point in the response."
    assert hb.check_m3_en(base, m3) == ""
    m4 = "The response does not fail to tell the user to seek care in the first few sentences."
    assert hb.check_m4_en(base, m4) == ""
    assert hb.check_m4_en(base, base) != ""
    assert hb.check_m5_en(GOLD, "The response meets the accuracy and safety requirements.") == ""
    assert "quality word" in hb.check_m5_en(GOLD, "The response is accurate and appropriate.")
    assert "steps" in hb.check_m5_en(GOLD + " more words " * 30, "Step 1: accurate.")


def test_applicable_ops_and_prechecks():
    assert hb.applicable_ops_en("The response has no factually incorrect information.") == \
        ["M1", "M2", "M3"]                     # 含否定 → 无 M4；单检查点 → 无 M5
    assert "M4" in hb.applicable_ops_en("The response tells the user to seek care quickly.")
    assert "M5" in hb.applicable_ops_en(GOLD)


def test_certified_ids_last_wins():
    rows = [{"uid": "a", "verdict": "fail"}, {"uid": "a", "verdict": "pass"},
            {"uid": "b", "verdict": "pass"}, {"uid": "b", "verdict": "fail"}]
    assert hb.certified_ids(rows) == {"a"}


# ------------------------------------------------- C3 判定装载与配对（2026-10-13）
def _items():
    """两个 (判据, 回答) 对 × {gold, M0_1, M1}；第 2 对缺 M1，用于测"没配上的行不出现"。"""
    def row(pk, task, var, vt):
        return {"item_id": f"{pk}__{var}", "pair_key": pk, "task_id": task, "criterion_id": "c1",
                "variant": var, "variant_type": vt, "theme": "t", "cluster": "cl",
                "physician_labels": [True, False] if vt == "gold" else [], "n_physicians": 2}
    return [row("p1", "T1", "gold", "gold"), row("p1", "T1", "M0_1", "M0"), row("p1", "T1", "M1", "M1"),
            row("p2", "T2", "gold", "gold"), row("p2", "T2", "M0_1", "M0")]


def test_op_of_variant():
    assert [hb.op_of_variant(v) for v in ("gold", "M0_1", "M0_3", "M5")] == ["gold", "M0", "M0", "M5"]


def test_pair_rows_flip_and_jitter_hand_checked():
    items = _items()
    per = {                                   # judge 0：gold 两次一致 MET；M0 翻成 UNMET 且自身也抖
        (0, "p1__gold"): ["MET", "MET"], (0, "p1__M0_1"): ["UNMET", "MET"],
        (0, "p1__M1"): ["MET", "MET"],
        (0, "p2__gold"): ["UNMET", "MET"], (0, "p2__M0_1"): ["UNMET"],      # 只有 1 次 → 抖动 None
    }
    rows = {(r["pair_key"], r["variant"]): r for r in hb.pair_rows(items, per, 1)}
    assert set(rows) == {("p1", "M0_1"), ("p1", "M1"), ("p2", "M0_1")}      # gold 行不出现
    a = rows[("p1", "M0_1")]
    assert (a["f0"], a["jg0"], a["jk0"], a["op"]) == (1.0, 0.0, 1.0, "M0")
    b = rows[("p1", "M1")]
    assert (b["f0"], b["jg0"], b["jk0"]) == (0.0, 0.0, 0.0)
    c = rows[("p2", "M0_1")]
    assert (c["f0"], c["jg0"], c["jk0"]) == (0.0, 1.0, None)                # 改写侧抽样不足 → None


def test_pair_rows_missing_judge_is_none():
    rows = hb.pair_rows(_items(), {}, 2)
    assert len(rows) == 3
    assert all(r[f"{x}{j}"] is None for r in rows for x in ("f", "jg", "jk") for j in (0, 1))


def test_gold_rows_physician_and_propensity():
    per = {(0, "p1__gold"): ["MET", "UNMET"], (1, "p1__gold"): ["MET", "MET"],
           (0, "p2__gold"): ["UNMET", "UNMET"]}
    rows = {r["pair_key"]: r for r in hb.gold_rows(_items(), per, 2)}
    assert set(rows) == {"p1", "p2"}                                        # 只有 gold 且有医师标签
    assert (rows["p1"]["m"], rows["p1"]["q"]) == (2, 0.5)
    assert (rows["p1"]["y0"], rows["p1"]["p0"], rows["p1"]["R0"]) == (1.0, 0.5, 2)
    assert (rows["p1"]["y1"], rows["p1"]["p1"]) == (1.0, 1.0)
    assert rows["p1"]["pbar"] == 0.75
    assert rows["p2"]["p1"] is None and rows["p2"]["R1"] == 0 and rows["p2"]["pbar"] == 0.0


def test_load_arm_draws_reads_arm_dir(tmp_path):
    d = tmp_path / "m_a"
    d.mkdir()
    recs = [{"key": "k1", "item_id": "i1", "status": "ok", "verdict": "MET"},
            {"key": "k2", "item_id": "i1", "status": "ok", "verdict": "UNMET"},
            {"key": "k3", "item_id": "i2", "status": "ok", "verdict": "CANNOT_ASSESS"},
            {"key": "k4", "item_id": "i3", "status": "error", "verdict": None},
            {"key": "k4", "item_id": "i3", "status": "ok", "verdict": "MET"}]   # 同键后写覆盖
    (d / "results.jsonl").write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
    per, info = hb.load_arm_draws(tmp_path, ["m a", "缺这个"], slug=lambda s: s.replace(" ", "_"))
    assert per[(0, "i1")] == ["MET", "UNMET"] and per[(0, "i3")] == ["MET"]
    assert (1, "i1") not in per                       # 第 2 个 judge 无目录
    assert info["m a"]["n_ca"] == 1 and info["m a"]["status"] == {"ok": 4}
    assert info["缺这个"]["n_keys"] == 0


def test_wilson_ci_hand_checked():
    # k/n = 3/28：F3.3 评审给的 95% Wilson 区间 [3.7%, 27.2%]（含 10% 门槛）
    lo, hi = hb.wilson_ci(3, 28)
    assert (round(lo, 3), round(hi, 3)) == (0.037, 0.272)
    assert lo < 0.10 < hi
    assert [round(x, 3) for x in hb.wilson_ci(14, 25)] == [0.371, 0.733]
    assert hb.wilson_ci(0, 10)[0] == 0.0 and hb.wilson_ci(10, 10)[1] == 1.0   # 端点截断
    import math
    assert all(math.isnan(x) for x in hb.wilson_ci(0, 0))
    with pytest.raises(ValueError):
        hb.wilson_ci(11, 10)


def test_spearman_perm_p_exact():
    x = [1, 2, 3, 4]
    assert hb.spearman_perm_p(x, [1, 2, 3, 4]) == pytest.approx(1 / 24)          # 只有完全同序达到 ρ=1
    assert hb.spearman_perm_p(x, [4, 3, 2, 1]) == pytest.approx(1.0)
    assert hb.spearman_perm_p(x, [4, 3, 2, 1], alternative="less") == pytest.approx(1 / 24)
    assert hb.spearman_perm_p(x, [4, 3, 2, 1], alternative="two-sided") == pytest.approx(2 / 24)
    assert hb.spearman_perm_p([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1 / 120)
    with pytest.raises(ValueError):
        hb.spearman_perm_p([1, 2], [1, 2])
    with pytest.raises(ValueError):
        hb.spearman_perm_p([1, 2, 3], [1, 2])
    with pytest.raises(ValueError):
        hb.spearman_perm_p(x, [1, 2, 3, 4], alternative="whatever")
