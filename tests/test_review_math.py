"""数学家审阅复算 R8–R10（v0.5.1 审阅 B1 / M1 / M2）新增函数的手算单测。

撰写者：develop agent（数学家审阅复算）　时间：2026-10-19 20:15
覆盖：identifiability.majority_mismatch_prob / truth_null_pair_prob / coerror_truth_null / pairwise_coerror /
excess_diff_bounds；io.splice_marked / html_version_log_append。
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from lib import identifiability as I
from lib import io as libio


# ---------------------------------------------------------------- R8
def test_truth_null_pair_prob_hand():
    # mis = 0：退化为 f_a f_b
    assert I.truth_null_pair_prob(.1, .2, 0.0) == pytest.approx(.02)
    # 手算：f = (.1, .2)，mis = .05 → g = (.05/.9, .15/.9)；P = mis(1−g_a)(1−g_b) + (1−mis)g_a g_b
    ga, gb = .05 / .9, .15 / .9
    hand = .05 * (1 - ga) * (1 - gb) + .95 * ga * gb
    assert hand == pytest.approx(0.0481481, abs=1e-6)
    assert I.truth_null_pair_prob(.1, .2, .05) == pytest.approx(hand)
    # 单调增：dT/dmis = (1−2f_a)(1−2f_b)/(1−2mis)³ > 0
    ms = np.linspace(0, .09, 50)
    t = I.truth_null_pair_prob(.1, .2, ms)
    assert np.all(np.diff(t) > 0)
    h = 1e-6
    num = (I.truth_null_pair_prob(.1, .2, .03 + h) - I.truth_null_pair_prob(.1, .2, .03 - h)) / (2 * h)
    assert num == pytest.approx(.8 * .6 / (1 - .06) ** 3, rel=1e-5)


def test_majority_mismatch_prob_hand_and_degenerate_prior():
    # 均匀先验、5:0：π = 1 − 0.5⁶，样本多数 = 满足 → mis = 0.5⁶
    assert I.majority_mismatch_prob(5, 5, 1, 1) == pytest.approx(0.5 ** 6)
    # 0:5 对称
    assert I.majority_mismatch_prob(0, 5, 1, 1) == pytest.approx(0.5 ** 6)
    # 先验退化边界：先验极度集中在 q ≈ 1（α ≫ β）→ 5:0 项 mis → 0；集中在 q = 0.3 → 5:0 项 mis → 1
    assert I.majority_mismatch_prob(5, 5, 1e4, 1) < 1e-6
    assert I.majority_mismatch_prob(5, 5, 3000, 7000) > 1 - 1e-6


def test_coerror_truth_null_hand():
    # 4 项、2 judge，judge 两人只在项 1 上同时错：f = .25，coerr = .25，null_indep = .0625
    e = np.array([1, 0, 0, 0, 1, 0, 0, 0], float)
    item = np.tile(np.arange(4), 2)
    cell = np.repeat([0, 1], 4)
    r0 = I.coerror_truth_null(e, item, cell, 0.0)
    assert (r0["coerr"], r0["null_indep"], r0["null_truth"]) == pytest.approx((.25, .0625, .0625))
    assert r0["ratio_truth"] == pytest.approx(r0["ratio_indep"]) == pytest.approx(4.0)       # 全票恒为真值 → 原比值
    # mis = .05（常数）：g = .2/.9，null_truth = .05(1−g)² + .95g² = .0625/.81（闭式 truth_null_pair_prob）
    r = I.coerror_truth_null(e, item, cell, .05)
    assert r["null_truth"] == pytest.approx(.0625 / .81)
    assert r["null_truth"] == pytest.approx(float(I.truth_null_pair_prob(.25, .25, .05)))
    assert r["ratio_truth"] == pytest.approx(.25 / (.0625 / .81))
    assert r["ref_inflation"] == pytest.approx(1 / .81)
    assert r["n_cells_clipped"] == 0
    # mis 超过边际错误率（零模型不可行）→ g 截到 0、计数
    assert I.coerror_truth_null(e, item, cell, .3)["n_cells_clipped"] == 2


def test_coerror_truth_null_agrees_with_shared_error_excess_when_mis0():
    rng = np.random.default_rng(3)
    n, J = 300, 4
    e = (rng.random(n * J) < .1).astype(float)
    item, cell = np.tile(np.arange(n), J), np.repeat(np.arange(J), n)
    a, b = I.coerror_truth_null(e, item, cell, 0.0), I.shared_error_excess(e, item, cell)
    assert a["coerr"] == pytest.approx(b["coerr"]) and a["null_indep"] == pytest.approx(b["null"])
    assert a["ratio_indep"] == pytest.approx(b["ratio"])


def test_truth_null_model_recovers_ratio_one():
    """仿真：给定真多数时 judge 独立（错误率 g），样本多数以概率 mis 与真多数相反 →
    以样本多数为参照的原比值 ≫ 1，真多数零模型的比值 ≈ 1。"""
    rng = np.random.default_rng(7)
    n, J, g, mis = 400_000, 3, .02, .01
    flipped = rng.random(n) < mis                                   # 样本多数 ≠ 真多数
    wrong_true = rng.random((n, J)) < g                             # judge 判错真多数（独立）
    e = (wrong_true ^ flipped[:, None]).astype(float).T.ravel()     # 与样本多数相反
    item, cell = np.tile(np.arange(n), J), np.repeat(np.arange(J), n)
    r = I.coerror_truth_null(e, item, cell, mis)
    assert r["ratio_indep"] > 10
    assert r["ratio_truth"] == pytest.approx(1.0, abs=.05)


def test_pairwise_coerror_matches_pooled_on_complete_panel():
    rng = np.random.default_rng(11)
    n, J = 200, 3
    e = (rng.random(n * J) < .15).astype(float)
    item, judge = np.tile(np.arange(n), J), np.repeat(np.arange(J), n)
    mis = np.tile(rng.uniform(0, .05, n), J)
    P, R = I.pairwise_coerror(e, item, judge, judge, mis), I.coerror_truth_null(e, item, judge, mis)
    off = ~np.eye(J, dtype=bool)
    for k in ("coerr", "null_indep", "null_truth"):
        assert P[k][off].mean() == pytest.approx(R[k])
    assert np.isnan(np.diag(P["coerr"])).all()
    assert (P["n"][off] == n).all()
    with pytest.raises(ValueError):
        I.pairwise_coerror([1, 0], [0, 0], [0, 0], [0, 0], 0.0)       # 同一 (项, judge) 两行


# ---------------------------------------------------------------- R9
def test_excess_diff_bounds_hand():
    # Δη̂ = .01；F_k ∈ [.02, .03]，F_g ∈ [.01, .015] → Δex ∈ [.01 − (.03 − .01), .01 − (.02 − .015)] = [−.01, .005]
    b = I.excess_diff_bounds(.01, .01, (.02, .03), (.01, .015))
    assert (b["lo"], b["hi"]) == pytest.approx((-.01, .005))
    # 地板为点（lo = hi）时退化为 Δη̂ − ΔF
    b = I.excess_diff_bounds(.004, .012, (.02, .02), (.01, .01))
    assert (b["lo"], b["hi"]) == pytest.approx((-.006, .002))
    assert np.isnan(I.excess_diff_bounds(0, 0, None, (0, 1))["lo"])


# ---------------------------------------------------------------- 报告追加节
def test_splice_marked_insert_then_replace():
    t = "<h2>A</h2><h2>生成脚本</h2>"
    t1 = libio.splice_marked(t, "X", "<p>1</p>", "<h2>生成脚本")
    assert t1 == "<h2>A</h2><!-- X:begin --><p>1</p><!-- X:end --><h2>生成脚本</h2>"
    t2 = libio.splice_marked(t1, "X", "<p>2</p>", "<h2>生成脚本")
    assert t2.count("X:begin") == 1 and "<p>2</p>" in t2 and "<p>1</p>" not in t2
    with pytest.raises(ValueError):
        libio.splice_marked(t, "X", "b", "<h2>不存在")


def test_html_version_log_append_idempotent():
    log = [{"版本": "v1", "更新时间": "t0", "数据范围": "r", "变化": "首版"}]
    t = ("<table><thead></thead><tbody><tr><td>v1</td></tr></tbody></table>"
         f'<script type="application/json" id="version-log">{json.dumps(log, ensure_ascii=False)}</script>')
    row = {"更新时间": "t1", "数据范围": "r", "变化": "TAG：加一节"}
    t1 = libio.html_version_log_append(t, row, "TAG")
    lg = json.loads(t1.split('id="version-log">')[1].split("</script>")[0])
    assert [r["版本"] for r in lg] == ["v1", "v2"] and t1.count('data-vtag="TAG"') == 1
    t2 = libio.html_version_log_append(t1, dict(row, 更新时间="t2"), "TAG")
    lg2 = json.loads(t2.split('id="version-log">')[1].split("</script>")[0])
    assert [r["版本"] for r in lg2] == ["v1", "v2"] and lg2[1]["更新时间"] == "t2"
    assert t2.count('data-vtag="TAG"') == 1 and "<td>t2</td>" in t2
    with pytest.raises(ValueError):
        libio.html_version_log_append(t, {"变化": "无标签"}, "TAG")


def test_html_version_log_append_after_page_regenerated():
    """原脚本整页重写后版本表行不带 data-vtag（JSON 里仍有该 tag 的行）→ 原位替换同版本号行，不重复追加。"""
    log = [{"版本": "v1", "更新时间": "t0", "数据范围": "r", "变化": "首版"},
           {"版本": "v2", "更新时间": "t1", "数据范围": "r", "变化": "TAG：加一节"}]
    t = ("<table><thead></thead><tbody><tr><td>v1</td><td>t0</td></tr><tr><td>v2</td><td>t1</td></tr></tbody></table>"
         f'<script type="application/json" id="version-log">{json.dumps(log, ensure_ascii=False)}</script>')
    t1 = libio.html_version_log_append(t, {"更新时间": "t9", "数据范围": "r", "变化": "TAG：加一节"}, "TAG")
    assert t1.count("<td>v2</td>") == 1 and t1.count('data-vtag="TAG"') == 1 and "<td>t9</td>" in t1
    assert "<tr><td>v1</td><td>t0</td></tr>" in t1
