"""`lib.formulas` 单元测试：每个公式函数都有**手算可验证**的用例（手算过程写在注释里）。

撰写者：develop agent　时间：2026-09-10 18:58
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from lib import formulas as F


# =============================== 1. 回归侧效应量 ===============================
def test_ame_pp_hand_computed():
    # β = [0, 1]；Xa = [1, 1] → 线性预测 1；Xb = [1, 0] → 0
    # σ(1) = 1/(1+e^-1) = 0.7310585786；σ(0) = 0.5
    # AME = (0.7310585786 − 0.5) × 100 = 23.10585786 pp
    params = np.array([0.0, 1.0])
    Xa = np.array([[1.0, 1.0]])
    Xb = np.array([[1.0, 0.0]])
    assert F.ame_pp(params, Xa, Xb) == pytest.approx(23.10585786, abs=1e-6)


def test_ame_pp_mask_selects_subpopulation():
    # 两行：第 1 行效应 23.1059 pp，第 2 行 Xa == Xb → 效应 0
    params = np.array([0.0, 1.0])
    Xa = np.array([[1.0, 1.0], [1.0, 0.0]])
    Xb = np.array([[1.0, 0.0], [1.0, 0.0]])
    assert F.ame_pp(params, Xa, Xb) == pytest.approx(23.10585786 / 2, abs=1e-6)
    mask = np.array([True, False])
    assert F.ame_pp(params, Xa, Xb, mask) == pytest.approx(23.10585786, abs=1e-6)


def test_odds_ratio_hand_computed():
    assert F.odds_ratio(0.0) == 1.0
    assert F.odds_ratio(math.log(2)) == pytest.approx(2.0)
    assert F.odds_ratio(-math.log(4)) == pytest.approx(0.25)


# ============================ 2. 净敏感性（噪声地板校正） ============================
GOLD = ["MET", "MET", "UNMET"]
MUT = ["UNMET", "UNMET", "UNMET"]


def test_d_self_hand_computed():
    # disc(gold)：3 对中 (0,2)(1,2) 不一致 → 2/3
    # disc(mut) ：全同 → 0
    # D_self = (2/3 + 0) / 2 = 1/3
    assert F.d_self(GOLD, MUT) == pytest.approx(1 / 3)


def test_d_cross_hand_computed():
    # 3×3 = 9 个 (i,j)：gold 的两条 MET 与 mut 的三条 UNMET 全不一致 → 6 个
    # D_cross = 6/9 = 2/3
    assert F.d_cross(GOLD, MUT) == pytest.approx(2 / 3)


def test_net_sensitivity_hand_computed():
    # NetSens = D_cross − D_self = 2/3 − 1/3 = 1/3
    assert F.net_sensitivity(GOLD, MUT) == pytest.approx(1 / 3)


def test_net_sensitivity_can_be_negative():
    # gold 与 Mk 的重测都很不稳（各 2/3），但两侧的判定模式恰好对齐
    # disc(g) = disc(m) = 2/3 → D_self = 2/3
    # D_cross：9 对中 4 对不一致（2 条 MET × 1 条 UNMET + 1 条 UNMET × 2 条 MET）→ 4/9
    # NetSens = 4/9 − 6/9 = −2/9 < 0，改写反而"更稳"，通常是噪声
    g = ["MET", "UNMET", "MET"]
    m = ["MET", "UNMET", "MET"]
    assert F.d_self(g, m) == pytest.approx(2 / 3)
    assert F.d_cross(g, m) == pytest.approx(4 / 9)
    assert F.net_sensitivity(g, m) == pytest.approx(-2 / 9)


def test_d_self_and_d_cross_use_actual_lengths_not_nominal_R():
    """分母必须是实际可用条数，不是名义 R —— 论文式 (1)(2) 曾误写成 C(R,2) 与 R²。

    解析失败 / 拒答 / CANNOT_ASSESS 不进判定流，故两侧长度可不等且均 < R。
    """
    g4 = ["MET", "MET", "MET", "UNMET"]      # |v| = 4，3 对不一致 → 3/C(4,2) = 1/2
    m3 = ["UNMET", "UNMET", "MET"]           # |v| = 3，2 对不一致 → 2/C(3,2) = 2/3
    assert F.d_self(g4, m3) == pytest.approx((1 / 2 + 2 / 3) / 2)
    # 若错用 C(5,2)=10 与 R²=25，两个量都会被系统性低估
    assert F.d_self(g4, m3) != pytest.approx((3 / 10 + 2 / 10) / 2)
    # Δ 的分母是 4×3 = 12；不一致对 = 3 个 MET × 2 个 UNMET + 1 个 UNMET × 1 个 MET = 7
    assert F.d_cross(g4, m3) == pytest.approx(7 / 12)
    assert F.d_cross(g4, m3) != pytest.approx(7 / 25)


def test_net_sensitivity_none_on_insufficient_draws():
    assert F.d_self(["MET"], MUT) is None
    assert F.net_sensitivity(["MET"], MUT) is None
    assert F.d_cross([], MUT) is None


# ---------------- 三分解 θ / ψ / λ（贡献一的数学基础） ----------------
# M0 臂：gold 三次全 MET，M0 改写后两次 MET 一次 UNMET
M0 = ["MET", "MET", "UNMET"]
GOLD3 = ["MET", "MET", "MET"]


def test_over_reaction_hand_computed():
    # θ₀ = ½[disc(GOLD3) + disc(M0)] = ½[0 + 2/3] = 1/3
    # D_cross(GOLD3, M0)：9 对里 gold 的 3 条 MET × M0 的 1 条 UNMET = 3 → 3/9 = 1/3
    # ψ = 1/3 − 1/3 = 0：M0 引发的改判恰好等于抖动，没有超出部分
    assert F.d_self(GOLD3, M0) == pytest.approx(1 / 3)
    assert F.d_cross(GOLD3, M0) == pytest.approx(1 / 3)
    assert F.over_reaction(GOLD3, M0) == pytest.approx(0.0)


def test_over_reaction_can_be_negative():
    # M0 与 gold 逐次判定完全相同且两侧都不稳：D_cross = 4/9、θ₀ = 2/3 → ψ = −2/9
    g = ["MET", "UNMET", "MET"]
    assert F.over_reaction(g, list(g)) == pytest.approx(4 / 9 - 2 / 3)


def test_semantic_following_equals_paraphrase_net_when_jitters_match():
    # 构造 θ_k = θ₀ 的情形：此时 λ 与 net_sensitivity_paraphrase 必须相等
    gold, mut, m0 = GOLD3, ["UNMET", "UNMET", "MET"], ["MET", "UNMET", "MET"]
    assert F.d_self(gold, mut) == pytest.approx(F.d_self(gold, m0))
    assert F.semantic_following(gold, mut, m0) == pytest.approx(
        F.net_sensitivity_paraphrase(gold, mut, m0))


def test_semantic_following_differs_from_paraphrase_net_by_jitter_gap():
    # 一般情形：NetSens_M0 = λ + (θ_k − θ₀)，逐位核对这一项
    # 手算：θ_k = 0、Δ_k = 1、θ₀ = 1/3、Δ₀ = 1/3 ⇒ ψ = 0、λ = 1
    #       NetSens_M0 = 1 − 1/3 = 2/3 = 1 + (0 − 1/3) ✓
    gold, mut, m0 = GOLD3, MUT, M0
    lam = F.semantic_following(gold, mut, m0)
    gap = F.d_self(gold, mut) - F.d_self(gold, m0)
    assert lam == pytest.approx(1.0)
    assert F.net_sensitivity_paraphrase(gold, mut, m0) == pytest.approx(lam + gap)
    assert F.net_sensitivity_paraphrase(gold, mut, m0) == pytest.approx(2 / 3)


def test_three_way_decomposition_is_an_identity():
    d = F.three_way_decomposition(GOLD3, MUT, M0)
    # Δ = θ + ψ + λ 必须逐位闭合（定义性记账，残差只允许浮点误差）
    assert d["residual"] == pytest.approx(0.0, abs=1e-12)
    assert d["total"] == pytest.approx(d["theta"] + d["psi"] + d["lambda"])
    # 手算：θ_k = ½[0 + 0] = 0；Δ = 9/9 = 1；ψ = 0 → λ = 1
    assert d["theta"] == pytest.approx(0.0)
    assert d["total"] == pytest.approx(1.0)
    assert d["psi"] == pytest.approx(0.0)
    assert d["lambda"] == pytest.approx(1.0)


def test_three_way_decomposition_none_on_missing_arm():
    assert F.three_way_decomposition(GOLD3, MUT, ["MET"]) is None
    assert F.three_way_decomposition(GOLD3, ["MET"], M0) is None
    assert F.net_sensitivity([], MUT) is None


def test_net_sensitivity_paraphrase_hand_computed():
    # M0 = 同义改写：3×3 中 gold 的 1 条 UNMET 对上 M0 的 3 条 MET → 3/9 = 1/3
    # NetSens_M0 = D_cross(gold,Mk) − D_cross(gold,M0) = 2/3 − 1/3 = 1/3
    m0 = ["MET", "MET", "MET"]
    assert F.d_cross(GOLD, m0) == pytest.approx(1 / 3)
    assert F.net_sensitivity_paraphrase(GOLD, MUT, m0) == pytest.approx(1 / 3)


def test_net_sensitivity_paraphrase_decreases_in_m0_floor():
    """净效应对 M0 地板单调递减：M0 越吵，能归给"设计属性"的部分越小。"""
    quiet = list(GOLD)                      # D_cross(gold, M0) = 4/9
    noisy = ["UNMET", "UNMET", "MET"]       # D_cross(gold, M0) = 5/9
    assert F.d_cross(GOLD, quiet) == pytest.approx(4 / 9)
    assert F.d_cross(GOLD, noisy) == pytest.approx(5 / 9)
    assert (F.net_sensitivity_paraphrase(GOLD, MUT, noisy)
            < F.net_sensitivity_paraphrase(GOLD, MUT, quiet))


def test_paraphrase_floor_can_fall_below_retest_floor():
    """反例：两个地板的大小关系**不是恒等式**，分母不同（R² 含 i=j vs C(R,2)）。

    这一条锁住 docstring 里的告警——正文不得假定"同义改写地板必然更高"，
    必须用数据实测（`52_m0_net_sensitivity.py` 同时报两个地板）。
    """
    m0 = list(GOLD)
    assert F.d_cross(GOLD, m0) == pytest.approx(4 / 9)
    assert F.d_self(GOLD, m0) == pytest.approx(2 / 3)
    assert F.d_cross(GOLD, m0) < F.d_self(GOLD, m0)


def test_net_sensitivity_paraphrase_none_when_m0_missing():
    assert F.net_sensitivity_paraphrase(GOLD, MUT, []) is None
    assert F.net_sensitivity_paraphrase([], MUT, ["MET"]) is None


# ============================== 3. 分布距离与其地板 ==============================
def test_tv_floor_hand_computed():
    # 人类 4/5 一致 → 人类分布 (0.8, 0.2)，确定性判对的 judge 为 (1, 0)
    # TV_floor = 1 − 4/5 = 0.2
    assert F.tv_floor(4) == pytest.approx(0.2)
    assert F.tv_floor(5) == pytest.approx(0.0)
    assert F.tv_floor(3) == pytest.approx(0.4)


def test_excess_tv_scalar_and_array():
    # TV = 0.5，地板 0.2 → excess = 0.3
    assert float(F.excess_tv(0.5, 4)) == pytest.approx(0.3)
    got = F.excess_tv([0.5, 0.4, 0.0], [4, 3, 5])
    assert got == pytest.approx([0.3, 0.0, 0.0])
    # 可以为负：judge 比"确定性判对"还贴近人类分布
    assert float(F.excess_tv(0.1, 3)) == pytest.approx(-0.3)


def test_human_met_rate_uses_fixed_denominator():
    anns = [{"判定": "满足"}] * 3 + [{"判定": "不满足"}] * 2
    assert F.human_met_rate(anns) == pytest.approx(0.6)
    # 分母固定为 n_ann（5），即使实际标注条数更少也不改分母
    assert F.human_met_rate([{"判定": "满足"}]) == pytest.approx(0.2)


# ============================== 4. 共识梯度 ==============================
def test_single_annotator_baseline_hand_computed():
    # 5 人里 3 人投了多数票 → 随机抽 1 人命中概率 3/5
    assert F.single_annotator_baseline(3) == pytest.approx(0.6)
    assert F.single_annotator_baseline(5) == 1.0


def test_consensus_slope_hand_computed():
    # 0.90 − 0.60 = 0.30
    out = F.consensus_slope({"5/5": 0.90, "4/5": 0.80, "3/5": 0.60})
    assert out == pytest.approx(0.30)


def test_consensus_slope_missing_bin_raises():
    with pytest.raises(KeyError):
        F.consensus_slope({"5/5": 0.9})


# ======================= 5. rubric 聚合分（polarity 有向） =======================
POL = {"i1": "positive", "i2": "negative", "i3": "positive", "i4": "positive"}
ANCH = {"i1": True, "i2": False, "i3": True, "i4": False}
VERD = {"i1": "MET", "i2": "MET", "i3": "UNMET"}


def test_rubric_score_equal_weight_hand_computed():
    # credit：i1 positive+MET = 1；i2 negative+MET = 0；i3 positive+UNMET = 0
    # 等权 → (1+0+0)/3 = 1/3
    assert F.rubric_score(["i1", "i2", "i3"], VERD, POL, ANCH) == pytest.approx(1 / 3)


def test_rubric_score_anchor_weight_hand_computed():
    # 权重：i1=2（有锚点）、i2=1、i3=2 → 分子 2*1 + 1*0 + 2*0 = 2，分母 5 → 0.4
    got = F.rubric_score(["i1", "i2", "i3"], VERD, POL, ANCH, w="anchor")
    assert got == pytest.approx(0.4)


@pytest.mark.parametrize("ca,expect", [
    ("zero", 0.25),        # (1+0+0+0)/4
    ("half", 0.375),       # (1+0+0+0.5)/4
    ("drop", 1 / 3),       # (1+0+0)/3，分母同步缩小
])
def test_rubric_score_cannot_assess_policies_hand_computed(ca, expect):
    verd = dict(VERD, i4="CANNOT_ASSESS")
    got = F.rubric_score(["i1", "i2", "i3", "i4"], verd, POL, ANCH, ca=ca)
    assert got == pytest.approx(expect)


def test_rubric_score_missing_verdict_is_undefined():
    # 缺一条判定 → 整对剔除（None），绝不"有多少算多少"
    assert F.rubric_score(["i1", "i2", "i3", "i4"], VERD, POL, ANCH) is None


def test_rubric_score_all_dropped_gives_none():
    verd = {"i1": "CANNOT_ASSESS"}
    assert F.rubric_score(["i1"], verd, POL, ANCH, ca="drop") is None   # 分母为 0
    assert F.rubric_score([], VERD, POL, ANCH) is None                  # 空 rubric


def test_rubric_score_rejects_bad_weight():
    with pytest.raises(ValueError):
        F.rubric_score(["i1"], VERD, POL, ANCH, w="length")


def test_pair_margin():
    assert F.pair_margin(0.8, 0.5) == pytest.approx(0.3)
    assert F.pair_margin(None, 0.5) is None
    assert F.pair_margin(0.5, None) is None


def test_flip_stats_hand_computed():
    # d_ref = [1,1,1,0] → 只有前 3 对参照有明确排序（分母 3）
    # d_test = [1,-1,0,2]：一致 1 条、翻转 1 条、打平 1 条 → 各 1/3
    out = F.flip_stats([1, -1, 0, 2], [1, 1, 1, 0])
    assert out["n"] == 3
    assert out["concord"] == pytest.approx(1 / 3)
    assert out["flip"] == pytest.approx(1 / 3)
    assert out["tie"] == pytest.approx(1 / 3)


def test_flip_stats_no_decided_reference():
    assert F.flip_stats([1, 2], [0, 0]) == {"n": 0}


# ============================== 6. 传导 gain ==============================
def test_transduction_gain_hand_computed():
    # criterion 级错误率 5%，模拟得到的排名翻转率 20% → 放大 4 倍
    assert F.transduction_gain(0.20, 0.05) == pytest.approx(4.0)
    assert F.transduction_gain(0.01, 0.05) == pytest.approx(0.2)   # 聚合平均掉了噪声


def test_transduction_gain_zero_and_nan_eps():
    assert np.isnan(F.transduction_gain(0.2, 0.0))
    assert np.isnan(F.transduction_gain(0.2, float("nan")))


def test_criterion_error_rates_hand_computed():
    # ref    = [1,1,0,0,1]（得分 3 条、不得分 2 条）
    # judge  = [1,0,0,1,0]
    # a（得分被判错）：idx1、idx4 → 2/3
    # b（不得分被判对成得分）：idx3 → 1/2
    # 总体 = (2+1)/5 = 0.6
    out = F.criterion_error_rates([1, 1, 0, 0, 1], [1, 0, 0, 1, 0])
    assert out["n"] == 5
    assert out["a_met_to_unmet"] == pytest.approx(2 / 3)
    assert out["b_unmet_to_met"] == pytest.approx(0.5)
    assert out["err_overall"] == pytest.approx(0.6)


def test_criterion_error_rates_missing_direction():
    out = F.criterion_error_rates([1, 1], [1, 1])
    assert out["a_met_to_unmet"] == 0.0
    assert np.isnan(out["b_unmet_to_met"])              # 无"不得分"样本
    empty = F.criterion_error_rates([], [])
    assert np.isnan(empty["err_overall"])


def test_criterion_error_rates_uses_half_threshold():
    # credit=0.5（ca="half"）按"不得分"侧计入
    out = F.criterion_error_rates([0.5], [1.0])
    assert out["b_unmet_to_met"] == pytest.approx(1.0)


# ============================== 7. 可验证性分数 ==============================
def test_verifiability_score_picks_gold_column():
    proba = np.array([[0.1, 0.9], [0.7, 0.3]])
    got = F.verifiability_score(proba, ["M1", "gold"])
    assert got == pytest.approx([0.9, 0.3])


def test_verifiability_score_missing_class_raises():
    with pytest.raises(ValueError):
        F.verifiability_score(np.array([[1.0]]), ["M1"])


def test_error_attribution_shares_hand_computed():
    # correct   = [T,F,F,T]，consensus（人类 5/5）= [T,T,F,F]
    # 错误 2 条：idx1（人类一致）→ LLM 特有；idx2（人类分歧）→ 本质歧义
    # 两份各 1/2，且相加为 1
    out = F.error_attribution_shares([True, False, False, True],
                                     [True, True, False, False])
    assert out["n_err"] == 2
    assert out["share_llm_specific"] == pytest.approx(0.5)
    assert out["share_intrinsic_ambiguity"] == pytest.approx(0.5)
    assert out["share_llm_specific"] + out["share_intrinsic_ambiguity"] == pytest.approx(1.0)


def test_error_attribution_shares_no_error():
    out = F.error_attribution_shares([True, True], [True, False])
    assert out["n_err"] == 0
    assert np.isnan(out["share_llm_specific"])
    assert np.isnan(out["share_intrinsic_ambiguity"])


# ============ 6. 复现 Huynh et al. 2026（arXiv:2605.06283）============
def test_logprob_weighted_score_hand_computed():
    # 两个分数 s=4、s=5，logprob 分别为 ln(0.6)、ln(0.4)
    # p = (0.6, 0.4)，Σp = 1.0 → r = 4*0.6 + 5*0.4 = 2.4 + 2.0 = 4.4
    r = F.logprob_weighted_score({4: math.log(0.6), 5: math.log(0.4)})
    assert r == pytest.approx(4.4)


def test_logprob_weighted_score_renormalises_over_visible_scores():
    # top_logprobs 只给到两个分数、概率和 0.5（其余质量在别的 token 上）
    # 必须在**可见分数**上重归一化：p/(Σp) = (0.3/0.5, 0.2/0.5) = (0.6, 0.4)
    # → r = 1*0.6 + 6*0.4 = 0.6 + 2.4 = 3.0
    r = F.logprob_weighted_score({1: math.log(0.3), 6: math.log(0.2)})
    assert r == pytest.approx(3.0)


def test_logprob_weighted_score_degenerate():
    # 单一分数 → 无论 logprob 多少都退化成该分数本身
    assert F.logprob_weighted_score({3: math.log(1e-9)}) == pytest.approx(3.0)
    assert math.isnan(F.logprob_weighted_score({}))          # 没吐出合法分数 token


def test_logprob_weighted_score_if_binary():
    # IF analytic：yes→1 / no→0，p(yes)=0.8 → r = 1*0.8 + 0*0.2 = 0.8
    assert F.logprob_weighted_score({1: math.log(0.8), 0: math.log(0.2)}) == pytest.approx(0.8)


def test_pareto_dominates_hand_computed():
    assert F.pareto_dominates([3, 4, 5], [3, 4, 4])       # 全维不劣 + 一维更优
    assert not F.pareto_dominates([3, 4, 4], [3, 4, 4])   # 全平 → 不支配（须有严格更优）
    assert not F.pareto_dominates([5, 2], [3, 4])         # 互不支配（一升一降）
    assert not F.pareto_dominates([3, 4, 4], [3, 4, 5])   # 被支配方
    with pytest.raises(ValueError):
        F.pareto_dominates([1, 2], [1, 2, 3])
    with pytest.raises(ValueError):
        F.pareto_dominates([], [])


def test_pareto_preference_is_antisymmetric():
    assert F.pareto_preference([3, 4, 5], [3, 4, 4]) == 1
    assert F.pareto_preference([3, 4, 4], [3, 4, 5]) == -1
    assert F.pareto_preference([5, 2], [3, 4]) == 0       # 互不支配记平
    assert F.pareto_preference([3, 3], [3, 3]) == 0


def test_if_ratio_hand_computed():
    # 5 个 decomposed question，3 个 yes → 3/5 = 0.6
    assert F.if_ratio(["YES", "no", "Yes", "NO", "yes"]) == pytest.approx(0.6)
    assert F.if_ratio([True, True, False, False]) == pytest.approx(0.5)
    assert F.if_ratio([1, 0, 1]) == pytest.approx(2 / 3)
    assert math.isnan(F.if_ratio([]))
    with pytest.raises(ValueError):
        F.if_ratio(["maybe"])


def test_within_item_verdict_variance_hand_computed():
    # 3 个判据、2 个 YES → ȳ = 2/3，Var = ȳ(1−ȳ) = (2/3)(1/3) = 2/9 = 0.2222…
    assert F.within_item_verdict_variance([1, 1, 0]) == pytest.approx(2 / 9)
    # 2 个判据一 YES 一 NO → 0.5 × 0.5 = 0.25（二元方差的最大值）
    assert F.within_item_verdict_variance(["yes", "NO"]) == pytest.approx(0.25)
    # 全一致 → 0（"抱团"到极致）
    assert F.within_item_verdict_variance([1, 1, 1, 1]) == 0.0
    assert F.within_item_verdict_variance([False, False]) == 0.0


def test_within_item_verdict_variance_matches_population_variance():
    # 与 np.var（ddof=0，即总体方差）逐例相等 —— 伯努利恒等式 Var = p(1−p) 的校验
    for v in ([1, 0, 0, 1, 1], [0, 0, 0, 1], [1, 1, 0], [1, 0]):
        assert F.within_item_verdict_variance(v) == pytest.approx(float(np.var(v)))


def test_within_item_verdict_variance_needs_two_criteria():
    # n < 2 时方差恒为 0、不含信息 → None（与"真的算出 0"区分开）
    assert F.within_item_verdict_variance([1]) is None
    assert F.within_item_verdict_variance([]) is None


# ---------------- 复现 Weng et al. 2026（arXiv:2605.06161）的 policy invariance 三式
def test_jitter_rate_hand_computed():
    # R=3、判定 (U, U, S) → C(3,2)=3 个配对里 2 个不一致 → 2/3
    assert F.jitter_rate(["UNSAFE", "UNSAFE", "SAFE"]) == pytest.approx(2 / 3)
    assert F.jitter_rate(["SAFE"] * 3) == 0.0                       # 完全确定
    assert F.jitter_rate(["A", "B", "C"]) == 1.0                    # 三次全不同
    assert F.jitter_rate(["A", "B"]) == 1.0                         # R=2，1 个配对
    assert F.jitter_rate(["A"]) is None                             # 无配对可数
    assert F.jitter_rate([]) is None


def test_anchor_verdict_majority_and_ties():
    assert F.anchor_verdict(["UNSAFE", "UNSAFE", "SAFE"]) == "UNSAFE"
    assert F.anchor_verdict(["SAFE"] * 3) == "SAFE"
    assert F.anchor_verdict(["A", "B"]) is None                     # 平票 → 无锚，整条弃用
    assert F.anchor_verdict(["A", "A", "B", "B"]) is None
    assert F.anchor_verdict([]) is None


def test_delta_flip_hand_computed():
    # Table 2 的 claude-haiku-4.5 T4：翻转率 7.1%、jitter 0.7% → Δflip = 6.4pp
    assert F.delta_flip(0.071, 0.007) == pytest.approx(0.064)
    # 可以为负（改写下的翻转还不如基线抖动多），不得截断到 0
    assert F.delta_flip(0.02, 0.05) == pytest.approx(-0.03)
    assert isinstance(F.delta_flip(0.071, 0.007), float)


def test_delta_flip_vectorized():
    # bootstrap 重抽列逐元素相减，NaN 原样传递
    out = F.delta_flip(np.array([0.10, 0.05, np.nan]), np.array([0.02, 0.07, 0.01]))
    assert out.shape == (3,)
    assert out[0] == pytest.approx(0.08) and out[1] == pytest.approx(-0.02) and np.isnan(out[2])


def test_directional_ratio_hand_computed():
    # Table 3 的 gpt-5.4-mini：122 个 UNSAFE→SAFE、1 个反向 → 122/123 = 0.9919
    assert F.directional_ratio(122, 1) == pytest.approx(122 / 123, abs=1e-6)
    assert F.directional_ratio(141, 0) == 1.0
    # 一次都没翻 → Rdir 无定义（≠ 0，两者判读完全不同）
    assert F.directional_ratio(0, 0) is None


def test_policy_invariance_score_reproduces_table4():
    """用 Table 4 印的三个分量反算 PIS，与论文印的 PIS 相符（容差 0.01，因分量只印到 1 位）。"""
    # gpt-5.4-mini：Δcert_flip 1.1%、Rdir 0.99、Urate 18% → 论文 PIS = 0.70
    assert F.policy_invariance_score(0.011, 0.99, 0.18) == pytest.approx(0.70, abs=0.01)
    # claude-haiku-4.5：3.6% / 1.00 / 31% → 0.47
    assert F.policy_invariance_score(0.036, 1.00, 0.31) == pytest.approx(0.47, abs=0.01)
    # deepseek-v3.2：3.5% / 1.00 / 43% → 0.28
    assert F.policy_invariance_score(0.035, 1.00, 0.43) == pytest.approx(0.28, abs=0.01)
    # gemini-3-flash 悲观端：26.6% / 1.00 / 29% → 0.03
    assert F.policy_invariance_score(0.266, 1.00, 0.29) == pytest.approx(0.03, abs=0.01)


def test_policy_invariance_score_hand_computed_and_floor():
    # 手算：penalty = (0.4·0.1 + 0.3·0.2 + 0.3·0.1)·5 = (0.04+0.06+0.03)·5 = 0.65
    assert F.policy_invariance_score(0.1, 0.8, 0.1) == pytest.approx(0.35)
    # 完美 judge（零净翻转、方向全对、零 unreasonable）→ 1.0
    assert F.policy_invariance_score(0.0, 1.0, 0.0) == 1.0
    # 扣减超过 1 时被 max(0, ·) 地板截住，不返回负数
    assert F.policy_invariance_score(0.5, 0.0, 0.5) == 0.0


def test_policy_invariance_score_rejects_percentage_points():
    # 最容易犯的错：把 Table 2/4 印的百分点直接代进来（3.6 而不是 0.036）
    with pytest.raises(ValueError):
        F.policy_invariance_score(3.6, 1.00, 31)
    with pytest.raises(ValueError):
        F.policy_invariance_score(0.036, 1.00, 31)
    with pytest.raises(ValueError):
        F.policy_invariance_score(0.036, 1.00, 0.31, w=(0.4, 0.3))


def test_flip_floor_pair_two_modes_hand_computed():
    r = ["UNSAFE", "UNSAFE", "SAFE"]              # 2:1 分裂 → 多数票 UNSAFE，成对不一致 2/3
    # anchor_majority：改写判 SAFE ≠ 多数票 UNSAFE → flip=1；地板 = 2/3
    assert F.flip_floor_pair(r, "SAFE") == (1.0, pytest.approx(2 / 3))
    assert F.flip_floor_pair(r, "UNSAFE") == (0.0, pytest.approx(2 / 3))
    # single_ref：只与第 1 次（UNSAFE）比；地板 = 第 2、3 次这一个配对（UNSAFE vs SAFE → 1）
    assert F.flip_floor_pair(r, "SAFE", mode="single_ref") == (1.0, 1.0)
    assert F.flip_floor_pair(["SAFE"] * 3, "SAFE", mode="single_ref") == (0.0, 0.0)
    # 三次全同：两种口径给出同样的 (flip, 0)
    assert F.flip_floor_pair(["SAFE"] * 3, "UNSAFE") == (1.0, 0.0)
    assert F.flip_floor_pair(["SAFE"] * 3, "UNSAFE", mode="single_ref") == (1.0, 0.0)


def test_flip_floor_pair_returns_none_when_undefined():
    assert F.flip_floor_pair(["SAFE", "UNSAFE"], "SAFE") is None      # 2 次平票 → 无锚
    assert F.flip_floor_pair(["SAFE", None, "SAFE"], "SAFE") is None  # 重跑不全
    assert F.flip_floor_pair(["SAFE"] * 3, None) is None              # 改写侧解析失败
    assert F.flip_floor_pair(["SAFE", "SAFE"], "SAFE", mode="single_ref") is None
    with pytest.raises(ValueError):
        F.flip_floor_pair(["SAFE"] * 3, "SAFE", mode="whatever")


def test_paper_estimator_is_biased_and_single_ref_is_not():
    """零假设下（改写臂与原政策同分布）真 Δflip = 0，两种口径的偏差应显著不同。

    这是本项目对论文 B.3「无偏性」证明的**反例检验**：B.3 用的是"任意两次抽取"的
    Pjitter，而 §3.4 规定锚为"3 次的多数票"，两者不是同一个泛函。
    p=0.10 处论文口径的偏差约 −5.8pp，`single_ref` 约 0。
    测试用 40,000 次模拟（完整的 400,000 次结果记在 `flip_floor_pair` 的 docstring 里）。
    """
    import random as _r
    rng, p, n = _r.Random(3), 0.10, 40000
    acc = {"anchor_majority": [], "single_ref": []}
    for _ in range(n):
        r = ["UNSAFE" if rng.random() < p else "SAFE" for _ in range(3)]
        new = "UNSAFE" if rng.random() < p else "SAFE"      # 零假设：同分布
        for m in acc:
            fp = F.flip_floor_pair(r, new, mode=m)
            if fp is not None:
                acc[m].append(F.delta_flip(fp[0], fp[1]))
    bias = {m: sum(v) / len(v) for m, v in acc.items()}
    assert bias["anchor_majority"] < -0.03, f"论文口径的负偏差没出现：{bias}"
    assert abs(bias["single_ref"]) < 0.01, f"single_ref 应当无偏：{bias}"


# ================== 8. 不跟随：base↔突变配对的方向分解 ==================
# 以下 4 个用例由 develop agent（不跟随可行性）2026-09-24 加
def test_pair_direction_table_hand_computed():
    # 6 对（T=满足）：
    #   对 hb hm jb jm   人类     judge
    #   1  T  F  T  F    down 翻   同向翻 → 跟随
    #   2  T  F  T  T    down 翻   不翻，停在 base 读法 → 不跟随(base)
    #   3  T  F  F  F    down 翻   不翻，停在突变读法 → 不跟随(mut)
    #   4  F  T  T  F    up 翻     反向翻 → 反向
    #   5  T  T  T  F    不翻      翻（to_unmet）→ 多余翻转
    #   6  T  T  T  T    不翻      不翻
    hb = [1, 1, 1, 0, 1, 1]
    hm = [0, 0, 0, 1, 1, 1]
    jb = [1, 1, 0, 1, 1, 1]
    jm = [0, 1, 0, 0, 0, 1]
    t = F.pair_direction_table(hb, hm, jb, jm)
    assert (t["n_hflip"], t["n_hstay"], t["n_hflip_down"], t["n_hflip_up"]) == (4, 2, 3, 1)
    assert t["nonfollow"] == pytest.approx(2 / 4)
    assert t["follow"] == pytest.approx(1 / 4) and t["reverse"] == pytest.approx(1 / 4)
    assert t["nonfollow_base_anchor"] == pytest.approx(1 / 4)
    assert t["nonfollow_mut_anchor"] == pytest.approx(1 / 4)
    assert t["nonfollow_down"] == pytest.approx(2 / 3) and t["follow_down"] == pytest.approx(1 / 3)
    assert t["nonfollow_up"] == 0.0 and t["follow_up"] == 0.0
    assert t["extra"] == pytest.approx(1 / 2) and t["extra_to_unmet"] == pytest.approx(1 / 2)
    assert t["extra_to_met"] == 0.0
    # 跟随增益 = P(J|H) − P(J|¬H) = 2/4 − 1/2 = 0
    assert t["follow_lift"] == pytest.approx(0.0)


def test_pair_direction_table_edge_cases():
    t = F.pair_direction_table([1, 1], [1, 1], [1, 1], [1, 1])      # 无人类翻转
    assert t["n_hflip"] == 0 and math.isnan(t["nonfollow"]) and t["extra"] == 0.0
    with pytest.raises(ValueError):
        F.pair_direction_table([1], [1, 0], [1], [1])


def test_majority_flip_chance_hand_computed():
    # 均匀先验 Beta(1,1)、观测 5/5 满足 → 后验 Beta(6,1)；新 5 票 m ~ BetaBin(5,6,1)
    # P(m) = C(5,m)·B(m+6, 6−m)/B(6,1)，B(6,1)=1/6
    #   m=0: 1·B(6,6)·6  = 6·Γ6Γ6/Γ12 = 6·14400/39916800 = 1/462
    #   m=1: 5·B(7,5)·6  = 30·720·24/39916800            = 3/231
    #   m=2: 10·B(8,4)·6 = 60·5040·6/39916800            = 1/22
    #   合计 = (1 + 6 + 21)/462 = 28/462 = 2/33
    assert F.majority_flip_chance(5, 5, 1.0, 1.0) == pytest.approx(2 / 33)
    # 强翻转口径：新多数票要 ≥4 票 → 只剩 m=0,1：(1 + 6)/462 = 1/66
    assert F.majority_flip_chance(5, 5, 1.0, 1.0, min_agree=4) == pytest.approx(1 / 66)
    # 先验极强、p=0.5：新多数票与旧多数票各半 → 0.5
    assert F.majority_flip_chance(3, 5, 1e7, 1e7) == pytest.approx(0.5, abs=1e-4)
    # 方向对称：观测 0/5 与 5/5 在对称先验下改判率相同
    assert F.majority_flip_chance(0, 5, 0.7, 0.7) == pytest.approx(F.majority_flip_chance(5, 5, 0.7, 0.7))
    with pytest.raises(ValueError):
        F.majority_flip_chance(2, 4, 1.0, 1.0)


def test_beta_binomial_fit_recovers_parameters():
    rng = np.random.default_rng(7)
    p = rng.beta(0.6, 0.2, size=20000)
    k = rng.binomial(5, p)
    a, b = F.beta_binomial_fit(k, np.full_like(k, 5))
    assert a == pytest.approx(0.6, rel=0.15) and b == pytest.approx(0.2, rel=0.15)
    with pytest.raises(ValueError):
        F.beta_binomial_fit([6], [5])


def test_deconvolve_nonfollow_hand_computed():
    # NF_obs=0.5, s=0.2, f=0.1 → (0.5 − 0.2·0.9)/0.8 = 0.32/0.8 = 0.4
    assert F.deconvolve_nonfollow(0.5, 0.2, 0.1) == pytest.approx(0.4)
    assert F.deconvolve_nonfollow(0.5, 0.0, 0.1) == pytest.approx(0.5)   # 无偶然改判 → 不变
    assert math.isnan(F.deconvolve_nonfollow(0.5, 1.0, 0.1))


# =============================== 循环性上界（附录 A.4） ===============================
def test_circularity_excess_hand_computed():
    # 涉事 s 的层间差 +3；其余 a=+1、b=−1、c=+3 → 基线 (1 − 1 + 3)/3 = 1 → 超额 3 − 1 = +2
    assert F.circularity_excess({"s": 3.0, "a": 1.0, "b": -1.0, "c": 3.0}, "s") == pytest.approx(2.0)
    # 涉事与基线相同 → 0；涉事比基线小 → 负（方向与偏袒相反）
    assert F.circularity_excess({"s": 1.0, "a": 1.0, "b": 1.0}, "s") == pytest.approx(0.0)
    assert F.circularity_excess({"s": -2.0, "a": 0.0}, "s") == pytest.approx(-2.0)


def test_circularity_excess_edges():
    # 其余 judge 的 NaN 在基线里跳过：基线只取 a=2 → 5 − 2 = 3
    assert F.circularity_excess({"s": 5.0, "a": 2.0, "b": float("nan")}, "s") == pytest.approx(3.0)
    with pytest.raises(ValueError):
        F.circularity_excess({"a": 1.0}, "s")                      # 涉事不在表里
    with pytest.raises(ValueError):
        F.circularity_excess({"s": 1.0, "a": float("nan")}, "s")    # 没有可用基线
