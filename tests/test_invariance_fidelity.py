"""`lib.formulas` 不变性 / 保真（倾向口径）单元测试：手算用例写在注释里。

撰写者：develop agent（主 session）　时间：2026-10-09 15:55
设计：openspec/changes/methodology-invariance-fidelity/design.md 第 4 节
"""
from __future__ import annotations

import math
import random

import numpy as np
import pytest

from lib import formulas as F

GOLD = ["MET", "MET", "UNMET"]        # p̂ = 2/3, R = 3
MUT = ["UNMET", "UNMET", "UNMET"]     # p̂ = 0,   R = 3
GOLD3 = ["MET", "MET", "MET"]
M0 = ["MET", "MET", "UNMET"]


# ------------------------------- 倾向与移动噪声 -------------------------------
def test_propensity_hand_computed_and_label_sets():
    assert F.propensity(GOLD) == (pytest.approx(2 / 3), 3)
    assert F.propensity(["满足", "不满足"]) == (pytest.approx(0.5), 2)
    assert F.propensity([]) is None


def test_propensity_rejects_non_binary():
    # CANNOT_ASSESS 必须在调用方滤掉，不得静默计入分母
    with pytest.raises(ValueError):
        F.propensity(["MET", "CANNOT_ASSESS"])


def test_shift_noise_var_hand_computed():
    # p̂_k(1−p̂_k)/(R_k−1) + p̂_g(1−p̂_g)/(R_g−1) = 0 + (2/3)(1/3)/2 = 1/9
    assert F.shift_noise_var(GOLD, MUT) == pytest.approx(1 / 9)
    assert F.shift_noise_var(["MET"], MUT) is None


# ------------------------------- 不变性违反 V̂_k(u) -------------------------------
def test_invariance_violation_hand_computed():
    # (0 − 2/3)² − 1/9 = 4/9 − 1/9 = 1/3
    assert F.invariance_violation(GOLD, MUT) == pytest.approx(1 / 3)


def test_invariance_violation_unequal_lengths():
    # gold R=4, p̂=3/4；Mk R=3, p̂=1/3
    # (1/3 − 3/4)² = 25/144；噪声 = (1/3)(2/3)/2 + (3/4)(1/4)/3 = 16/144 + 9/144
    # V̂ = 0；旧口径 D_cross − D_self = 7/12 − 7/12 = 0，两者一致
    g4, m3 = ["MET", "MET", "MET", "UNMET"], ["UNMET", "UNMET", "MET"]
    assert F.invariance_violation(g4, m3) == pytest.approx(0.0, abs=1e-12)


def test_invariance_violation_can_be_negative():
    # 两侧逐次完全相同且都不稳：移动为 0，扣掉噪声 2 × (2/3)(1/3)/2 = 2/9 → −2/9
    g = ["MET", "UNMET", "MET"]
    assert F.invariance_violation(g, list(g)) == pytest.approx(-2 / 9)


def test_invariance_violation_equals_net_sensitivity():
    """代数恒等：V̂_k(u) ≡ D_cross − D_self（旧 Δ − θ），随机长度与内容逐例核对。"""
    rng = random.Random(20261009)
    for _ in range(500):
        g = [rng.choice(["MET", "UNMET"]) for _ in range(rng.randint(2, 7))]
        m = [rng.choice(["MET", "UNMET"]) for _ in range(rng.randint(2, 7))]
        assert F.invariance_violation(g, m) == pytest.approx(F.net_sensitivity(g, m), abs=1e-12)


def test_v0_and_v_diff_match_old_psi_lambda():
    # V₀ ↔ ψ；V_k − V₀ ↔ λ（数值恒等，只换读法）
    v0 = F.invariance_violation(GOLD3, M0)
    vk = F.invariance_violation(GOLD3, MUT)
    assert v0 == pytest.approx(F.over_reaction(GOLD3, M0))
    assert vk - v0 == pytest.approx(F.semantic_following(GOLD3, MUT, M0))


def test_invariance_violation_is_exactly_unbiased():
    """对二项抽样精确求期望：E[V̂] = (p_k − p_g)²。"""
    pg, Rg, pk, Rk = 0.3, 4, 0.6, 3
    pmf = lambda k, n, p: math.comb(n, k) * p ** k * (1 - p) ** (n - k)
    ev = 0.0
    for kg in range(Rg + 1):
        for kk in range(Rk + 1):
            g = ["MET"] * kg + ["UNMET"] * (Rg - kg)
            m = ["MET"] * kk + ["UNMET"] * (Rk - kk)
            ev += pmf(kg, Rg, pg) * pmf(kk, Rk, pk) * F.invariance_violation(g, m)
    assert ev == pytest.approx((pk - pg) ** 2, abs=1e-12)


# ------------------------------- 面板平均移动 -------------------------------
def test_panel_shift_hand_computed():
    # judge 1: δ = 0 − 2/3, 噪声 1/9；judge 2: δ = 2/3 − 1 = −1/3, 噪声 (2/3)(1/3)/2 = 1/9
    # judge 3: gold 只有 1 次 → 跳过
    # δ̄ = −1/2；噪声 = (1/9 + 1/9) / 2² = 1/18
    out = F.panel_shift([(GOLD, MUT), (GOLD3, M0), (["MET"], MUT)])
    assert out["delta"] == pytest.approx(-0.5)
    assert out["noise_var"] == pytest.approx(1 / 18)
    assert out["n_judges"] == 2
    assert F.panel_shift([(["MET"], MUT)]) is None


# ------------------------------- 人类侧噪声与移动 -------------------------------
def test_retest_noise_var_hand_computed():
    # 差 = 0,1,1,0 → mean((a−b)²) = 1/2 → σ²_w = 1/4
    assert F.retest_noise_var([1, 0, 1, 1], [1, 1, 0, 1]) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        F.retest_noise_var([1, 0], [1])


def test_retest_noise_var_is_unbiased_for_within_person_variance():
    # 每人倾向 π：E[(y_a − y_b)²]/2 = π(1−π)，模拟验证
    rng = np.random.default_rng(1)
    pi = rng.uniform(0, 1, 200_000)
    ya, yb = rng.random(pi.size) < pi, rng.random(pi.size) < pi
    assert F.retest_noise_var(ya, yb) == pytest.approx(np.mean(pi * (1 - pi)), abs=3e-3)


def test_paired_shift_hand_computed():
    # d = 1−0 = 1, 0−1 = −1, 1−0.5 = 0.5 → δ = 0.5/3 = 1/6；第 4 人无 gold → 跳过
    # ss = (5/6)² + (7/6)² + (1/3)² = (25 + 49 + 4)/36 = 78/36，df = 2
    out = F.paired_shift([(1, [0]), (0, [1, 1]), (1, [1, 0]), (1, [])])
    assert out["delta"] == pytest.approx(1 / 6)
    assert out["ss"] == pytest.approx(78 / 36)
    assert out["df"] == 2 and out["n_annotators"] == 3
    assert F.paired_shift([(1, [])]) is None


def test_pooled_within_var():
    # (78/36 + 0) / (2 + 0) = 13/12；单人单元 df = 0 不贡献
    assert F.pooled_within_var([78 / 36, 0.0], [2, 0]) == pytest.approx(13 / 12)
    assert F.pooled_within_var([0.0], [0]) is None


def test_paired_noise_unbiased_for_shift_variance():
    # 两侧倾向不同（q_g = 0.5, q_k = 0.9）时，s²_pool/n 应等于 δ̂_H 的真实抽样方差；
    # 用 gold 处测得的 σ²_w 去算会高估（0.25×(1+1/m) 对比真值 0.09 + 0.25/m）
    rng = np.random.default_rng(11)
    n_u, n_rep = 4, 40_000
    dh, ss, df = [], [], []
    for _ in range(n_rep):
        pairs = [(float(rng.random() < 0.9), [float(rng.random() < 0.5)]) for _ in range(n_u)]
        o = F.paired_shift(pairs)
        dh.append(o["delta"]); ss.append(o["ss"]); df.append(o["df"])
    assert F.pooled_within_var(ss, df) / n_u == pytest.approx(np.var(dh), rel=0.03)
    assert np.var(dh) == pytest.approx((0.09 + 0.25) / n_u, rel=0.03)


# ------------------------------- 跟随系数 β -------------------------------
DH = [0.0, 1.0, 2.0, 3.0]
DJ = [1.0, 3.0, 5.0, 7.0]      # = 1 + 2·DH；Var(DH) = 5/3，Cov = 10/3


def test_fidelity_beta_hand_computed():
    assert F.fidelity_beta(DJ, DH, 0.0)["beta"] == pytest.approx(2.0)
    # 扣噪声 2/3 → 分母 1 → β = 10/3（衰减校正把斜率放大）
    out = F.fidelity_beta(DJ, DH, 2 / 3)
    assert out["denom"] == pytest.approx(1.0)
    assert out["beta"] == pytest.approx(10 / 3)
    # 逐单元噪声取均值：mean([0, 4/3]) = 2/3
    assert F.fidelity_beta(DJ, DH, [0.0, 4 / 3])["beta"] == pytest.approx(10 / 3)


def test_fidelity_beta_none_when_denominator_nonpositive():
    out = F.fidelity_beta(DJ, DH, 2.0)
    assert out["beta"] is None and out["denom"] < 0
    with pytest.raises(ValueError):
        F.fidelity_beta([1.0], [1.0], 0.0)


def test_fidelity_beta_corrects_attenuation():
    # 真 β = 0.6；δ_H 加方差 0.04 的噪声，朴素斜率约 0.6 × 0.04/0.08 = 0.3，校正后回到 0.6
    rng = np.random.default_rng(7)
    n, beta = 200_000, 0.6
    true_h = rng.normal(0, math.sqrt(0.04), n)
    obs_h = true_h + rng.normal(0, math.sqrt(0.04), n)
    obs_j = beta * true_h + rng.normal(0, 0.1, n)
    naive = F.fidelity_beta(obs_j, obs_h, 0.0)["beta"]
    fixed = F.fidelity_beta(obs_j, obs_h, 0.04)["beta"]
    assert naive == pytest.approx(0.3, abs=0.01)
    assert fixed == pytest.approx(0.6, abs=0.02)


def test_beta_identifiable_rule():
    assert F.beta_identifiable(0.01)
    assert not F.beta_identifiable(0.0)
    assert not F.beta_identifiable(-0.1)


# ------------------------------- 过度反应 ω -------------------------------
def test_overreaction_moments_hand_computed():
    # β = 2 → ω ≡ 1：均值 1，观测方差 0；超额 = 0 − 0.1 − 4 × 0.05 = −0.3（可负，不截断）
    out = F.overreaction_moments(DJ, DH, 2.0, 0.1, 0.05)
    assert out["mean"] == pytest.approx(1.0)
    assert out["var_obs"] == pytest.approx(0.0)
    assert out["excess_var"] == pytest.approx(-0.3)
    # β = 0 → ω = DJ：均值 4，方差 (9+1+1+9)/3 = 20/3；judge 噪声逐单元取均值 0.2
    out = F.overreaction_moments(DJ, DH, 0.0, [0.1, 0.3, 0.1, 0.3], 0.05)
    assert out["mean"] == pytest.approx(4.0)
    assert out["excess_var"] == pytest.approx(20 / 3 - 0.2)


def test_overreaction_moments_shape_check():
    with pytest.raises(ValueError):
        F.overreaction_moments([1.0, 2.0], [1.0], 1.0, 0.0, 0.0)


def test_panel_shift_min_draws_single_shot():
    # develop agent（F3.5 判定提示稳健性分析），2026-10-16 14:10：k = 1 的单次判定
    # judge 1: 0 − 1 = −1；judge 2: 1 − 1 = 0 → δ̄ = −1/2；R = 1 估不出噪声 → noise_var None
    out = F.panel_shift([(["MET"], ["UNMET"]), (["MET"], ["MET"])], min_draws=1)
    assert out["delta"] == pytest.approx(-0.5) and out["noise_var"] is None and out["n_judges"] == 2
    # 全部 R ≥ 2 时 min_draws=1 与缺省口径相同
    a = F.panel_shift([(GOLD, MUT), (GOLD3, M0)], min_draws=1)
    b = F.panel_shift([(GOLD, MUT), (GOLD3, M0)])
    assert a == b
    # 缺省口径不变：R = 1 的 judge 仍被跳过
    assert F.panel_shift([(["MET"], ["UNMET"])]) is None
    with pytest.raises(ValueError):
        F.panel_shift([(GOLD, MUT)], min_draws=0)
