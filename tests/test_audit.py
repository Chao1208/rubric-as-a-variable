"""F3.1 零人工判据体检（`lib.audit`）的手算单测与边界。

撰写者：develop agent（线 A）　时间：2026-10-12 12:05
"""
from __future__ import annotations

import math
from itertools import product

import numpy as np
import pytest

from lib import audit as A, formulas as F

M, U = "MET", "UNMET"


# ------------------------------------------------------------------ s1
def test_panel_disagreement_net_hand():
    # judge 1: [1,1,0] → disc = 2/3；judge 2: [0,0,0] → disc = 0
    # cross = #(1≠0) / 9 = 6/9；s1 = 6/9 − (2/3 + 0)/2 = 1/3
    assert A.panel_disagreement_net([[1, 1, 0], [0, 0, 0]]) == pytest.approx(1 / 3)
    # 全一致 → 0；两 judge 各自稳定但相反 → 1
    assert A.panel_disagreement_net([[1, 1], [1, 1], [1, 1]]) == 0.0
    assert A.panel_disagreement_net([[1, 1], [0, 0]]) == pytest.approx(1.0)


def test_panel_disagreement_net_edges():
    assert A.panel_disagreement_net([[1, 0, 1]]) is None             # 只有一个 judge
    assert A.panel_disagreement_net([[1], [0, 1]]) is None           # R<2 的 judge 不纳入 → 只剩 1 个
    # 可以为负：两 judge 都 50/50 且交叉恰好一致少（无偏估计的正常波动）
    v = A.panel_disagreement_net([[1, 0], [1, 0]])                   # cross = 2/4，disc = 1 → 0.5 − 1 = −0.5
    assert v == pytest.approx(-0.5)


def test_panel_disagreement_net_unbiased_exact():
    # 精确期望：p = (0.2, 0.7)，R = 3 → E[s1] = (0.2 − 0.7)² = 0.25
    p, R = (0.2, 0.7), 3
    e = 0.0
    for a in product([0, 1], repeat=R):
        for b in product([0, 1], repeat=R):
            pr = np.prod([p[0] if x else 1 - p[0] for x in a]) * np.prod([p[1] if x else 1 - p[1] for x in b])
            e += pr * A.panel_disagreement_net([a, b])
    assert e == pytest.approx(0.25)


def test_panel_disagreement_single_hand():
    # J = 3：k=1 → pdis = 2·1·2/(3·2) = 2/3；k=3 → 0；扣 mean θ = 0.1
    Y = np.array([[1, 0, 0], [1, 1, 1]])
    np.testing.assert_allclose(A.panel_disagreement_single(Y, [0.0, 0.1, 0.2]), [2 / 3 - 0.1, -0.1])


# ------------------------------------------------------------------ s2
def test_paraphrase_flip_net_hand_and_edges():
    # judge 1：g=[M,M,U]，m0=[U,U,U]：cross = 6/9，d_self = (2/3 + 0)/2 → 1/3
    # judge 2：g=[M,M]，m0=[M,M]：0
    pairs = [([M, M, U], [U, U, U]), ([M, M], [M, M])]
    assert A.paraphrase_flip_net(pairs) == pytest.approx((1 / 3 + 0) / 2)
    assert A.paraphrase_flip_net([([M], [U, U])]) is None
    assert A.paraphrase_flip_net([]) is None
    # 与 invariance_violation 代数恒等（逐 judge）
    g, m = [M, U, U, M, M], [U, U, M, U]
    assert A.paraphrase_flip_net([(g, m)]) == pytest.approx(F.invariance_violation(g, m))


def test_paraphrase_shift_hand():
    # judge 1：p̂_g = 1，p̂_m0 = 0（R=2）→ Δ = −1，噪声 0；judge 2：p̂_g = 1/2，p̂_m0 = 1/2 → Δ = 0，噪声 2·(¼/1) = ½
    r = A.paraphrase_shift([([M, M], [U, U]), ([M, U], [U, M])])
    assert r["delta"] == pytest.approx(-0.5)
    assert r["abs"] == pytest.approx(0.5)
    assert r["noise_var"] == pytest.approx(0.5 / 4)
    assert r["sq"] == pytest.approx(0.25 - 0.125)
    assert r["n_judges"] == 2
    assert A.paraphrase_shift([([M], [U])]) is None


def test_paraphrase_shift_sq_unbiased_exact():
    # 单 judge，p_g = 0.3、p_m0 = 0.6、R = 2：E[sq] = 0.09
    pg, pm, R = 0.3, 0.6, 2
    e = 0.0
    for a in product([M, U], repeat=R):
        for b in product([M, U], repeat=R):
            pr = np.prod([pg if x == M else 1 - pg for x in a]) * np.prod([pm if x == M else 1 - pm for x in b])
            e += pr * A.paraphrase_shift([(list(a), list(b))])["sq"]
    assert e == pytest.approx(0.09)


# ------------------------------------------------------------------ 人类真值
def test_human_truth_hand():
    # 一项，J = 2，y = (1, 0)，q̂ = 0.8，m = 5：hn = 0.16/4 = 0.04
    # tot = mean((0.2)², (0.8)²) − 0.04 = 0.34 − 0.04 = 0.30
    # bias（a = 0.1, 0.2，μ = 0）= (0.5 − 0.8)² − 0.04 − 0.3/4 = 0.09 − 0.04 − 0.075 = −0.025
    # hdis = 2·0.16·5/4 = 0.4
    r = A.human_truth([[1, 0]], [0.8], [5], a_hat=[0.1, 0.2])
    assert r["tot"][0] == pytest.approx(0.30)
    assert r["bias"][0] == pytest.approx(-0.025)
    assert r["hdis"][0] == pytest.approx(0.4)
    # μ = (0.5, −0.5)：ȳᶜ = mean(0.5, 0.5) = 0.5 → 同上；μ = (0.5, 0.5)：ȳᶜ = 0 → 0.64 − 0.04 − 0.075
    assert A.human_truth([[1, 0]], [0.8], [5], a_hat=[0.1, 0.2], mu=[0.5, 0.5])["bias"][0] == pytest.approx(0.525)


def test_human_truth_edges():
    r = A.human_truth([[1, 1]], [1.0], [1])                 # m < 2 → NaN；无 a_hat → bias NaN
    assert math.isnan(r["tot"][0]) and math.isnan(r["bias"][0]) and math.isnan(r["hdis"][0])
    r = A.human_truth([[1, 1, 1]], [1.0], [5], a_hat=0.0)   # 人与 judge 全一致 → 全 0
    assert r["tot"][0] == 0 and r["bias"][0] == 0 and r["hdis"][0] == 0


def test_human_truth_tot_unbiased_exact():
    # J = 1，p = 0.3，q = 0.6，m = 3：E[tot] = p(1−p) + (p − q)² = 0.21 + 0.09 = 0.30
    p, q, m = 0.3, 0.6, 3
    e = 0.0
    for y in (0, 1):
        for k in range(m + 1):
            pr = (p if y else 1 - p) * math.comb(m, k) * q ** k * (1 - q) ** (m - k)
            e += pr * A.human_truth([[y]], [k / m], [m])["tot"][0]
    assert e == pytest.approx(0.30)


def test_majority_mismatch():
    Y = [[1, 1, 0], [0, 0, 1], [1, 1, 1], [1, 0, 0]]
    out = A.majority_mismatch(Y, [0.2, 0.2, 0.5, 0.8])
    assert out[0] == 1 and out[1] == 0 and math.isnan(out[2]) and out[3] == 1


# ------------------------------------------------------------------ 评估量
def test_spearman_and_pearson():
    assert A.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert A.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    # 单调非线性 → Spearman 1、Pearson < 1
    x = np.arange(1, 8)
    assert A.spearman(x, x ** 3) == pytest.approx(1.0)
    assert A.pearson(x, x ** 3) < 1
    # NaN 成对剔除；有效 < 3 → NaN；常数 → NaN
    assert A.spearman([1, 2, np.nan, 4], [1, 2, 9, 4]) == pytest.approx(1.0)
    assert math.isnan(A.spearman([1, 2], [1, 2]))
    assert math.isnan(A.spearman([1, 1, 1], [1, 2, 3]))


def test_partial_spearman_hand():
    # x = y = z：|ρ_xz| = 1 → 分母 0 → NaN
    z = np.arange(10.0)
    assert math.isnan(A.partial_spearman(z, z, z))
    # 随机数据：与公式逐项代入一致
    rng = np.random.default_rng(0)
    x, y, z = rng.normal(size=(3, 50))
    rxy, rxz, ryz = A.spearman(x, y), A.spearman(x, z), A.spearman(y, z)
    exp = (rxy - rxz * ryz) / math.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
    assert A.partial_spearman(x, y, z) == pytest.approx(exp)
    assert math.isnan(A.partial_spearman([1, 2, 3], [1, 2, 3], [3, 1, 2]))     # 有效 < 4
    # 多控制变量：k = 1 时残差法与公式恒等；k = 2 时列表与 (n, 2) 数组两种传法一致
    assert A.partial_spearman(x, y, [z]) == pytest.approx(exp)
    z2 = rng.normal(size=50)
    v = A.partial_spearman(x, y, [z, z2])
    assert -1 <= v <= 1
    assert A.partial_spearman(x, y, np.column_stack([z, z2])) == pytest.approx(v)


def test_self_jitter():
    assert A.self_jitter([[1, 1, 0], [0, 0, 0]]) == pytest.approx((2 / 3 + 0) / 2)
    assert A.self_jitter([[1]]) is None


def test_auc_hand():
    # 正类 {0.8, 0.4}，负类 {0.6, 0.2}：比较 4 对，胜 3 → 0.75
    assert A.auc([0.8, 0.6, 0.4, 0.2], [1, 0, 1, 0]) == pytest.approx(0.75)
    # 平票记 ½
    assert A.auc([1, 1], [1, 0]) == pytest.approx(0.5)
    assert A.auc([3, 2, 1], [1, 1, 0]) == 1.0
    assert math.isnan(A.auc([1, 2], [1, 1]))
    assert A.auc([0.8, 0.6, np.nan], [1, 0, 0]) == 1.0


def test_top_fraction_label():
    lab = A.top_fraction_label(np.arange(10.0), 0.2)
    np.testing.assert_array_equal(lab, [0] * 8 + [1] * 2)
    lab = A.top_fraction_label([1, 1, 1, 1, np.nan], 0.2)      # 全平票：平均秩 2.5 ≤ 4·0.8 → 全为 0
    assert list(lab[:4]) == [0, 0, 0, 0] and math.isnan(lab[4])


def test_rank_combo():
    c = A.rank_combo([1, 2, 3], [3, 2, 1])
    np.testing.assert_allclose(c, [4 / 3, 4 / 3, 4 / 3])
    c = A.rank_combo([1, 2, np.nan], [1, 2, 3])
    np.testing.assert_allclose(c[:2], [1.0, 2.0])
    assert math.isnan(c[2])


def test_spearman_brown():
    assert A.spearman_brown(0.5, 2) == pytest.approx(2 / 3)
    assert A.spearman_brown(0.0, 2) == 0.0
    assert A.spearman_brown(1.0, 3) == pytest.approx(1.0)
    assert math.isnan(A.spearman_brown(-1.0, 2))


# ======================================================================
# F3.1 评审修正新增（develop agent（F3.1/F3.2 评审修正），2026-10-14 17:40）
# ======================================================================
def test_a_hat_same_batch_identity_with_s0():
    """评审 B1：同一批重复判定上 Σ_j â_j / J² ≡ s0 / (2J)（代数恒等，不是巧合）。"""
    rng = np.random.default_rng(0)
    for _ in range(20):
        d = [list(rng.integers(0, 2, rng.integers(2, 7))) for _ in range(4)]
        assert A.a_hat(d).sum() / 4 ** 2 == pytest.approx(A.self_jitter(d) / (2 * 4))


def test_bias_exact_expectation_with_independent_a_hat():
    """E[bias] = (p̄ − μ̄ − q)²，当 â 来自与 y 独立的另一批重复判定（评审 I5 要求的精确期望单测）。"""
    p, mu, q, m, R = (0.3, 0.6), (0.05, -0.1), 0.4, 3, 2
    e = 0.0
    for y in product([0, 1], repeat=2):
        py = np.prod([pj if yj else 1 - pj for pj, yj in zip(p, y)])
        for k in range(m + 1):
            pk = math.comb(m, k) * q ** k * (1 - q) ** (m - k)
            for v in product(product([0, 1], repeat=R), repeat=2):          # 每 judge R 次独立的 â 用判定
                pv = np.prod([np.prod([p[j] if x else 1 - p[j] for x in v[j]]) for j in range(2)])
                ah = A.a_hat([list(x) for x in v])
                b = A.human_truth(np.array([y], float), [k / m], [m], a_hat=ah, mu=mu)["bias"][0]
                e += py * pk * pv * b
    assert e == pytest.approx((np.mean(p) - np.mean(mu) - q) ** 2)


def test_crossfit_split_disjoint_and_short():
    d = [[1, 0, 1, 1, 0], [0, 0, 1, 1]]
    aux, rest = A.crossfit_split(d, n_aux=2)
    assert aux == [[1, 0], [0, 0]] and rest == [[1, 1, 0], [1, 1]]
    assert A.crossfit_split([[1, 0, 1], [1, 1, 1, 1]], n_aux=2) is None   # 第 1 个只剩 1 次 < min_rest


def test_signals_matches_components():
    dg, dm = [[1, 1, 0], [0, 0, 0]], [[1, 1, 1], [0, 1, 0]]
    s = A.signals(dg, dm)
    assert s["s0"] == A.self_jitter(dg) and s["s1"] == A.panel_disagreement_net(dg)
    assert s["s2a"] == A.paraphrase_flip_net(zip(dg, dm))
    sh = A.paraphrase_shift([(["MET" if x else "UNMET" for x in a], ["MET" if x else "UNMET" for x in b]) for a, b in zip(dg, dm)])
    assert s["s2b"] == sh["abs"] and s["s2q"] == sh["sq"]


def test_null_sim_items_deterministic_extremes():
    """P ∈ {0, 1} 时全部判定确定：s0 = 0、s1 = 0 或 1，q* = p̄ − μ̄；m 人全同 → hdis = 0。"""
    P = np.array([[1.0, 1.0, 1.0], [0.0, 1.0, 1.0]])
    R = np.full((2, 3), 5)
    out = A.null_sim_items(P, R, P, R, np.array([5, 5]), np.zeros(3), np.random.default_rng(0), xi_sd=np.zeros(2))
    assert out["q_xi"][0] == 1.0 and out["bias_xi"][0] == 0      # ξ 的 sd = 0 → 与 ξ ≡ 0 同分布
    assert set(out) >= {"s0", "s1", "s2a", "s0_cf", "s1_cf", "bias", "bias_c", "bias_cf", "hdis", "mism", "q", "tot"}
    np.testing.assert_allclose(out["s0"], [0, 0])
    np.testing.assert_allclose(out["s0_cf"], [0, 0])
    assert out["q"][0] == 1.0                                   # 第 2 项 q* = 2/3，q̂ 随机，不检查
    assert out["s1"][0] == 0 and out["s1"][1] == pytest.approx(2 / 3)
    assert out["hdis"][0] == 0
    # 第 1 项：y 全 1、q̂ = 1、â = 0 → 三种 bias 口径都 = 0
    assert out["bias"][0] == out["bias_c"][0] == out["bias_cf"][0] == 0


def test_null_summary_mode_share_detectable():
    s = A.null_summary([1.0, 2.0, 3.0, np.nan])
    assert s["mean"] == 2.0 and s["n"] == 3 and s["q"][0] == pytest.approx(1.05)
    assert A.null_summary([np.nan])["n"] == 0
    assert A.mode_share([0.1, 0.1, 0.1 + 1e-13, 0.5, np.nan]) == 0.75
    r = A.detectable_latent(0.07, 0.43, 0.89)
    assert r["mde_obs"] == pytest.approx(0.196) and r["mde_latent"] == pytest.approx(0.196 / math.sqrt(0.43 * 0.89))
    assert math.isnan(A.detectable_latent(0.1, 0.0, 0.5)["mde_latent"])


def test_null_sim_hb_gold_hand_cases():
    """η ≡ 0（HealthBench gold 结构；develop agent（评审复算 R1–R7），2026-10-19，RM-09）。

    第 1 项 P = (1, 1, 0, 0)：判定确定 → s0 = 0；6 对里 4 对两两全不同 → s1 = 4/6；pdis = 2·2·2/(4·3) = 2/3；
        q* = ½，jg = 0（p̂ ∈ {0, 1}）。
    第 2 项 P 全 1、m = 3：q* = 1 → q̂ = 1，y 全 1、â = 0 → gap = 0、mism = 0、tot = 0、bias = 0、hdis = 0。
    """
    P = np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    out = A.null_sim_hb_gold(P, np.array([2, 3]), np.random.default_rng(0), k=2, xi_sd=np.zeros(2))
    np.testing.assert_allclose(out["s0"], [0, 0])
    assert out["s1"][0] == pytest.approx(2 / 3) and out["s1"][1] == 0
    assert out["pdis"][0] == pytest.approx(2 / 3) and out["pdis"][1] == 0
    np.testing.assert_allclose(out["jg"], [0, 0])
    assert out["q"][1] == 1.0 and out["gap"][1] == 0 and out["mism"][1] == 0
    assert out["tot"][1] == 0 and out["bias"][1] == 0 and out["hdis"][1] == 0
    assert out["q_xi"][1] == 1.0 and out["bias_xi"][1] == 0          # ξ 的 sd = 0 → 与 ξ̄ ≡ 0 同分布
    assert {f"y{j}" for j in range(4)} <= set(out) and {"y0", "jg3"} <= set(out)
