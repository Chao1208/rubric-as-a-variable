"""F1.1.1 三层模型公式（`lib.formulas` 2026-10-10 段）与 `stats.cluster_boot_counts` 的手算单测。

撰写者：develop agent（主 session 派发）　时间：2026-10-10 16:00
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from lib import formulas as F, stats as S


def test_bernoulli_var_unbiased_hand_and_theta_identity():
    # p̂ = 2/5, n = 5：0.4·0.6·5/4 = 0.3
    assert F.bernoulli_var_unbiased(0.4, 5) == pytest.approx(0.3)
    assert F.bernoulli_var_unbiased(1.0, 5) == 0.0
    assert math.isnan(F.bernoulli_var_unbiased(0.0, 1))
    # θ（两两不一致率）= 2 × 本式，逐个 k 恒等：k=2,R=5 → 不一致对 2·3 = 6 / C(5,2)=10 = 0.6
    for k in range(6):
        v = ["满足"] * k + ["不满足"] * (5 - k)
        assert S.discordance(v) == pytest.approx(2 * F.bernoulli_var_unbiased(k / 5, 5))
    # 无偏性：p = 0.3、n = 4 的精确期望 Σ_k C(4,k) p^k q^(4−k) · (k/4)(1−k/4)·4/3 = p(1−p)
    p, n = 0.3, 4
    e = sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) * F.bernoulli_var_unbiased(k / n, n) for k in range(n + 1))
    assert e == pytest.approx(p * (1 - p))


def test_judge_bias_hand():
    # y = [1,1,0,1]，q̂ = [0.8, 1.0, 0.2, 0.6] → 差 [0.2, 0, −0.2, 0.4] → 均值 0.1
    assert F.judge_bias([1, 1, 0, 1], [0.8, 1.0, 0.2, 0.6]) == pytest.approx(0.1)
    assert math.isnan(F.judge_bias([], []))
    with pytest.raises(ValueError):
        F.judge_bias([1], [0.5, 0.5])


def test_item_deviation_var_hand():
    # p̂ = [0.8, 0.4, 1.0]，R = [5,5,5]；q̂ = [0.6, 0.6, 0.8]，m = [5,5,5]
    # d = [0.2, −0.2, 0.2]，均值 0.2/3；Var(ddof=1) = Σ(d−d̄)²/2
    #   d−d̄ = [0.1333, −0.2667, 0.1333] → 平方和 0.017778+0.071111+0.017778 = 0.106667 → /2 = 0.053333
    # judge 噪声：p̂(1−p̂)/4 = [0.04, 0.06, 0] → 均值 0.033333
    # 人类噪声：q̂(1−q̂)/4 = [0.06, 0.06, 0.04] → 均值 0.053333
    # σ²_ε = 0.053333 − 0.033333 − 0.053333 = −0.033333（可为负，不截断）
    r = F.item_deviation_var([0.8, 0.4, 1.0], [5, 5, 5], [0.6, 0.6, 0.8], [5, 5, 5])
    assert r["var_obs"] == pytest.approx(0.16 / 3)
    assert r["noise_judge"] == pytest.approx(0.1 / 3)
    assert r["noise_human"] == pytest.approx(0.16 / 3)
    assert r["sigma2_eps"] == pytest.approx(-0.1 / 3)
    with pytest.raises(ValueError):
        F.item_deviation_var([0.5, 0.5], [1, 5], [0.6, 0.6], [5, 5])
    with pytest.raises(ValueError):
        F.item_deviation_var([0.5], [5], [0.6], [5])


def test_item_deviation_var_unbiased_by_simulation():
    # 真 σ²_ε = 0.01：p = q + 0.05 + ε，ε ~ U(±√0.03)（方差 0.03/3 = 0.01），q ∈ [0.3, 0.7] 使 p 不越界；
    # R = 5，m = 5。蒙特卡洛均值应回到 0.01（不扣噪声时约为 0.01 + 0.04 + 0.04）
    rng = np.random.default_rng(3)
    est = []
    for _ in range(400):
        q = rng.uniform(0.3, 0.7, 300)
        p = q + 0.05 + rng.uniform(-math.sqrt(0.03), math.sqrt(0.03), 300)
        ph, qh = rng.binomial(5, p) / 5, rng.binomial(5, q) / 5
        est.append(F.item_deviation_var(ph, np.full(300, 5), qh, np.full(300, 5))["sigma2_eps"])
    assert np.mean(est) == pytest.approx(0.01, abs=0.0015)


def test_majority_agreement_matches_indicator():
    # q̂ > 0.5 → 多数票 满足：y=1 一致；q̂ < 0.5 → 多数票 不满足：y=0 一致
    y = np.array([1, 0, 1, 0])
    q = np.array([0.8, 0.8, 0.2, 0.25])
    assert list(F.majority_agreement(y, q)) == [1.0, 0.0, 0.0, 1.0]
    assert F.majority_agreement(0.7, 0.9) == pytest.approx(0.7)       # 倾向 → 期望一致率
    with pytest.raises(ValueError):
        F.majority_agreement([1], [0.5])


def test_agreement_decomposition_hand():
    # y = [1, 0, 0]，q̂ = [0.8, 0.6, 0.2]
    # a = [1, 0, 1] → A = 2/3
    # clarity = mean(|q̂−.5|) = (0.3 + 0.1 + 0.3)/3 = 0.7/3
    # judge = mean((y−q̂)s) = (0.2·1 + (−0.6)·1 + (−0.2)·(−1))/3 = (0.2 − 0.6 + 0.2)/3 = −0.2/3
    # 0.5 + 0.7/3 − 0.2/3 = 0.5 + 0.5/3 = 2/3 ✓
    r = F.agreement_decomposition([1, 0, 0], [0.8, 0.6, 0.2])
    assert r["A"] == pytest.approx(2 / 3)
    assert r["clarity"] == pytest.approx(0.7 / 3)
    assert r["judge"] == pytest.approx(-0.2 / 3)
    assert r["A"] == pytest.approx(0.5 + r["clarity"] + r["judge"])


def test_agreement_decomposition_closes_row_by_row():
    # 恒等式逐例闭合：任意 y ∈ {0,1}、q̂ ∈ {k/m}\{0.5}，每一行 a_i = 0.5 + |q̂_i−.5| + (y_i−q̂_i)s_i
    rng = np.random.default_rng(11)
    m = rng.integers(3, 6, 5000)
    q = rng.integers(0, 6, 5000).clip(max=m) / m
    keep = q != 0.5
    y, q = rng.integers(0, 2, 5000)[keep].astype(float), q[keep]
    a = F.majority_agreement(y, q)
    s = np.sign(q - 0.5)
    np.testing.assert_allclose(a, 0.5 + np.abs(q - 0.5) + (y - q) * s, atol=1e-12)
    assert set(np.unique(a)) <= {0.0, 1.0}
    maj_met = q > 0.5
    np.testing.assert_array_equal(a == 1, (y == 1) == maj_met)       # = 1{y = 多数票}
    for idx in (np.arange(len(y)), np.arange(0, len(y), 7)):           # 任意子集上均值也闭合
        r = F.agreement_decomposition(y[idx], q[idx])
        assert r["A"] == pytest.approx(0.5 + r["clarity"] + r["judge"], abs=1e-12)


def test_joint_cluster_bootstrap_matches_bootstrap_stat_ci():
    # 单表：与同种子 bootstrap_stat_ci 逐次相同
    vals = np.array([1., 0, 1, 1, 0, 0, 1, 1, 0, 1])
    keys = ["a", "a", "b", "c", "c", "c", "d", "e", "e", "f"]
    cl = S.build_clusters(keys, order="sorted")
    lo, hi = S.bootstrap_stat_ci(cl, lambda ix: vals[ix].mean(), b=500, rng=np.random.default_rng(5))
    d = S.joint_cluster_bootstrap({"t": keys}, {"m": ("t", lambda ix: vals[ix].mean())}, b=500,
                                  rng=np.random.default_rng(5))
    assert S.percentile_ci(d["m"]) == pytest.approx((lo, hi))
    # 两表联合：同一 task 一起进出 —— 表 u 是表 t 每行复制一份，两表均值逐次相等
    d2 = S.joint_cluster_bootstrap({"t": keys, "u": keys + keys},
                                   {"a": ("t", lambda ix: vals[ix].mean()),
                                    "b": ("u", lambda ix: np.concatenate([vals, vals])[ix].mean())},
                                   b=200, rng=np.random.default_rng(1))
    np.testing.assert_allclose(d2["a"], d2["b"])


def test_agreement_human_noise_term_hand():
    # α = β = 1（均匀先验）：k=5,m=5 → 后验 6/7，q̂=1，s=+1 → 6/7 − 1 = −1/7
    #                      k=1,m=5 → 后验 2/7，q̂=0.2，s=−1 → −(2/7 − 0.2) = −(10/35 − 7/35) = −3/35
    # 均值 = (−5/35 − 3/35)/2 = −4/35
    assert F.agreement_human_noise_term([5, 1], [5, 5], 1.0, 1.0) == pytest.approx(-4 / 35)
    # 先验极弱（α, β → 0）：后验 → q̂，成分 → 0
    assert F.agreement_human_noise_term([4, 2], [5, 5], 1e-9, 1e-9) == pytest.approx(0, abs=1e-8)
    with pytest.raises(ValueError):
        F.agreement_human_noise_term([2], [4], 1.0, 1.0)


def test_joint_cluster_bootstrap_vector_stat():
    keys = ["a", "b", "b", "c"]
    v = np.array([1., 2, 3, 4])
    d = S.joint_cluster_bootstrap({"t": keys}, {"v": ("t", lambda ix: np.array([v[ix].mean(), v[ix].sum()]))},
                                  b=50, rng=np.random.default_rng(0))
    assert d["v"].shape == (50, 2)


def test_squared_mean_unbiased_hand():
    # d = [0.1, 0.3]：d̄ = 0.2 → 0.04；s² = ((−0.1)² + 0.1²)/1 = 0.02 → /2 = 0.01 → 0.03
    assert F.squared_mean_unbiased([0.1, 0.3]) == pytest.approx(0.03)
    assert math.isnan(F.squared_mean_unbiased([0.1]))


def test_grouped_mu2_hand():
    # d = [0.1, 0.3, −0.1, −0.3]，组 a,a,b,b
    # 粗：d̄ = 0，s² = (0.01+0.09+0.01+0.09)/3 = 0.2/3 → 0 − 0.2/12 = −1/60
    # 细：a：0.2² − 0.02/2 = 0.03；b 对称 0.03 → 加权 0.03
    # moved = 0.03 + 1/60
    r = F.grouped_mu2([0.1, 0.3, -0.1, -0.3], ["a", "a", "b", "b"])
    assert r["mu2_coarse"] == pytest.approx(-1 / 60)
    assert r["mu2_fine"] == pytest.approx(0.03)
    assert r["moved"] == pytest.approx(0.03 + 1 / 60)
    assert (r["n"], r["n_dropped"], r["n_groups"]) == (4, 0, 2)
    # 单项组被两边一起剔除
    r = F.grouped_mu2([0.1, 0.3, 9.0], ["a", "a", "z"])
    assert (r["n"], r["n_dropped"]) == (2, 1)
    assert r["mu2_coarse"] == pytest.approx(r["mu2_fine"])           # 只剩一组：细 = 粗
    assert math.isnan(F.grouped_mu2([0.1, 0.2], ["a", "b"])["moved"])


def test_grouped_mu2_unbiased_and_closes_with_item_deviation_var():
    # 两组真 μ = ±0.1、组内 ε 方差 0.005：组间真方差 0.01 应全部挪出；μ²+σ²_ε 与分组无关
    rng = np.random.default_rng(7)
    est, gap = [], []
    for _ in range(300):
        g = np.repeat([0, 1], 150)
        q = rng.uniform(0.3, 0.7, 300)
        p = np.clip(q + np.where(g == 0, 0.1, -0.1) + rng.normal(0, math.sqrt(0.005), 300), 0, 1)
        ph, qh = rng.binomial(5, p) / 5, rng.binomial(5, q) / 5
        r = F.grouped_mu2(ph - qh, g)
        est.append(r["moved"])
        e = F.item_deviation_var(ph, np.full(300, 5), qh, np.full(300, 5))["sigma2_eps"]
        ef = sum(F.item_deviation_var(ph[g == k], np.full(150, 5), qh[g == k], np.full(150, 5))["sigma2_eps"]
                 for k in (0, 1)) / 2
        gap.append((r["mu2_coarse"] + e) - (r["mu2_fine"] + ef))
    assert np.mean(est) == pytest.approx(0.01, abs=0.0015)
    np.testing.assert_allclose(gap, 0, atol=1e-12)


def test_grouped_mu2_cluster_robust():
    d = np.array([0.1, 0.3, -0.1, -0.3, 0.2, 0.0])
    g = np.array(["a", "a", "b", "b", "a", "b"])
    # 每项自成一簇：簇稳健 C/(C−1)·Σ(d−m)²/n² = s²/n，与项独立口径逐位相同
    r0, r1 = F.grouped_mu2(d, g), F.grouped_mu2(d, g, clusters=np.arange(6))
    for k in ("mu2_coarse", "mu2_fine", "moved"):
        assert r1[k] == pytest.approx(r0[k])
    # 手算：簇 x = {0,1}、y = {2,3}、z = {4,5}；粗 d̄ = 0.2/6 = 1/30，簇和 S = [0.4, −0.4, 0.2]，n_c = 2
    #   残差 S − 2·d̄ = [0.3333, −0.4667, 0.1333] → 平方和 0.111+0.2178+0.0178 = 0.34667
    #   V̂ = 3/2 · 0.34667 / 36 = 0.014444 → μ²_粗 = 1/900 − 0.014444 = −0.013333
    r = F.grouped_mu2(d, g, clusters=["x", "x", "y", "y", "z", "z"])
    assert r["mu2_coarse"] == pytest.approx(1 / 900 - 1.5 * 0.34666667 / 36, abs=1e-7)
    # 组 a：项 {0,1,4} 簇 x,z → 两簇；组 b：项 {2,3,5} 簇 y,z → 两簇
    #   a：m = 0.2，簇和 [0.4, 0.2]，n_c [2, 1] → 残差 [0, 0] → V̂ = 0 → 0.04
    #   b：m = −0.4/3，簇和 [−0.4, 0]，n_c [2, 1] → 残差 [−0.4+0.26667, 0.13333] = [−0.13333, 0.13333]
    #      → V̂ = 2 · 0.035556 / 9 = 0.0079012 → 0.017778 − 0.0079012 = 0.0098765
    assert r["mu2_fine"] == pytest.approx((0.04 + 0.0177778 - 0.0079012) / 2, abs=1e-6)
    # 按 task 分组（组内只有 1 簇）退回 s²_g/n_g：与不给 clusters 相同
    rt = F.grouped_mu2(d, ["x", "x", "y", "y", "z", "z"], clusters=["x", "x", "y", "y", "z", "z"])
    assert rt["mu2_fine"] == pytest.approx(F.grouped_mu2(d, ["x", "x", "y", "y", "z", "z"])["mu2_fine"])


def test_grouped_mu2_cluster_robust_unbiased_under_task_effect():
    # 6 组真 μ_g ∈ ±0.1（组间方差 0.01）；每组 20 个 task × 5 项，task 效应方差 0.01、项残差方差 0.01
    # 项独立口径低估均值的抽样方差，组越多 moved 越被高估；簇稳健口径应回到 0.01
    rng = np.random.default_rng(5)
    mu_g = np.array([0.1, -0.1, 0.1, -0.1, 0.1, -0.1])
    g = np.repeat(np.arange(6), 100)
    task = np.repeat(np.arange(120), 5)
    est_c, est_i = [], []
    for _ in range(400):
        d = mu_g[g] + rng.normal(0, 0.1, 120)[task] + rng.normal(0, 0.1, 600)
        est_c.append(F.grouped_mu2(d, g, clusters=task)["moved"])
        est_i.append(F.grouped_mu2(d, g)["moved"])
    # 项独立口径的偏差：每组 Var(m_g) 真值 0.01/20 + 0.01/100 = 6e−4，按项独立只扣约 2e−4，
    # 粗侧同理偏 ~1e−4 → moved 约高估 3e−4
    assert np.mean(est_c) == pytest.approx(0.01, abs=0.0006)
    assert np.mean(est_i) - np.mean(est_c) == pytest.approx(3e-4, abs=1e-4)


# ---------------- 四层模型（F1.1.2）  撰写者：主 session（Ducc）　时间：2026-10-10 21:15
def test_shared_item_var_hand():
    # 两项 × 两个 judge；judge 均值：A = (0.2+0)/2 = 0.1，B = (0.4−0.2)/2 = 0.1
    # 去均值：A [0.1, −0.1]，B [0.3, −0.3] → 逐项乘积 0.03、0.03 → pair_cov 0.03
    # 人类噪声 q̂(1−q̂)/(m−1)：项 1 0.8·0.2/4 = 0.04，项 2 0.5·0.5/4 = 0.0625 → 0.05125
    r = F.shared_item_var([0.2, 0.4, 0.0, -0.2], ["i1", "i1", "i2", "i2"], ["A", "B", "A", "B"],
                          [0.04, 0.04, 0.0625, 0.0625])
    assert r["pair_cov"] == pytest.approx(0.03)
    assert r["noise_human"] == pytest.approx(0.05125)
    assert r["sigma2_eta"] == pytest.approx(0.03 - 0.05125)
    assert r["n_items"] == 2
    assert math.isnan(F.shared_item_var([0.1, 0.2], ["i1", "i2"], ["A", "A"], [0, 0])["sigma2_eta"])


def test_shared_item_var_unbiased_by_simulation():
    # 真 σ²_η = 0.01、σ²_ξ = 0.02；9 judge × 400 项，单次判定 y ~ Bern(p)，人类 m = 5
    # 共享估计应回到 0.01（judge 噪声不用扣，人类噪声要扣）
    rng = np.random.default_rng(13)
    est = []
    for _ in range(150):
        q = rng.uniform(0.3, 0.7, 400)
        eta = rng.uniform(-math.sqrt(0.03), math.sqrt(0.03), 400)
        mu = rng.uniform(-0.05, 0.05, 9)
        p = np.clip(q[:, None] + mu[None, :] + eta[:, None] + rng.uniform(-math.sqrt(0.06), math.sqrt(0.06), (400, 9)), 0, 1)
        y = rng.binomial(1, p).astype(float)
        qh = rng.binomial(5, q) / 5
        item, judge = np.repeat(np.arange(400), 9), np.tile(np.arange(9), 400)
        hn = np.repeat(qh * (1 - qh) / 4, 9)
        est.append(F.shared_item_var((y - qh[:, None]).ravel(), item, judge, hn)["sigma2_eta"])
    # 截断 p 到 [0,1] 会略压低真值，容差放宽
    assert np.mean(est) == pytest.approx(0.01, abs=0.0015)


def test_pairwise_judge_cov_matches_shared_when_balanced():
    rng = np.random.default_rng(2)
    d = rng.normal(0, 0.2, (50, 4)) + rng.normal(0, 0.1, (50, 1))
    item, judge = np.repeat(np.arange(50), 4), np.tile(np.arange(4), 50)
    hn = np.full(200, 0.001)
    P = F.pairwise_judge_cov(d.ravel(), item, judge, hn, 4)
    assert np.isnan(np.diag(P)).all()
    # 平衡设计：逐对均值的平均 = 整体估计
    assert np.nanmean(P[np.triu_indices(4, 1)]) == pytest.approx(F.shared_item_var(d.ravel(), item, judge, hn)["sigma2_eta"])


def test_cross_pool_check_hand_and_sim():
    # 手算：q1 = [0.8, 0.2, 0.6]，m1 = 5；q2 = [0.6, 0.4, 0.6]，m2 = 5；gap1 = [−0.2, 0.2, 0]
    # n1 = [0.04, 0.04, 0.06]；n2 = [0.06, 0.06, 0.06]；x = q2 − q1 = [−0.2, 0.2, 0]
    # excess = mean(x² − n1 − n2) = mean([0.04−0.1, 0.04−0.1, −0.12]) = −0.08
    # cov(x, gap1) = Var(x) = 0.04；var_gap = 0.04；slope = 1；rho1 = 0.04 − 0.14/3
    r = F.cross_pool_check([0.8, 0.2, 0.6], [5, 5, 5], [0.6, 0.4, 0.6], [5, 5, 5], [-0.2, 0.2, 0])
    assert r["excess"] == pytest.approx(-0.08)
    assert r["slope"] == pytest.approx(1.0)
    assert r["rho1"] == pytest.approx(0.04 - 0.14 / 3)
    with pytest.raises(ValueError):
        F.cross_pool_check([0.5] * 3, [1, 5, 5], [0.5] * 3, [5] * 3, [0] * 3)
    # 模拟：第一组人整组偏离 σ²_ρ1 = 0.01、judge 共享 η = 0.01 → rho1 ≈ 0.01（不受 η 影响）
    rng = np.random.default_rng(4)
    est = []
    for _ in range(300):
        q = rng.uniform(0.3, 0.7, 500)
        rho = rng.uniform(-math.sqrt(0.03), math.sqrt(0.03), 500)
        eta = rng.uniform(-math.sqrt(0.03), math.sqrt(0.03), 500)
        q1 = rng.binomial(5, np.clip(q + rho, 0, 1)) / 5
        q2 = rng.binomial(5, q) / 5
        jbar = q + eta + rng.normal(0, 0.05, 500)
        est.append(F.cross_pool_check(q1, np.full(500, 5), q2, np.full(500, 5), jbar - q1)["rho1"])
    assert np.mean(est) == pytest.approx(0.01, abs=0.0015)


def test_single_shot_item_var_hand_and_sim():
    # d = [0.2, −0.2, 0.6]：均值 0.2，Var(ddof=1) = (0 + 0.16 + 0.16)/2 = 0.16；− 0.05 − mean([0.04,0.04,0.01]) = 0.03 → 0.08
    assert F.single_shot_item_var([0.2, -0.2, 0.6], 0.05, [0.04, 0.04, 0.01]) == pytest.approx(0.08)
    assert math.isnan(F.single_shot_item_var([0.1], 0.0, [0.0]))
    # 模拟：σ²_ε = 0.01，judge 噪声用真 E[p(1−p)] 给定 → 回到 0.01
    rng = np.random.default_rng(21)
    est = []
    for _ in range(400):
        q = rng.uniform(0.3, 0.7, 2000)
        p = q + 0.03 + rng.uniform(-math.sqrt(0.03), math.sqrt(0.03), 2000)
        y, qh = rng.binomial(1, p), rng.binomial(5, q) / 5
        est.append(F.single_shot_item_var(y - qh, np.mean(p * (1 - p)), qh * (1 - qh) / 4))
    assert np.mean(est) == pytest.approx(0.01, abs=0.0015)


def test_ensemble_mse_hand_and_pred():
    # 2 项 × 2 judge：Y = [[1,0],[1,1]]，q̂ = [0.6, 0.8]，人类噪声 [0.06, 0.04]
    # 子集 {0}：差 [0.4, 0.2] → (0.16+0.04)/2 = 0.10；{0,1}：均值 [0.5, 1] → 差 [−0.1, 0.2] → 0.025；扣 0.05
    r = F.ensemble_mse([[1, 0], [1, 1]], [0.6, 0.8], [0.06, 0.04], [[0], [0, 1]])
    np.testing.assert_allclose(r, [0.05, -0.025])
    np.testing.assert_allclose(F.ensemble_mse_pred(0.01, 0.02, 0.02, [1, 4]), [0.05, 0.02])


def test_ensemble_mse_matches_pred_by_simulation():
    # 真 σ²_η = 0.01、σ²_ξ = 0.02，9 judge；去 μ 后 K-judge 平均的 MSE 应贴合 σ²_η + (σ²_ξ + E[p(1−p)])/K
    rng = np.random.default_rng(8)
    n = 3000
    q = rng.uniform(0.3, 0.7, n)
    eta = rng.uniform(-math.sqrt(0.03), math.sqrt(0.03), n)
    p = q[:, None] + eta[:, None] + rng.uniform(-math.sqrt(0.06), math.sqrt(0.06), (n, 9))
    p = np.clip(p, 0, 1)
    y = rng.binomial(1, p).astype(float)
    qh = rng.binomial(5, q) / 5
    hn = qh * (1 - qh) / 4
    for k in (1, 3, 9):
        got = F.ensemble_mse(y, qh, hn, [list(range(k))])[0]
        assert got == pytest.approx(F.ensemble_mse_pred(0.01, 0.02, np.mean(p * (1 - p)), k), abs=0.004)


def test_ensemble_majority_agreement_hand():
    # q̂ = [0.8, 0.2]（人类多数：满足、不满足）；Y = [[1,1,0],[1,0,0]]
    # {0}：判 [1,1] → 一致 [1,0] → 0.5；{0,1,2}：均值 [2/3, 1/3] → 判 [1,0] → 1.0
    r = F.ensemble_majority_agreement([[1, 1, 0], [1, 0, 0]], [0.8, 0.2], [[0], [0, 1, 2]])
    np.testing.assert_allclose(r, [0.5, 1.0])
    with pytest.raises(ValueError):
        F.ensemble_majority_agreement([[1, 1]], [0.8], [[0, 1]])


def test_consensus_category_hand():
    # q̂ = 0.8（多数满足）：9 个里 8 个满足 → 同向；2 个满足 → 反向（7 个不满足）；5 个 → 分裂
    # q̂ = 0.2（多数不满足）：1 个满足 → 同向（8 个同边）；9 个满足 → 反向
    r = F.consensus_category([8, 2, 5, 1, 9], [9] * 5, [0.8, 0.8, 0.8, 0.2, 0.2])
    assert list(r) == [0, 2, 1, 0, 2]
    with pytest.raises(ValueError):
        F.consensus_category([3], [9], [0.5])
    with pytest.raises(ValueError):
        F.consensus_category([3], [9], [0.8], k=4)


# ---------------- 人类不稳定性（F2.1）  撰写者：主 session（Ducc）　时间：2026-10-10 22:15
def test_gtheory_pxr_hand():
    # Z = [[1,1],[1,0],[0,0]]：g = 0.5；行均 [1, .5, 0]；列均 [2/3, 1/3]
    # SS_p = 2·(.25+0+.25) = 1，df 2 → MS_p = .5
    # SS_r = 3·((1/6)²·2) = 1/6，df 1 → MS_r = 1/6
    # 残差 Z − 行 − 列 + g：[[1−1−2/3+.5, 1−1−1/3+.5], [1−.5−2/3+.5, 0−.5−1/3+.5], [0−0−2/3+.5, 0−0−1/3+.5]]
    #      = [[−1/6, 1/6], [1/3, −1/3], [−1/6, 1/6]] → SS_e = 4/36·... = (1/36+1/36+1/9+1/9+1/36+1/36) = 1/3，df 2 → MS_e = 1/6
    r = F.gtheory_pxr([[[1, 1], [1, 0], [0, 0]]])
    assert r["ms"]["p"] == pytest.approx(.5)
    assert r["ms"]["r"] == pytest.approx(1 / 6)
    assert r["sigma2_e"] == pytest.approx(1 / 6)
    assert r["sigma2_r"] == pytest.approx(0)
    assert r["sigma2_p"] == pytest.approx((.5 - 1 / 6) / 2)
    with pytest.raises(ValueError):
        F.gtheory_pxr([[[1, np.nan], [0, 1]]])


def test_gtheory_pxr_recovers_components_by_simulation():
    # 7 个区组 × 5 人 × 300 项；r = clip(q + α_a + γ)，单次 0/1。σ²_r + σ²_e 应回到 E[q(1−q)]，σ²_r 回到 Var(α)
    rng = np.random.default_rng(31)
    est_r, est_tot, true_tot = [], [], []
    for _ in range(60):
        blocks, tt = [], []
        for _b in range(7):
            q = rng.uniform(.2, .8, 300)
            a = rng.normal(0, .05, 5)
            p = np.clip(q[:, None] + a[None, :] + rng.normal(0, .05, (300, 5)), 0, 1)
            blocks.append(rng.binomial(1, p))
            tt.append(np.mean(p.mean(1) * (1 - p.mean(1)) + p.var(1)))
        r = F.gtheory_pxr(blocks)
        est_r.append(r["sigma2_r"]); est_tot.append(r["sigma2_r"] + r["sigma2_e"]); true_tot.append(np.mean(tt))
    assert np.mean(est_r) == pytest.approx(.0025, abs=.0006)              # 随机效应 ANOVA 估计对 σ²_α 无偏（截断略压低）
    assert np.mean(est_tot) == pytest.approx(np.mean(true_tot), abs=.004)


def test_rater_reliability_and_majority_curves():
    np.testing.assert_allclose(F.rater_reliability(.1, .02, .08, [1, 5]), [.5, .1 / .12])
    # 均匀先验：K = 1 时 A = E[max(p, 1−p)] = 3/4
    assert F.majority_truth_agreement(1, 1, 1)[0] == pytest.approx(.75, abs=1e-4)
    a = F.majority_truth_agreement(.6, .2, [1, 3, 5, 9])
    assert np.all(np.diff(a) > 0)
    # 两组各 1 人：P = E[2p(1−p)]；均匀先验 = 1/3
    assert F.panel_disagreement_prob(1, 1, 1, 1) == pytest.approx(1 / 3, abs=1e-4)
    with pytest.raises(ValueError):
        F.panel_disagreement_prob(1, 1, 2, 5)


def test_rewrite_vote_shift_hand_and_sim():
    # 手算：两个单元，base 5/5、4/5；mut 3/5、4/5
    r = F.rewrite_vote_shift([5, 4], [5, 5], [3, 4], [5, 5])
    d = np.array([-.4, 0.])
    hn = np.array([0 + .6 * .4 / 4, .8 * .2 / 4 + .8 * .2 / 4])
    assert r["shift"] == pytest.approx(-.2)
    assert r["raw"] == pytest.approx(np.mean(d ** 2))
    assert r["noise"] == pytest.approx(hn.mean())
    assert r["net"] == pytest.approx(r["raw"] - r["noise"])
    assert r["mu2"] + r["s2"] == pytest.approx(r["net"])
    assert np.isnan(F.rewrite_vote_shift([5], [5], [4], [5])["mu2"])
    # 模拟：q 在两侧相同（只有二项噪声）→ 净移动 ≈ 0；整体挪 0.05、逐题挪 sd 0.1 → μ² ≈ .0025、σ² ≈ .01
    rng = np.random.default_rng(3)
    q = rng.uniform(.2, .8, 200000)
    kb = rng.binomial(5, q)
    r0 = F.rewrite_vote_shift(kb, np.full(q.size, 5), rng.binomial(5, q), np.full(q.size, 5))
    assert abs(r0["net"]) < 1.5e-3 and abs(r0["mu2"]) < 3e-4
    qk = np.clip(q + .05 + rng.normal(0, .1, q.size), 0, 1)
    r1 = F.rewrite_vote_shift(kb, np.full(q.size, 5), rng.binomial(5, qk), np.full(q.size, 5))
    assert r1["mu2"] == pytest.approx(np.mean(qk - q) ** 2, abs=5e-4)
    assert r1["s2"] == pytest.approx(np.var(qk - q), abs=1.5e-3)
