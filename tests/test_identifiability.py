"""`lib.identifiability`（F3.4）单测：新公式的手算用例与边界、仿真器的已知真值恢复、命题 2 反例、命题 3 的口径问题。

撰写者：develop agent（线 D）　时间：2026-10-12 13:20
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from lib import formulas as F
from lib import identifiability as I


# ---------------------------------------------------------------- 新公式：手算与边界
def test_leniency_overdeduction_hand_and_unbiased_overall():
    # π = [0.2, 0.6]（m = 2）：s²_π = ((−0.2)² + 0.2²)/2 = 0.04，/(m−1) = 0.04
    assert I.leniency_overdeduction([[0.2, 0.6]])[0] == pytest.approx(0.04)
    # 精确枚举：E[q̂(1−q̂)/(m−1) | π] − Var(q̂ | π) = s²_π/(m−1)
    pi = np.array([0.2, 0.6])
    probs = {(a, b): (pi[0] if a else 1 - pi[0]) * (pi[1] if b else 1 - pi[1]) for a in (0, 1) for b in (0, 1)}
    e_hn = sum(p * ((a + b) / 2) * (1 - (a + b) / 2) / 1 for (a, b), p in probs.items())
    var_q = (pi[0] * (1 - pi[0]) + pi[1] * (1 - pi[1])) / 4
    assert e_hn - var_q == pytest.approx(0.04)
    # 相对总体倾向 q 无偏：随机抽人时 E[hn] = E[(q̂ − q)²]（蒙特卡洛，π ~ 两点分布 {0.2, 0.6}，q = 0.4）
    rng = np.random.default_rng(0)
    P = rng.choice([0.2, 0.6], size=(200_000, 5))
    k = (rng.random(P.shape) < P).sum(1)
    qh = k / 5
    assert np.mean(qh * (1 - qh) / 4) == pytest.approx(np.mean((qh - 0.4) ** 2), abs=2e-3)
    with pytest.raises(ValueError):
        I.leniency_overdeduction([0.2, 0.6])


def test_cross_pool_eta_hand_and_edges():
    # n = 2 题、J = 2：D1 = [[1, 0], [0, 1]] 去均值 [[.5, −.5], [−.5, .5]]；D2 = [[1, 1], [0, 0]] → [[.5, .5], [−.5, −.5]]
    # 每题 (ΣA)(ΣB) − Σ A·B = 0·1 − (.25 − .25) = 0 → 0
    assert I.cross_pool_eta([[1, 0], [0, 1]], [[1, 1], [0, 0]]) == pytest.approx(0.0)
    # D1 = D2 = [[1, 1], [0, 0]]：每题 (±1)² − 2·0.25 = 0.5，/(J(J−1)) = 0.25
    assert I.cross_pool_eta([[1, 1], [0, 0]], [[1, 1], [0, 0]]) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        I.cross_pool_eta([[1, 1]], [[1, 1]])
    with pytest.raises(ValueError):
        I.cross_pool_eta([[1], [0]], [[1], [0]])


def test_judge_only_xi_hand():
    # Y 两列完全相同 → Var − Cov = 0 → σ²_ξ = −ev1
    Y = np.array([[1, 1], [0, 0], [1, 1], [0, 0]], float)
    assert I.judge_only_xi(Y, 0.0) == pytest.approx(0.0)
    assert I.judge_only_xi(Y, 0.1) == pytest.approx(-0.1)
    assert I.judge_pair_cov_mean(Y) == pytest.approx(1 / 3)
    # 两列独立互补：Var = 1/3（ddof=1，[1,0,1,0]），Cov = −1/3 → 2/3
    Y = np.array([[1, 0], [0, 1], [1, 0], [0, 1]], float)
    assert I.judge_only_xi(Y, 0.0) == pytest.approx(2 / 3)
    assert I.judge_pair_cov_mean(Y) == pytest.approx(-1 / 3)
    with pytest.raises(ValueError):
        I.judge_pair_cov_mean([[1, 0]])


def test_one_factor_shared_recovers_loadings():
    lam = np.array([0.5, 1.0, 1.5, 2.0])
    C = np.outer(lam, lam) * 0.01
    np.fill_diagonal(C, np.nan)
    assert I.one_factor_shared(C) == pytest.approx(lam ** 2 * 0.01)
    # 等载荷时逐 judge 量 = 面板交叉平均
    C = np.full((3, 3), 0.02)
    assert I.one_factor_shared(C) == pytest.approx([0.02] * 3)
    with pytest.raises(ValueError):
        I.one_factor_shared(np.ones((2, 2)))


def test_selection_noise_bias_zero_without_selection():
    # k 按边际 beta-二项分布出现（不选题）时偏差恰为 0：精确枚举 m = 5、Beta(0.8, 0.2)
    from scipy.special import betaln, comb
    a, b, m = 0.8, 0.2, 5
    pk = np.array([comb(m, k) * math.exp(betaln(k + a, m - k + b) - betaln(a, b)) for k in range(m + 1)])
    bias = sum(pk[k] * I.selection_noise_bias([k], m, a, b) for k in range(m + 1))
    assert bias == pytest.approx(0.0, abs=1e-12)
    # 只选 k = 5（全票）：q̂ = 1 时扣除项为 0，而 E[(1 − q)² | k = 5] > 0 → 偏差为正
    assert I.selection_noise_bias([5], m, a, b) > 0


def test_frisch_bounds_hand_and_contain_truth():
    # 无测量误差、无 ω：δ_J = 0.5 δ_H → 下界 = 上界 = 0.5
    dh = np.array([-0.2, 0.0, 0.1, 0.3])
    r = I.frisch_bounds(0.5 * dh, dh, 0.0)
    assert r["lo"] == pytest.approx(0.5) and r["hi"] == pytest.approx(0.5)
    assert r["sigma2_h_max"] == pytest.approx(0.0, abs=1e-12)
    # 大样本：区间包含真 β
    rng = np.random.default_rng(1)
    t = rng.normal(0, 0.2, 50_000)
    r = I.frisch_bounds(0.6 * t + rng.normal(0, 0.1, t.size), t + rng.normal(0, 0.2, t.size), 0.0)
    assert r["lo"] < 0.6 < r["hi"]
    assert r["lo"] == pytest.approx(0.3, abs=0.01)                # 衰减到 0.6·τ²/(τ² + σ²) = 0.3
    assert r["C"] == pytest.approx(0.6 * 0.04, abs=1e-3)
    assert I.frisch_bounds([0, 0, 0], [1, 2, 3], 0.0)["lo"] is None


def test_fieller_set_types():
    # 分母远离 0：有界，且 ≈ C/D ± z·se
    r = I.fieller_set(1.0, 2.0, 0.01, 0.0001, 0.0)
    assert r["type"] == "bounded" and r["lo"] < 0.5 < r["hi"]
    assert (r["hi"] - r["lo"]) / 2 == pytest.approx(1.96 * 0.1 / 2, rel=0.02)
    # 分母不显著、分子显著：两段射线之并（中间排除 0 附近）
    r = I.fieller_set(1.0, 0.1, 0.01, 0.04, 0.0)
    assert r["type"] == "union" and r["lo"] < r["hi"]
    # 分子分母都不显著：整条实轴
    assert I.fieller_set(0.1, 0.1, 0.04, 0.04, 0.0)["type"] == "whole"


def test_total_error_unbiased_equals_f112_tot_when_mu2_nonneg():
    rng = np.random.default_rng(2)
    d = rng.choice([-1, -0.2, 0, 0.2, 0.4], 50) + 0.3
    hn = rng.uniform(0, 0.06, 50)
    ev1 = 0.017
    tot = ev1 + max(F.squared_mean_unbiased(d), 0) + F.single_shot_item_var(d, ev1, hn)
    assert F.squared_mean_unbiased(d) > 0
    assert I.total_error_unbiased(d, hn) == pytest.approx(tot)


def test_fidelity_noise_modes():
    n, ss, df = np.array([1, 2, 4.]), np.array([0, 0.5, 1.5]), np.array([0, 1, 3.])
    noise, keep = I.fidelity_noise(n, ss, df, "pooled")
    assert noise == pytest.approx(np.array([0.5, 0.25, 0.125]))           # s²_pool = 2/4
    noise, keep = I.fidelity_noise(n, ss, df, "unpooled")
    assert keep.tolist() == [False, True, True]
    assert noise[1:] == pytest.approx([0.25, 0.125])
    with pytest.raises(ValueError):
        I.fidelity_noise(n, ss, df, "x")


# ---------------------------------------------------------------- 仿真器：已知真值恢复（命题 1）
def _mc(sim, nrep, keys, seed=0):
    T = I.true_moments(sim, np.random.default_rng(999), n_tasks=30_000)
    E = [I.estimate(I.simulate(sim, np.random.default_rng(seed + r))) for r in range(nrep)]
    return T, {k: np.array([e[k] for e in E]) for k in keys}


def test_estimators_unbiased_under_model():
    keys = ["Jev1", "Jmu2", "Jeps", "etaJ", "Jxi", "tot", "s2epsR", "etaR", "xi_jo"]
    T, V = _mc(I.FourLayerSim(n_tasks=120), 120, keys)
    for k in keys:
        se = V[k].std() / math.sqrt(V[k].size)
        assert abs(V[k].mean() - T[k]) < 4 * se + 3e-4, k            # 偏差在 4 个 MC 标准误内（+ 真值的 MC 误差）


def test_xi_judge_only_matches_f112_xi():
    d = I.simulate(I.FourLayerSim(n_tasks=60), np.random.default_rng(3))
    e = I.estimate(d)
    n = d["y"].shape[0]
    assert e["xi_jo"] == pytest.approx(e["Jxi"], rel=3 / n + 1e-9, abs=2e-4)   # 只差 ddof 因子


def test_calibration_close_to_f112_gold():
    T = I.true_moments(I.FourLayerSim(), np.random.default_rng(0), n_tasks=30_000)
    # F1.1.2 gold（×10⁻²）：ev1 1.60、ε 2.15、η 1.37、ξ 0.79、份额 0.64；人类 q̂ = 1 占 75%
    assert 1.4 < T["Jev1"] * 100 < 2.0 and 1.7 < T["Jeps"] * 100 < 2.4
    assert 1.1 < T["etaJ"] * 100 < 1.6 and 0.55 < T["Jxi"] * 100 < 1.0
    assert 0.70 < T["_desc"]["P(q̂=1)"] < 0.80


def test_fixed_ev1_bootstrap_has_zero_width():
    d = I.simulate(I.FourLayerSim(n_tasks=40), np.random.default_rng(4))
    bs = I.cluster_bootstrap(d, 30, np.random.default_rng(5))
    assert np.ptp(bs["Jev1_fix"]) == 0.0 and np.ptp(bs["Jev1"]) > 0
    # 两口径的 Jeps 只差 ev1 的平移
    assert bs["Jeps_fix"] - bs["Jeps"] == pytest.approx(bs["Jev1"] - bs["Jev1_fix"])


def test_nonrandom_repeat_subset_biases_ev1_not_eta():
    keys = ["Jev1", "etaJ", "tot"]
    T, V = _mc(replace(I.FourLayerSim(n_tasks=120), rep_select=3.0), 40, keys)
    assert V["Jev1"].mean() > 1.5 * T["Jev1"]                         # 借来的手抖偏大
    assert V["etaJ"].mean() == pytest.approx(T["etaJ"], abs=1.5e-3)    # η 与 tot 不受影响
    assert V["tot"].mean() == pytest.approx(T["tot"], abs=1.5e-3)


def test_within_pool_correlation_biases_eta_and_cross_pool_fixes_it():
    sim = replace(I.FourLayerSim(n_tasks=120), pool1_icc_sd=0.5, m2=4)
    T, V = _mc(sim, 40, ["etaJ", "eta_x", "rho1"])
    assert V["etaJ"].mean() - T["etaJ"] > 1e-3                        # 组内共同读偏冒充共享偏
    assert V["rho1"].mean() > 1e-3                                    # 第二组人复核能看见
    assert V["eta_x"].mean() == pytest.approx(T["etaJ"], abs=1e-3)    # 跨组乘积不需要扣二项噪声


def test_leniency_heterogeneity_does_not_bias_eta():
    """更正 F1.1.2 第 4 节：标注员宽严异质（随机抽人）时 q̂(1−q̂)/(m−1) 相对 q 无偏，σ²_η、rho1 都不偏。"""
    sim = replace(I.FourLayerSim(n_tasks=120), leniency_sd=0.6, m2=4)
    T, V = _mc(sim, 40, ["etaJ", "rho1"])
    assert V["etaJ"].mean() == pytest.approx(T["etaJ"], abs=1e-3)
    assert V["rho1"].mean() == pytest.approx(0.0, abs=1e-3)


def test_one_factor_on_simulated_loadings():
    sim = replace(I.FourLayerSim(), lam_spread=0.5)
    L = I._latent(sim, 20_000, np.random.default_rng(6))
    d = L["p"] - L["q"][:, None]
    C = np.cov(d.T)
    T = I.true_moments(sim, np.random.default_rng(6), n_tasks=20_000)
    own = I.one_factor_shared(C)
    assert own[-1] > 1.8 * own[0]                                     # 载荷大的 judge 共享偏大
    assert np.mean(own) == pytest.approx(T["etaJ"], rel=0.1)


# ---------------------------------------------------------------- 命题 2：judge-only 反例
def test_eta_on_reference_path_closed_form():
    rng = np.random.default_rng(11)
    P = np.clip(rng.uniform(0, 1, (500, 1)) + rng.normal(0, 0.1, (500, 4)), 0, 1)
    q0 = rng.uniform(0, 1, 500)
    for w in (0.0, 0.3, 1.0):
        qw = (1 - w) * q0 + w * P.mean(1)
        assert I.eta_on_reference_path(P, q0, w) == pytest.approx(I.eta_estimand(P, qw), abs=1e-12)
    for w in (-0.4, -1.0):                                            # w < 0 分支：q_w = (1−|w|)q₀ + |w|·E q₀
        qw = (1 + w) * q0 - w * q0.mean()
        assert I.eta_on_reference_path(P, q0, w) == pytest.approx(I.eta_estimand(P, qw), abs=1e-12)
    ws = np.array([-1.0, 0.0, 0.5])
    assert I.eta_on_reference_path(P, q0, ws).shape == (3,)
    # 手算：J = 2，P = [[1, 0], [0, 1]]，q0 = [0.5, 0.5]：p̄ = 0.5 → B = 0；p − p̄ = ±0.5，Var = 0.25 → A = −0.25
    assert I.eta_on_reference_path([[1, 0], [0, 1]], [0.5, 0.5], 0.0) == pytest.approx(-0.25)


def test_counterexample_in_model_w_minus_one():
    """命题 2 主反例（模型内，F3.4 评审 m1）：w = −1 时参照 q′ = E q 为常数，judge 数据逐位相同，σ²_η 变大且 > 0。"""
    base = I.FourLayerSim(n_tasks=60)
    d0 = I.simulate(base, np.random.default_rng(7))
    d1 = I.simulate(replace(base, shift=-1.0), np.random.default_rng(7))
    assert np.array_equal(d0["y"], d1["y"]) and np.array_equal(d0["phat"], d1["phat"])
    t0 = I.true_moments(base, np.random.default_rng(8), 20_000)
    t1 = I.true_moments(replace(base, shift=-1.0), np.random.default_rng(8), 20_000)
    assert t1["etaJ"] > 3 * t0["etaJ"] > 0                            # 两者都 ≥ 0：仍是四层模型的成员
    assert t1["Jxi"] == pytest.approx(t0["Jxi"], rel=1e-9)
    L = I._latent(base, 20_000, np.random.default_rng(8))
    assert I.eta_on_reference_path(L["p"], L["q"], -1.0) == pytest.approx(t1["etaJ"], rel=1e-4)
    assert I.eta_on_reference_path(L["p"], L["q"], 0.0) == pytest.approx(t0["etaJ"], rel=1e-9)


def test_counterexample_judge_data_identical_eta_differs():
    """w = 1 版（补充演示）：σ²_η 变负，已跑出四层模型（σ²_η ≥ 0），只说明估计对象依赖参照。"""
    base = I.FourLayerSim(n_tasks=60)
    d0 = I.simulate(base, np.random.default_rng(7))
    d1 = I.simulate(replace(base, shift=1.0), np.random.default_rng(7))
    assert np.array_equal(d0["y"], d1["y"]) and np.array_equal(d0["phat"], d1["phat"])
    t0 = I.true_moments(base, np.random.default_rng(8), 20_000)
    t1 = I.true_moments(replace(base, shift=1.0), np.random.default_rng(8), 20_000)
    assert t0["etaJ"] > 0.01 and t1["etaJ"] < 0                       # w = 1：真 σ²_η = −σ²_ξ/J（judge 被当成参照）
    assert t1["etaJ"] == pytest.approx(-t0["Jxi"] / base.n_judges, rel=0.05)
    assert t1["Jxi"] == pytest.approx(t0["Jxi"], rel=1e-9)            # ξ 恒等不变（judge-only 可识别）
    assert t1["Jev1"] == pytest.approx(t0["Jev1"])                    # 手抖不变
    e0, e1 = I.estimate(d0), I.estimate(d1)
    assert e0["xi_jo"] == pytest.approx(e1["xi_jo"])                  # judge-only 量逐位相同
    assert e1["etaJ"] < e0["etaJ"]                                    # 有人类参照才分得开


# ---------------------------------------------------------------- 命题 3：保真 β
def test_pooled_noise_overdeducts_when_dispersion_depends_on_nu():
    rng = np.random.default_rng(9)
    D_p, D_u = [], []
    for _ in range(150):
        u = I.simulate_fidelity(0.02, 0.5, rng, persist=(0.6, 0.2))
        tau2 = float(np.var(u["dh_true"], ddof=1))
        D_p.append(I.fidelity_estimate(u, mode="pooled")["denom"] - tau2)
        u2 = {k: v for k, v in u.items()}
        e = I.fidelity_estimate(u2, mode="unpooled")
        keep = u["n"] >= 2
        D_u.append(e["denom"] - float(np.var(u["dh_true"][keep], ddof=1)))
    assert np.mean(D_p) < -0.02                                       # 合并口径多扣（94 M1 的负分母）
    assert abs(np.mean(D_u)) < 0.006                                  # 不合并口径无偏


def test_xpool_stats_identity_and_edges():
    """rho1 ≡ eta1 − etax（代数恒等，去均值口径带来 O(1/n) 差）；两组人换参照时 σ²_η 跟着变。"""
    rng = np.random.default_rng(12)
    n, J, m = 400, 6, 5
    q = rng.beta(0.6, 0.2, n)
    eta = rng.normal(0, 0.12, n)
    p = np.clip(q[:, None] + eta[:, None] + rng.normal(0, 0.08, (n, J)), 0, 1)
    Y = (rng.random((n, J)) < p).astype(float)
    q1 = rng.binomial(m, q) / m
    q2 = rng.binomial(m, q) / m
    mm = np.full(n, float(m))
    r = I.xpool_stats(Y, q1, mm, q2, mm)
    assert r["rho1"] == pytest.approx(r["eta1_minus_etax"], abs=3e-3)
    assert r["eta1"] == pytest.approx(0.12 ** 2, abs=0.01)             # 两组人同总体 → 都估同一个 σ²_η
    assert r["etax"] == pytest.approx(r["eta1"], abs=0.01)
    assert r["n"] == n
    # 第二组人的倾向被"压缩"（q₂ = 0.8q：与题相关的差别，不是均匀平移）：以第二组为参照时 σ²_η 不同
    # → σ²_η 依赖参照人群（F3.4 评审 B1(a)/m8：进 η̂ 的是压缩，均匀平移见 test_xpool_stats_shift_invariant_and_decomp）
    q2b = rng.binomial(m, q * 0.8) / m
    rb = I.xpool_stats(Y, q1, mm, q2b, mm)
    assert abs(rb["eta2"] - rb["eta1"]) > 0.005
    # 版本内去均值：单一版本标签时与不传 version 等价
    rv = I.xpool_stats(Y, q1, mm, q2, mm, version=np.full(n, "gold"))
    assert rv["eta1"] == pytest.approx(r["eta1"]) and rv["rho1"] == pytest.approx(r["rho1"])
    assert math.isnan(I.xpool_stats(Y[:2], q1[:2], mm[:2], q2[:2], mm[:2])["eta1"])


def test_pooled_assumption_gap_hand_and_edges():
    # 构造：n_u = 1 的单元 δ̂_H 方差 = τ² + σ²_d(1)；n_u = 2 的单元 ss/df 给出 σ²_d(2)
    dh = np.array([0.0, 0.4, -0.4, 0.0, 0.1, -0.1, 0.0, 0.2])
    n = np.array([1, 1, 1, 1, 2, 2, 2, 2.])
    ss = np.array([0, 0, 0, 0, 0.02, 0.02, 0.02, 0.02])
    df = np.array([0, 0, 0, 0, 1, 1, 1, 1.])
    r = I.pooled_assumption_gap(dh, n, ss, df)
    assert r["n_one"] == 4 and r["n_two"] == 4
    assert r["s2pool_n2"] == pytest.approx(0.02)                        # Σss/Σdf = 0.08/4
    tau2 = np.var(dh[n >= 2], ddof=1) - 0.02 / 2                        # mean(ss/(df·n)) = 0.01
    assert r["tau2_n2"] == pytest.approx(tau2)
    assert r["s2d_n1"] == pytest.approx(np.var(dh[n == 1], ddof=1) - tau2)
    assert r["gap"] == pytest.approx(0.02 - r["s2d_n1"])
    assert r["mean_gap"] == pytest.approx(dh[n == 1].mean() - dh[n >= 2].mean())
    # 同一个 σ²_d 时 gap ≈ 0（仿真，n_u = 1 与 2 的持续性参数 a 相同）
    rng = np.random.default_rng(13)
    g = [I.pooled_assumption_gap(u["dh"], u["n"], u["ss"], u["df"])["gap"]
         for u in (I.simulate_fidelity(0.02, 0.5, rng, persist=(0.3, 0.3)) for _ in range(200))]
    assert abs(np.mean(g)) < 0.02
    # 持续性参数不同（σ²_d 随 n_u 变的一种生成机制；不是对 94 M1 的机制解释）→ gap 显著为正
    g2 = [I.pooled_assumption_gap(u["dh"], u["n"], u["ss"], u["df"])["gap"]
          for u in (I.simulate_fidelity(0.02, 0.5, rng, persist=(0.6, 0.18)) for _ in range(200))]
    assert np.mean(g2) > 0.04
    assert math.isnan(I.pooled_assumption_gap([0.1, 0.2], [2, 2], [0.0, 0.0], [1, 1])["gap"])


def test_beta_recovered_when_identified():
    rng = np.random.default_rng(10)
    b = [I.fidelity_estimate(I.simulate_fidelity(0.04, 0.5, rng, nu=(0, 300, 0, 0, 300)))["beta"] for _ in range(60)]
    assert np.median([x for x in b if x is not None]) == pytest.approx(0.5, abs=0.08)


# ---------------------------------------------------------------- 2026-10-14 F3.4 评审修正：新函数与单测缺口（m8）
# 撰写者：develop agent（F3.4 评审修正）　时间：2026-10-14 20:50
def test_xpool_stats_s2rho_and_cov_hand():
    # q1 = [0,1,0,1]、q2 = [0,1,1,0]、m = 2 → h = 0；Var = 1/3（ddof=1），Cov(q1, q2) = 0
    Y = np.array([[1, 0], [0, 1], [1, 1], [0, 0]], float)
    q1, q2, m = np.array([0, 1, 0, 1.]), np.array([0, 1, 1, 0.]), np.full(4, 2.)
    r = I.xpool_stats(Y, q1, m, q2, m)
    assert r["s2rho1"] == pytest.approx(1 / 3) and r["s2rho2"] == pytest.approx(1 / 3)
    # ȳ = [.5, .5, 1, 0] 去均值 [0, 0, .5, −.5]：Cov(ȳ, q1) = −0.5/3，Cov(ȳ, q2) = +0.5/3
    assert r["cov1"] == pytest.approx(-1 / 6) and r["cov2"] == pytest.approx(1 / 6)
    assert r["dcov12"] == pytest.approx(-1 / 3) and r["vq1"] == pytest.approx(1 / 3) and r["dvq21"] == pytest.approx(0)


def test_xpool_stats_shift_invariant_and_decomp():
    """B1(a)：两组人整体松紧差（均匀平移）不进 η̂；η̂₂ − η̂₁ ≈ ΔVar + 2(cov1 − cov2)。"""
    rng = np.random.default_rng(21)
    n, J, m = 40_000, 6, 5
    q = rng.uniform(0.25, 0.85, n)
    eta = rng.normal(0, 0.1, n)
    p = np.clip(q[:, None] + eta[:, None] + rng.normal(0, 0.06, (n, J)), 0, 1)
    Y = (rng.random((n, J)) < p).astype(float)
    mm = np.full(n, float(m))
    q1 = rng.binomial(m, q) / m
    q2 = rng.binomial(m, q - 0.08) / m                              # 第二组整体更严 8 pp，与题无关
    r = I.xpool_stats(Y, q1, mm, q2, mm)
    assert r["eta2_minus_eta1"] == pytest.approx(0.0, abs=2e-3)
    assert r["eta2_minus_eta1"] == pytest.approx(r["dvq21"] + 2 * r["dcov12"], abs=1e-3)
    q3 = rng.binomial(m, 0.3 + 0.5 * q) / m                         # 压缩：与题相关，会进 η̂
    r3 = I.xpool_stats(Y, q1, mm, q3, mm)
    assert r3["eta2_minus_eta1"] > 0.004
    assert r3["eta2_minus_eta1"] == pytest.approx(r3["dvq21"] + 2 * r3["dcov12"], abs=1e-3)


def test_fieller_union_endpoints_closed_form():
    # a < 0 的闭式：端点是 (C − βD)² − z²(var_c − 2β cov + β² var_d) = 0 的两根，中间被排除、外侧 ≤ 0
    C, D, vc, vd, cv = 1.0, 0.1, 0.01, 0.04, 0.002
    z = 1.959964
    r = I.fieller_set(C, D, vc, vd, cv)
    g = lambda b: (C - b * D) ** 2 - z * z * (vc - 2 * b * cv + b * b * vd)
    assert r["type"] == "union"
    assert g(r["lo"]) == pytest.approx(0, abs=1e-9) and g(r["hi"]) == pytest.approx(0, abs=1e-9)
    assert g((r["lo"] + r["hi"]) / 2) > 0                            # 中间排除
    assert g(r["lo"] - 1) <= 0 and g(r["hi"] + 1) <= 0                # 两段射线在集内


def test_fieller_sign_intersect():
    u = {"type": "union", "lo": -0.44, "hi": 1.12}
    assert I.fieller_sign_intersect(u, 0.0086, 0.048) == {"sign": 1, "pieces": [(1.12, None)]}
    assert I.fieller_sign_intersect(u, -0.05, -0.01) == {"sign": -1, "pieces": [(None, -0.44)]}
    assert I.fieller_sign_intersect(u, -0.01, 0.04)["pieces"] == [(None, -0.44), (1.12, None)]
    b = {"type": "bounded", "lo": -0.2, "hi": 0.8}
    assert I.fieller_sign_intersect(b, 0.01, 0.02)["pieces"] == [(0.0, 0.8)]
    w = {"type": "whole", "lo": None, "hi": None}
    assert I.fieller_sign_intersect(w, 0.01, 0.02)["pieces"] == [(0.0, None)]
    u2 = {"type": "union", "lo": -1.64, "hi": -0.09}                  # 负支整段 < 0 被丢、正支截到 0
    assert I.fieller_sign_intersect(u2, 0.001, 0.04)["pieces"] == [(0.0, None)]


def test_frisch_bounds_negative_C():
    dh = np.array([-0.2, 0.0, 0.1, 0.3])
    r = I.frisch_bounds(-0.5 * dh, dh, 0.0)
    assert r["C"] < 0
    assert r["lo"] == pytest.approx(-0.5) and r["hi"] == pytest.approx(-0.5)
    rng = np.random.default_rng(3)
    t = rng.normal(0, 0.2, 50_000)
    r = I.frisch_bounds(-0.6 * t + rng.normal(0, 0.1, t.size), t + rng.normal(0, 0.2, t.size), 0.0)
    assert r["lo"] < -0.6 < r["hi"] < 0                              # C < 0 分支：[V_J*/C, C/V_H]


def test_one_factor_shared_skips_nonpositive_and_all_nan():
    C = np.array([[np.nan, 0.02, 0.03], [0.02, np.nan, -0.01], [0.03, -0.01, np.nan]])
    out = I.one_factor_shared(C)
    assert math.isnan(out[0])                                         # j = 0 唯一的三元组分母 C_12 ≤ 0 → 跳过
    assert out[1] == pytest.approx(0.02 * -0.01 / 0.03) and out[2] == pytest.approx(0.03 * -0.01 / 0.02)
    assert np.all(np.isnan(I.one_factor_shared(np.full((3, 3), -0.01))))


def test_simulate_fidelity_construction_identity_and_tau_scale():
    rng = np.random.default_rng(31)
    u = I.simulate_fidelity(0.02, 0.5, rng, nu=(0, 0, 0, 0, 4000), persist=(0.0, 0.3))
    assert np.mean(u["dh"] - u["dh_true"]) == pytest.approx(0, abs=0.004)   # E[y(Mk) − y(gold)] = δ_H(u)
    assert np.corrcoef(u["dh"], u["dh_true"])[0, 1] > 0.5
    v = I.simulate_fidelity(0.02, 0.5, rng, tau_scale=(0.0, 1.0))
    one = v["n"] == 1
    assert np.var(v["dh_true"][one]) < 1e-3 < np.var(v["dh_true"][~one])     # 1 人单元“本来就不动”


def test_fidelity_estimate_frisch_all_units():
    rng = np.random.default_rng(32)
    u = I.simulate_fidelity(0.02, 0.5, rng)
    e = I.fidelity_estimate(u, mode="unpooled")
    fa = I.frisch_bounds(u["dj"], u["dh"], u["nj"])
    assert e["lo_all"] == pytest.approx(fa["lo"]) and e["hi_all"] == pytest.approx(fa["hi"])
    assert e["cov_all"] == pytest.approx(fa["C"]) and e["n"] == int((u["n"] >= 2).sum())
    assert I.fidelity_estimate(u, mode="pooled")["lo_all"] == pytest.approx(fa["lo"])   # 与噪声口径无关


def test_null_percentile_hand():
    r = I.null_percentile(2.5, np.arange(100.0))
    assert r["pct"] == pytest.approx(0.03) and r["p_emp"] == pytest.approx(0.06) and r["n"] == 100
    assert r["z"] == pytest.approx((2.5 - 49.5) / np.std(np.arange(100.0), ddof=1))
    assert r["p_norm"] == pytest.approx(math.erfc(abs(r["z"]) / math.sqrt(2)))
    assert math.isnan(I.null_percentile(0.0, [1.0, np.nan])["z"])


def test_pooled_coverage_hand():
    r = I.pooled_coverage([0.93, 0.94], [200, 200])
    assert r["cover"] == pytest.approx(0.935) and r["n"] == 400
    assert r["se"] == pytest.approx(math.sqrt(0.95 * 0.05 / 400))
    assert r["z"] == pytest.approx((0.935 - 0.95) / r["se"])


def test_eta_batch_centered_removes_additive_batch_offset():
    rng = np.random.default_rng(33)
    n, J = 300, 4
    item = np.repeat(np.arange(n), J)
    judge = np.tile(np.arange(J), n)
    d = rng.normal(0, 0.2, n * J) + np.repeat(rng.normal(0, 0.1, n), J)
    hn = np.full(n * J, 0.01)
    batch = np.repeat(rng.integers(0, 3, n), J)
    d_off = d + np.array([0.0, 0.3, -0.2])[batch]                    # 批次整组偏离：同批次所有题、所有 judge 相同
    assert I.eta_batch_centered(d_off, item, judge, batch, hn) == pytest.approx(
        I.eta_batch_centered(d, item, judge, batch, hn), abs=1e-12)
    assert F.shared_item_var(d_off, item, judge, hn)["sigma2_eta"] > F.shared_item_var(d, item, judge, hn)["sigma2_eta"]
    one = np.zeros(n * J, int)                                       # 只有一个批次时 = shared_item_var
    assert I.eta_batch_centered(d, item, judge, one, hn) == pytest.approx(F.shared_item_var(d, item, judge, hn)["sigma2_eta"])


def test_copy_vs_retest_hand():
    r = I.copy_vs_retest([1, 1, 2, 3], [1, 0, 1, 1], [0.9, np.nan, 0.8, 1.0])
    assert r["p_same_n1"] == pytest.approx(0.5) and r["base_n1"] == pytest.approx(0.9)
    assert r["excess_n1"] == pytest.approx(-0.4) and r["n_n1"] == 2
    assert r["p_same_n2"] == pytest.approx(1.0) and r["base_n2"] == pytest.approx(0.9) and r["n_n2"] == 2


# ---------------------------------------------------------------- F3.5：跨条件共享偏（develop agent（F3.5 判定提示稳健性分析），2026-10-16 14:10）
def test_cross_condition_eta_hand():
    # 2 项 × 2 judge。D1 = [[1, 0], [0, 1]]：列均值 [0.5, 0.5] → D̃1 = [[.5, −.5], [−.5, .5]]
    # D2 = [[1, 1], [0, 0]]：列均值 [.5, .5] → D̃2 = [[.5, .5], [−.5, −.5]]
    # 项 1：(ΣA)(ΣB) − ΣA∘B = 0·1 − (.25 − .25) = 0；项 2：0·(−1) − (.25 − .25) = 0 → 交叉项 0；扣 h̄ = 0.1 → −0.1
    D1 = np.array([[1.0, 0.0], [0.0, 1.0]])
    D2 = np.array([[1.0, 1.0], [0.0, 0.0]])
    assert I.cross_condition_eta(D1, D2, [0.1, 0.1]) == pytest.approx(-0.1)
    # D2 = D1 + 常数列偏移（judge 松紧变了）：去均值后不变
    assert I.cross_condition_eta(D1, D2 + np.array([0.3, -0.2]), [0.0, 0.0]) == pytest.approx(
        I.cross_condition_eta(D1, D2, [0.0, 0.0]))


def test_cross_condition_eta_equals_shared_item_var_when_same():
    rng = np.random.default_rng(3)
    n, J = 40, 4
    D = rng.normal(size=(n, J)) + rng.normal(size=(n, 1))
    hn = rng.uniform(0, 0.05, n)
    it, jd = np.repeat(np.arange(n), J), np.tile(np.arange(J), n)
    e = F.shared_item_var(D.ravel(), it, jd, np.repeat(hn, J))["sigma2_eta"]
    assert I.cross_condition_eta(D, D, hn) == pytest.approx(e, abs=1e-12)


def test_eta_cross_corr_hand_and_edges():
    assert I.eta_cross_corr(0.02, 0.04, 0.01) == pytest.approx(1.0)      # 0.02 / √(0.04·0.01) = 0.02 / 0.02
    assert I.eta_cross_corr(0.01, 0.04, 0.04) == pytest.approx(0.25)
    assert math.isnan(I.eta_cross_corr(0.01, 0.0, 0.04))
    assert math.isnan(I.eta_cross_corr(0.01, -0.01, 0.04))
    assert math.isnan(I.eta_cross_corr(float("nan"), 0.04, 0.04))
