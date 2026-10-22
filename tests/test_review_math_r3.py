"""数学家第三轮复审复算 R14（v0.7 复审 TB1 / TM1 / TM2 / t3）新增函数的手算单测。

撰写者：develop agent（数学家第三轮复审复算）　时间：2026-10-20 13:15
覆盖：identifiability.logit_slope_response / posterior_nodes / slope_agreement / calibrate_logit_slopes /
calibrated_majority_agreement / majority_limit_agreement / reducible_elimination / calibrated_pair_moments /
calibrated_coerror_null / calibrated_floor_decomposition_null。
工单要求的四类检查：真多数面板 → 可消比例定义退化；N1 下闭式；N3 在单 judge 层精确复现实测一致率；仿真下比值 ≈ 1。
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import binom

from lib import formulas as F
from lib import identifiability as I

A0, B0 = .8, .15


def _km(n=6):
    k = np.array([5, 0, 4, 1, 3, 2])[:n].astype(float)
    return k, np.full(k.size, 5.)


# ---------------------------------------------------------------- 响应曲线与单 judge 一致率
def test_logit_slope_response_limits():
    q = np.array([.1, .3, .5, .8])
    assert I.logit_slope_response(q, 1.0) == pytest.approx(q)                 # a = 1：N1
    assert I.logit_slope_response(q, 1e4) == pytest.approx([0, 0, .5, 1], abs=1e-9)   # a → ∞：真多数
    assert I.logit_slope_response(q, 1e-6) == pytest.approx(.5, abs=1e-5)    # a → 0：½
    # 手算：a = 2、q = .8 → expit(2 ln 4) = 16/17
    assert I.logit_slope_response(.8, 2.0) == pytest.approx(16 / 17)


def test_slope_agreement_a1_equals_n1():
    k, m = _km()
    pm = I.posterior_ref_moments(k, m, A0, B0)
    assert I.slope_agreement(k, m, A0, B0, 1.0, n_nodes=4000) == pytest.approx(1 - pm["u1"], abs=2e-4)
    assert I.slope_agreement(k, m, A0, B0, 1.0) == pytest.approx(I.sigma0_majority_agreement(k, m, A0, B0, 1), abs=1e-3)
    # a → ∞：一致率 → 1 − mis
    assert I.slope_agreement(k, m, A0, B0, 1e4) == pytest.approx(I.majority_limit_agreement(k, m, A0, B0), abs=2e-3)


def test_calibrate_reproduces_observed_agreement_exactly():
    rng = np.random.default_rng(3)
    n, J = 600, 3
    m = np.full(n, 5.)
    q = rng.beta(A0, B0, n)
    k = rng.binomial(5, q).astype(float)
    k[2 * k == m] = 5
    item, judge = np.repeat(np.arange(n), J), np.tile(np.arange(J), n)
    target_a = np.array([.8, 1.5, 3.0])
    y = (rng.random((n, J)) < I.logit_slope_response(q[:, None], target_a[None, :])).astype(float).ravel()
    agree = F.majority_agreement(y, np.repeat(k / m, J))
    cal = I.calibrate_logit_slopes(np.repeat(k, J), np.repeat(m, J), judge, agree, A0, B0)
    assert cal["fitted"] == pytest.approx(cal["target"], abs=1e-9)            # 单 judge 层精确复现
    assert cal["n_uncal"] == 0
    assert cal["a"][0] < cal["a"][1] < cal["a"][2]                            # 斜率次序可恢复
    com = I.calibrate_logit_slopes(np.repeat(k, J), np.repeat(m, J), judge, agree, A0, B0, common=True)
    assert np.ptp(com["a"]) == 0 and com["fitted"][0] == pytest.approx(agree.mean(), abs=1e-9)
    # 比真多数判定者还准：不可校准，取上端点
    bad = I.calibrate_logit_slopes(k, m, np.zeros(n), np.ones(n), A0, B0)
    assert bad["n_uncal"] == 1 and bad["a"][0] == pytest.approx(200.0)


# ---------------------------------------------------------------- 多数票
def test_calibrated_majority_agreement_n1_and_point_posterior():
    k, m = _km()
    n1 = I.sigma0_majority_agreement(k, m, A0, B0, 9)
    assert I.calibrated_majority_agreement(k, m, A0, B0, np.ones(9), n_nodes=4000) == pytest.approx(n1, abs=1e-3)
    assert I.calibrated_majority_agreement(k, m, A0, B0, [1.7]) == pytest.approx(I.slope_agreement(k, m, A0, B0, 1.7))
    # 后验退化为点 q0 = .7、a = 2：g = 49/58，K = 3 多数 = 1 的概率 = Bin(3, g) ≥ 2
    g = 49 / 58
    A = I.calibrated_majority_agreement(np.array([5.]), np.array([5.]), 7e6, 3e6, np.full(3, 2.0))
    assert A == pytest.approx(binom.sf(1, 3, g), abs=1e-4)
    with pytest.raises(ValueError):
        I.calibrated_majority_agreement(k, m, A0, B0, np.ones(4))


def test_majority_limit_and_large_K():
    k, m = _km()
    lim = I.majority_limit_agreement(k, m, A0, B0)
    assert lim == pytest.approx(1 - I.majority_mismatch_prob(k, m, A0, B0))
    a101 = I.calibrated_majority_agreement(k, m, A0, B0, np.full(101, 1.3), n_nodes=2000)
    assert a101.mean() == pytest.approx(lim.mean(), abs=5e-3)                # K → ∞ 逼近 A∞


def test_reducible_elimination_identity_and_degenerate():
    r = I.reducible_elimination(.08, .05, .03)
    assert r["elim"] == pytest.approx(3 / 8) and r["share"] == pytest.approx(5 / 8) and r["red_elim"] == pytest.approx(.6)
    assert r["elim"] == pytest.approx(r["red_elim"] * r["share"])
    t = I.reducible_elimination(.04, .04, .04)                                # 真多数判定者面板：D1 = D9 = D∞
    assert t["elim"] == 0 and t["share"] == 0 and np.isnan(t["red_elim"])
    # N1 闭式：D1 = mean u1，D9 = 1 − mean BetaBin 上尾一致率，D∞ = mean mis
    k, m = _km()
    d1 = 1 - I.sigma0_majority_agreement(k, m, A0, B0, 1).mean()
    d9 = 1 - I.sigma0_majority_agreement(k, m, A0, B0, 9).mean()
    di = I.majority_mismatch_prob(k, m, A0, B0).mean()
    assert d1 == pytest.approx(I.posterior_ref_moments(k, m, A0, B0)["u1"].mean())
    rr = I.reducible_elimination(d1, d9, di)
    assert 0 < rr["red_elim"] < 1 and rr["elim"] < rr["red_elim"]


# ---------------------------------------------------------------- 同错零点与地板分解
def _rows(k, m, J, miss_rng=None, miss=0.0):
    n = k.size
    item, judge = np.repeat(np.arange(n), J), np.tile(np.arange(J), n)
    pres = np.ones(n * J, bool) if miss_rng is None else miss_rng.random(n * J) > miss
    return np.repeat(k, J)[pres], np.repeat(m, J)[pres], item[pres], judge[pres], pres


def test_calibrated_coerror_null_a1_equals_n1():
    k, m = _km()
    kk, mm, item, judge, _ = _rows(k, m, 4)
    nul = I.calibrated_coerror_null(kk, mm, item, judge, A0, B0, np.ones(4), n_nodes=4000)
    pm = I.posterior_ref_moments(k, m, A0, B0)
    assert nul["null"] == pytest.approx(pm["u2"].mean(), abs=2e-4) and nul["n_items"] == 6
    pmm = I.calibrated_pair_moments(k, m, A0, B0, [1.0, 1.0], n_nodes=4000)
    assert pmm["M"][pmm["inv"], 0, 1] == pytest.approx(pm["u2"], abs=2e-4)


def test_calibrated_floor_null_a1_equals_r12_and_identity():
    k, m = _km()
    kk, mm, item, judge, _ = _rows(k, m, 5)
    z = I.calibrated_floor_decomposition_null(kk, mm, item, judge, A0, B0, np.ones(5), n_nodes=4000)
    r = I.floor_decomposition_null(k, m, A0, B0)
    for x in ("floor0", "cross0", "cov0", "eta0"):
        assert z[x] == pytest.approx(r[x], abs=3e-4)
    assert z["eta0"] == pytest.approx(z["floor0"] + z["cross0"] + z["cov0"])


def _sim_n3(rng, n, a_vec, miss=.1):
    """N3 面板（给定 q 条件独立、p_j = g_{a_j}(q)）的仿真数据：k ~ Bin(5, q)（平票重抽），y ~ Bern(g)。"""
    J = len(a_vec)
    q = rng.beta(A0, B0, n)
    k = rng.binomial(5, q).astype(float)
    while (t := 2 * k == 5).any():
        k[t] = rng.binomial(5, q[t])
    m = np.full(n, 5.)
    item, judge = np.repeat(np.arange(n), J), np.tile(np.arange(J), n)
    y = (rng.random((n, J)) < I.logit_slope_response(q[:, None], np.asarray(a_vec)[None, :])).astype(float).ravel()
    pres = rng.random(n * J) > miss
    return k, m, y, item, judge, pres


def test_simulation_ratio_one_under_n3():
    """仿真：数据按 N3 生成时，校准后的同错比值与 σ̂²_η / 零点之差、9 票一致率之差都 ≈ 0（零点无偏）。"""
    rng = np.random.default_rng(11)
    a_true = np.linspace(.9, 2.5, 5)
    rat, de, dagr = [], [], []
    for _ in range(12):
        k, m, y, item, judge, pres = _sim_n3(rng, 1500, a_true)
        kk, mm = np.repeat(k, 5)[pres], np.repeat(m, 5)[pres]
        it, jd, yy = item[pres], judge[pres], y[pres]
        q = kk / mm
        al, be = F.beta_binomial_fit(k.astype(int), m.astype(int))
        agree = F.majority_agreement(yy, q)
        cal = I.calibrate_logit_slopes(kk, mm, jd, agree, al, be)
        err = 1 - agree
        un = I.unanimous_mask(kk, mm)
        co = I.sigma0_coerror_null(err[un], it[un], jd[un], 0, 0)["coerr"]
        nul = I.calibrated_coerror_null(kk[un], mm[un], it[un], jd[un], al, be, cal["a"])["null"]
        rat.append(co / nul)
        dec = I.eta_floor_decomposition(yy, q, it, jd, q * (1 - q) / (mm - 1))
        z = I.calibrated_floor_decomposition_null(kk, mm, it, jd, al, be, cal["a"])
        de.append(dec["eta"] - z["eta0"])
        full = np.bincount(item, pres.astype(int)) == 5
        Y = y.reshape(-1, 5)[full]
        obs = F.ensemble_majority_agreement(Y, (k / m)[full], [list(range(5))])[0]
        exp = I.calibrated_majority_agreement(k[full], m[full], al, be, cal["a"]).mean()
        dagr.append(obs - exp)
    assert np.mean(rat) == pytest.approx(1.0, abs=.08)
    assert np.mean(de) == pytest.approx(0.0, abs=2e-3)
    assert np.mean(dagr) == pytest.approx(0.0, abs=4e-3)


def test_shared_bias_detected_under_n3():
    """功效方向：给定 q 的共同偏移 η（judge 间相关）使校准后的同错比值 > 1、可消部分消除比例低于 N3 预期。"""
    rng = np.random.default_rng(5)
    n, J = 3000, 9
    q = np.clip(rng.beta(A0, B0, n), 1e-9, 1 - 1e-9)
    k = rng.binomial(5, q).astype(float)
    while (t := 2 * k == 5).any():
        k[t] = rng.binomial(5, q[t])
    m = np.full(n, 5.)
    eta = rng.normal(0, 1.0, n)                                              # logit 尺度共同偏移
    p = I._expit(1.5 * np.log(q / (1 - q))[:, None] + eta[:, None])
    Y = (rng.random((n, J)) < np.broadcast_to(p, (n, J))).astype(float)
    item, judge = np.repeat(np.arange(n), J), np.tile(np.arange(J), n)
    kk, mm, q_ = np.repeat(k, J), np.repeat(m, J), np.repeat(k / m, J)
    al, be = F.beta_binomial_fit(k.astype(int), m.astype(int))
    agree = F.majority_agreement(Y.ravel(), q_)
    cal = I.calibrate_logit_slopes(kk, mm, judge, agree, al, be)
    un = I.unanimous_mask(kk, mm)
    co = I.sigma0_coerror_null(1 - agree[un], item[un], judge[un], 0, 0)["coerr"]
    nul = I.calibrated_coerror_null(kk[un], mm[un], item[un], judge[un], al, be, cal["a"])["null"]
    assert co / nul > 1.3
    d1 = 1 - agree.mean()
    d9 = 1 - F.ensemble_majority_agreement(Y, k / m, [list(range(J))])[0]
    e9 = 1 - I.calibrated_majority_agreement(k, m, al, be, cal["a"]).mean()
    di = I.majority_mismatch_prob(k, m, al, be).mean()
    assert I.reducible_elimination(d1, d9, di)["red_elim"] < I.reducible_elimination(d1, e9, di)["red_elim"] - .1
