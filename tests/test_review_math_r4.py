"""数学家第四轮复审复算 R15（v0.8 复审 UM1 / u1 / u3 / u4 / u5）新增函数的手算单测。

撰写者：develop agent（数学家第四轮复审复算）　时间：2026-10-20 16:30
覆盖：identifiability.beta_posterior_quadrature / posterior_nodes("seg:<order>") / subset_majority_disagreement /
calibrated_subset_disagreement / further_drop / slope_agreement_by_stratum / slope_elimination_curve /
coin_band_response / lapse_response / response_family_disagreement / calibrate_response_family；stats.joint_cluster_bootstrap_chunk。
u1 的核心检查：强偏斜后验 Beta(α + 5, β ≈ 0.15) 下，几何分级复合 Gauss 与闭式 / 高节点参照一致，而 400 个分位中点不一致。
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import beta as Bd, betabinom

from lib import formulas as F
from lib import identifiability as I
from lib import stats as S

A0, B0 = .8, .15


def _km():
    k = np.array([5, 0, 4, 1, 3, 2]).astype(float)
    return k, np.full(k.size, 5.)


# ---------------------------------------------------------------- u1：求积
@pytest.mark.parametrize("a,b", [(A0 + 5, B0), (.78 + 5, .113), (1.6 + 5, .21), (A0, B0 + 5), (2.3, 3.1)])
def test_quadrature_moments_and_tail(a, b):
    q, w = I.beta_posterior_quadrature(a, b, "seg:12")
    assert w.sum() == pytest.approx(1.0) and (w > 0).all() and ((q >= 0) & (q <= 1)).all()
    assert w @ q == pytest.approx(a / (a + b), abs=1e-9)
    assert w @ q ** 2 == pytest.approx(a * (a + 1) / ((a + b) * (a + b + 1)), abs=1e-8)
    assert w @ (q < .5) == pytest.approx(Bd.cdf(.5, a, b), abs=1e-8)        # 决定 D9 / D∞ 的薄尾


def test_quadrature_beats_400_midpoints_on_skewed_posterior():
    """u1：β < 0.2 的全票后验上，N1（a = 1）的 9 票多数有闭式 BetaBin；分级求积到 1e-7，400 个分位中点偏 > 5e-5。"""
    for a, b in ((A0 + 5, B0), (.78 + 5, .113)):
        exact = betabinom.sf(4, 9, a, b)
        q, w = I.beta_posterior_quadrature(a, b, "seg:12")
        seg = w @ I._poibin_major(np.repeat(q[:, None], 9, 1))
        mid = I._poibin_major(np.repeat(I._beta_nodes(a, b, 400)[:, None], 9, 1)).mean()
        assert seg == pytest.approx(exact, abs=1e-7)
        assert abs(mid - exact) > 5e-5


def test_quadrature_spec_forms_and_errors():
    q1, w1 = I.beta_posterior_quadrature(2., 3., "seg:8")
    q2, w2 = I.beta_posterior_quadrature(2., 3., "seg:16")
    assert q2.size == 2 * q1.size == 2 * 2 * 8 * (len(I._graded_mesh()) - 1)
    assert w1 @ q1 == pytest.approx(w2 @ q2, abs=1e-12) == pytest.approx(.4)   # Beta(2, 3) 均值 2/5
    for bad in ("gl:64", "seg:", "seg:8x4"):
        with pytest.raises(ValueError):
            I.beta_posterior_quadrature(2., 3., bad)


def test_seg_nodes_converge_in_r14_functions():
    """R14 的 N3 函数接 "seg:<order>"：与 200,000 个分位中点的参照一致（abs 1e-6）；int 口径的返回值不变（w = None）。"""
    k, m = _km()
    av = np.array([.57, .8, 1., 1.3, 1.7, 2., 2.5, 2.98, 1.1])
    ref = I.calibrated_majority_agreement(k, m, A0, B0, av, n_nodes=200_000)
    assert I.calibrated_majority_agreement(k, m, A0, B0, av, n_nodes="seg:12") == pytest.approx(ref, abs=1e-6)
    assert np.abs(I.calibrated_majority_agreement(k, m, A0, B0, av, n_nodes=400) - ref).max() > 5e-5
    for a in (.3, 1., 5., 50.):
        r = I.slope_agreement(k, m, A0, B0, a, n_nodes=200_000)
        assert I.slope_agreement(k, m, A0, B0, a, n_nodes="seg:12") == pytest.approx(r, abs=1e-5)
    pm = I.calibrated_pair_moments(k, m, A0, B0, [1., 1.], n_nodes="seg:12")
    assert pm["M"][pm["inv"], 0, 1] == pytest.approx(I.posterior_ref_moments(k, m, A0, B0)["u2"], abs=1e-7)
    assert I.posterior_nodes(k, m, A0, B0, 400)["w"] is None


# ---------------------------------------------------------------- UM1：K 曲线
def test_further_drop_hand():
    assert I.further_drop(1.50, 1.29) == pytest.approx(.14)                  # 审稿人实测 5 → 9
    assert I.further_drop(.70, .45) == pytest.approx(1 - .45 / .70)          # 零点 III：≈ 36%
    assert np.isnan(I.further_drop(0., .1))


def test_subset_disagreement_obs_and_null():
    Y = np.array([[1, 1, 0], [0, 0, 0], [1, 0, 0], [1, 1, 1]], float)
    q = np.array([.8, .2, .6, .4])
    # 单 judge：不一致 = (1/3 + 0 + 2/3 + 1)/4 的平均 → judge 0：1/4·(0+0+0+1)=… 逐个手算
    d1 = I.subset_majority_disagreement(Y, q, [[0], [1], [2]])
    per = [np.mean(Y[:, j] != (q > .5)) for j in range(3)]
    assert d1 == pytest.approx(np.mean(per))
    # 3 票多数：[1, 0, 0, 1] 对 [1, 0, 1, 0] → 不一致 2/4
    assert I.subset_majority_disagreement(Y, q, [[0, 1, 2]]) == pytest.approx(.5)
    k, m = _km()
    a = np.array([.9, 1.4, 2.2])
    full = I.calibrated_subset_disagreement(k, m, A0, B0, a, [[0, 1, 2]], "seg:12")
    assert full == pytest.approx(1 - I.calibrated_majority_agreement(k, m, A0, B0, a, "seg:12").mean())
    one = I.calibrated_subset_disagreement(k, m, A0, B0, a, [[0], [1], [2]], "seg:12")
    assert one == pytest.approx(np.mean([1 - I.slope_agreement(k, m, A0, B0, x, "seg:12").mean() for x in a]))
    with pytest.raises(ValueError):
        I.calibrated_subset_disagreement(k, m, A0, B0, a, [[0, 1]])


def test_kcurve_k1_matches_after_calibration_and_drops_under_independence():
    """N3 生成的数据：逐 judge 校准后零点 III 的 D_1 与实测按构造相等；D_K 两条曲线都随 K 下降、K = 9 时接近。"""
    rng = np.random.default_rng(8)
    n, J = 6000, 9
    a_true = np.linspace(.8, 2.6, J)
    q = rng.beta(A0, B0, n)
    k = rng.binomial(5, q).astype(float)
    while (t := 2 * k == 5).any():
        k[t] = rng.binomial(5, q[t])
    m = np.full(n, 5.)
    Y = (rng.random((n, J)) < I.logit_slope_response(q[:, None], a_true[None, :])).astype(float)
    al, be = F.beta_binomial_fit(k.astype(int), m.astype(int))
    agree = F.majority_agreement(Y, (k / m)[:, None])
    cal = I.calibrate_logit_slopes(np.repeat(k, J), np.repeat(m, J), np.tile(np.arange(J), n), agree.ravel(), al, be, "seg:12")
    subs = {K: [list(range(j, j + K)) for j in range(J - K + 1)] for K in (1, 3, 5, 9)}
    obs = {K: I.subset_majority_disagreement(Y, k / m, subs[K]) for K in subs}
    nul = {K: I.calibrated_subset_disagreement(k, m, al, be, cal["a"], subs[K], "seg:12") for K in subs}
    assert nul[1] == pytest.approx(np.mean([1 - agree[:, j].mean() for j in range(J)]), abs=1e-9)
    assert obs[1] > obs[3] > obs[9] and nul[1] > nul[3] > nul[9]
    assert obs[9] == pytest.approx(nul[9], abs=6e-3)
    assert I.further_drop(obs[5], obs[9]) == pytest.approx(I.further_drop(nul[5], nul[9]), abs=.2)


# ---------------------------------------------------------------- 形状限制：不可识别的两端
def test_coin_band_gives_zero_elimination_and_lapse_large():
    k, m = _km()
    for c in (.05, .2, .35):
        d = I.response_family_disagreement(k, m, A0, B0, lambda q: I.coin_band_response(q, c), (1, 3, 9), "seg:12")
        assert d[1] == pytest.approx(d[3], abs=1e-12) and d[1] == pytest.approx(d[9], abs=1e-12)   # elim = 0
    # 独立失误、后验退化为点 q0 = .9：D_K = Bin(K, ε) 上尾
    kk, mm = np.array([5.]), np.array([5.])
    d = I.response_family_disagreement(kk, mm, 9e6, 1e6, lambda q: I.lapse_response(q, .1), (1, 3), 400)   # 集中后验用分位中点
    assert d[1] == pytest.approx(.1, abs=1e-6) and d[3] == pytest.approx(3 * .01 * .9 + .001, abs=1e-6)
    # logit 族与 calibrated_majority_agreement 相同
    d = I.response_family_disagreement(k, m, A0, B0, lambda q: I.logit_slope_response(q, 1.7), (9,), "seg:12")[9]
    assert d == pytest.approx(1 - I.calibrated_majority_agreement(k, m, A0, B0, np.full(9, 1.7), "seg:12").mean(), abs=1e-12)


def test_calibrate_response_family_hits_target():
    k, m = _km()
    tgt = .2
    r = I.calibrate_response_family(k, m, A0, B0, I.lapse_response, tgt, (0., .45), "seg:12")
    assert r["ok"] and r["d1"] == pytest.approx(tgt, abs=1e-9)
    far = I.calibrate_response_family(k, m, A0, B0, I.lapse_response, .99, (0., .45), "seg:12")
    assert not far["ok"]


def test_slope_elimination_curve_nonmonotone():
    """u3：共用 a 下消除比例在 a → 0（硬币）与 a → ∞（真多数判定者）两端都 → 0，峰值在内部；D∞ 与 a 无关。"""
    k = np.r_[np.full(40, 5.), np.full(10, 0.)]
    m = np.full(k.size, 5.)
    c = I.slope_elimination_curve(k, m, A0 + .0, B0, np.geomspace(1e-4, 1e3, 57), 9, "seg:12")
    assert c["elim"][0] < .05 and c["elim"][-1] < .05
    assert .05 < c["a_peak"] < 200 and c["elim_peak"] > max(c["elim"][0], c["elim"][-1]) + .3
    assert c["d1"][-1] == pytest.approx(c["dinf"], abs=1e-4) and c["dK"][-1] == pytest.approx(c["dinf"], abs=1e-4)
    i = int(np.argmin(np.abs(c["a"] - 1)))
    r = I.reducible_elimination(c["d1"][i], c["dK"][i], c["dinf"])
    assert c["elim"][i] == pytest.approx(r["elim"]) and c["elim"][i] == pytest.approx(c["red"][i] * c["share"][i])


# ---------------------------------------------------------------- 分层诊断
def test_slope_agreement_by_stratum_matches_when_family_true():
    rng = np.random.default_rng(21)
    n, J = 20000, 3
    a_true = np.array([.9, 1.6, 2.4])
    q = rng.beta(A0, B0, n)
    k = rng.binomial(5, q).astype(float)
    while (t := 2 * k == 5).any():
        k[t] = rng.binomial(5, q[t])
    m = np.full(n, 5.)
    Y = (rng.random((n, J)) < I.logit_slope_response(q[:, None], a_true[None, :])).astype(float)
    kk, mm, jj = np.repeat(k, J), np.repeat(m, J), np.tile(np.arange(J), n)
    agree = F.majority_agreement(Y.ravel(), kk / mm)
    al, be = F.beta_binomial_fit(k.astype(int), m.astype(int))
    r = I.slope_agreement_by_stratum(kk, mm, jj, agree, al, be, a_true, "seg:12")
    assert r["strata"] == [0, 1, 2] and r["n"].sum() == n * J
    assert r["obs"] == pytest.approx(r["pred"], abs=.012)
    assert r["obs"][0] < r["obs"][1] < r["obs"][2]
    # 手算：只有一行 5:0、a = 1 时预测 = E[1 − q | k = 5] = (β)/(α + β + 5)
    one = I.slope_agreement_by_stratum([5.], [5.], [0], [1.], A0, B0, [1.], "seg:12")
    assert one["pred"][0] == pytest.approx(B0 / (A0 + B0 + 5), abs=1e-8) and one["obs"][0] == 0


# ---------------------------------------------------------------- 分块 bootstrap（同一组重抽）
def test_joint_bootstrap_chunk_matches_full():
    keys = {"A": ["t1", "t2", "t2", "t3", "t5"], "B": ["t3", "t1", "t4"]}
    va, vb = np.arange(5.), np.array([10., 20., 30.])
    st = {"a": ("A", lambda i: va[i].sum()), "b": ("B", lambda i: vb[i].mean() if len(i) else np.nan)}
    uni = ["t1", "t2", "t3", "t4", "t5", "t6"]
    full = S.joint_cluster_bootstrap(keys, st, b=23, rng=np.random.default_rng(7), universe=uni)
    parts = [S.joint_cluster_bootstrap_chunk(keys, st, seed=7, start=s, stop=e, universe=uni) for s, e in ((0, 10), (10, 11), (11, 23))]
    for x in ("a", "b"):
        assert np.array_equal(np.concatenate([p[x] for p in parts]), full[x], equal_nan=True)
    with pytest.raises(ValueError):
        S.joint_cluster_bootstrap_chunk(keys, st, seed=7, start=5, stop=2)
