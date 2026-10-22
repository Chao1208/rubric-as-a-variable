"""数学家复审复算 R11–R13（v0.6 复审 NB1 / NM1 / NM2 / n8）新增函数的手算单测。

撰写者：develop agent（数学家复审复算）　时间：2026-10-19 23:05
覆盖：identifiability.posterior_ref_moments / sigma0_eta_null / sigma0_coerror_null / shift_calibrate /
sigma0_unan_bounds / sigma0_majority_agreement / pair_cross_mean / eta_floor_decomposition / floor_decomposition_null；
stats.joint_cluster_bootstrap 的 universe 参数。
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import betabinom, binom

from lib import formulas as F
from lib import identifiability as I
from lib import stats as S


# ---------------------------------------------------------------- R11：后验矩与 σ²_η = 0 零点
def test_posterior_ref_moments_hand():
    # 均匀先验、5:0：E q = 6/7，E q² = 6·7/(7·8) = 3/4 → E r² = 1 − 12/7 + 3/4 = 1/28；全票项上 u = |r|
    pm = I.posterior_ref_moments(5, 5, 1, 1)
    assert pm["eq"] == pytest.approx(6 / 7) and pm["eq2"] == pytest.approx(.75)
    assert pm["r1"] == pytest.approx(1 / 7) and pm["r2"] == pytest.approx(1 / 28)
    assert pm["u1"] == pytest.approx(1 / 7) and pm["u2"] == pytest.approx(1 / 28)
    # 3:2（o = 1、q̂ = .6）：E q = 4/7，u1 = 3/7，r1 = .6 − 4/7
    pm = I.posterior_ref_moments(3, 5, 1, 1)
    assert pm["u1"] == pytest.approx(3 / 7) and pm["r1"] == pytest.approx(.6 - 4 / 7)
    with pytest.raises(ValueError):
        I.posterior_ref_moments(2, 4, 1, 1)                        # 平票


def test_posterior_degenerate_prior_gives_point_q():
    # 先验集中在 q0 = .9（α + β ≫ m）：后验退化为点，E[r²] → (q̂ − q0)²，E[u²] → u1²（边际积）
    a, b = 9e6, 1e6
    pm = I.posterior_ref_moments(np.array([5, 4]), np.array([5, 5]), a, b)
    assert pm["r2"] == pytest.approx([(1 - .9) ** 2, (.8 - .9) ** 2], abs=1e-6)
    assert pm["u2"] == pytest.approx(pm["u1"] ** 2, abs=1e-6)


def test_sigma0_eta_null_zero_on_all_items():
    """不选题时零点为 0：Σ_k P(k)(E[r²|k] − h_k) = 0（扣除项无偏）、Σ_k P(k)E[r|k] = 0。按 Beta-二项边际精确加权。"""
    a, b, m = .8, .15, 5
    ks = np.arange(m + 1)
    w = betabinom.pmf(ks, m, a, b)
    ks5 = ks[ks * 2 != m]
    pm = I.posterior_ref_moments(ks5, np.full(ks5.size, m), a, b)
    qh = ks5 / m
    h = qh * (1 - qh) / (m - 1)
    assert float(np.sum(w * (pm["r2"] - h))) == pytest.approx(0, abs=1e-12)
    assert float(np.sum(w * pm["r1"])) == pytest.approx(0, abs=1e-12)
    # 全票项上不为 0：h = 0，零点 = E[r²|全票] − (E[r|全票])²
    z = I.sigma0_eta_null(np.array([5, 5, 0]), np.array([5, 5, 5]), a, b)
    pu = I.posterior_ref_moments(np.array([5, 5, 0]), np.array([5, 5, 5]), a, b)
    assert z["h"] == 0 and z["eta0"] == pytest.approx(pu["r2"].mean() - pu["r1"].mean() ** 2) and z["eta0"] > 0


def test_sigma0_null_matches_simulation():
    """σ²_η = 0 面板（p_j = q）仿真：全票项上 σ̂²_η（formulas.shared_item_var）≈ sigma0_eta_null；
    同错频率 ≈ N1 零点（比值 ≈ 1）；R8 零模型（coerror_truth_null，EB mis）比值 ≈ 2（审稿人点估计 2.0–2.3）。"""
    rng = np.random.default_rng(5)
    a, b, n, J, m = .78, .113, 120_000, 9, 5
    q = rng.beta(a, b, n)
    k = rng.binomial(m, q).astype(float)
    y = (rng.random((n, J)) < q[:, None]).astype(float)
    u = I.unanimous_mask(k, np.full(n, m))
    qu, ku = k[u] / m, k[u]
    nu = int(u.sum())
    d = (y[u] - qu[:, None]).ravel()
    item, judge = np.repeat(np.arange(nu), J), np.tile(np.arange(J), nu)
    eta = F.shared_item_var(d, item, judge, np.zeros(d.size))["sigma2_eta"]
    z = I.sigma0_eta_null(ku, np.full(nu, m), a, b)
    assert eta == pytest.approx(z["eta0"], rel=.08)
    err = (y[u] != (qu > .5)[:, None]).astype(float).ravel()
    pm = I.posterior_ref_moments(ku, np.full(nu, m), a, b)
    r = I.sigma0_coerror_null(err, item, judge, np.repeat(pm["u1"], J), np.repeat(pm["u2"], J))
    assert r["ratio_q"] == pytest.approx(1, abs=.08)
    assert r["ratio_mu"] == pytest.approx(1, abs=.08)               # 边际已对：μ 校准 ≈ 0
    mis = I.majority_mismatch_prob(ku, np.full(nu, m), a, b)
    r8 = I.coerror_truth_null(err, item, judge, np.repeat(mis, J))
    assert 1.7 < r8["ratio_truth"] < 2.8


def test_sigma0_coerror_null_hand_and_degenerate():
    # 2 项、2 judge、同格：u1 = (.1, .3)，u2 = (.02, .1)；N1 = mean u2 = .06
    e = np.array([1, 0, 1, 0], float)                               # 只在项 0 上同错
    item, cell = np.array([0, 1, 0, 1]), np.zeros(4, int)
    u1, u2 = np.array([.1, .3, .1, .3]), np.array([.02, .1, .02, .1])
    r = I.sigma0_coerror_null(e, item, cell, u1, u2)
    assert r["coerr"] == pytest.approx(.5) and r["null_q"] == pytest.approx(.06)
    # N2：f = .5、ū = .2、s ≡ 1 ⇒ μ = −.3；E[c_a c_b] = u2 − 2μu1 + μ²，项均 = .06 + .6·.2 + .09 = .27
    assert r["mu_mean"] == pytest.approx(-.3) and r["null_mu"] == pytest.approx(.27)
    # 同格、s ≡ 1 ⇒ N2 = f² + (mean u2 − ū²)；后验退化（u2 = u1²）且 u 恒定 ⇒ N2 = f²（原独立零模型）
    assert r["null_mu"] == pytest.approx(.25 + (.06 - .04))
    r0 = I.sigma0_coerror_null(e, item, cell, .2, .04)
    assert r0["null_mu"] == pytest.approx(.25) and r0["null_q"] == pytest.approx(.04)
    # μ = 0（f = ū）时 N2 = N1；|s̄| < .2 的格不校准
    r1 = I.sigma0_coerror_null(np.array([1, 0, 0, 0], float), item, cell, np.full(4, .25), np.full(4, .1))
    assert r1["null_mu"] == pytest.approx(r1["null_q"]) == pytest.approx(.1)
    rb = I.sigma0_coerror_null(e, item, cell, u1, u2, sign=np.array([1, -1, 1, -1]))
    assert rb["n_cells_uncal"] == 1 and rb["null_mu"] == pytest.approx(rb["null_q"])


def test_shift_calibrate_hand():
    # 格 0：e 均值 .1、u1 均值 .15、s 均值 1 → μ = .05；格 1：s 均值 −1 → μ = (ū − f)/(−1)
    e = np.array([0, .2, .3, .1])
    cell = np.array([0, 0, 1, 1])
    u1 = np.array([.1, .2, .1, .1])
    s = np.array([1, 1, -1, -1])
    mu, f, nc, nb = I.shift_calibrate(e, cell, u1, s)
    assert mu == pytest.approx([.05, .05, .1, .1]) and f == pytest.approx([.1, .1, .2, .2]) and (nc, nb) == (2, 0)


def test_sigma0_unan_bounds_contains_eb_and_infeasible():
    a, b, m = .8, .15, 5
    P = betabinom.pmf(np.arange(m + 1), m, a, b)
    bd = I.sigma0_unan_bounds(P, tol=1e-6, grid=201, n_t=41)
    k = np.array([0, 5], float)
    pm = I.posterior_ref_moments(k, np.full(2, 5.), a, b)
    w = P[[0, 5]] / P[[0, 5]].sum()
    eb_r2 = float((w * pm["r2"]).sum())
    eb_var = eb_r2 - float((w * pm["r1"]).sum()) ** 2
    assert bd["feasible"] and bd["r2"][0] - 1e-6 <= eb_r2 <= bd["r2"][1] + 1e-6
    assert bd["var"][0] - 1e-4 <= eb_var <= bd["var"][1] + 1e-4
    # 放宽后区间只会更宽
    wide = I.sigma0_unan_bounds(P, tol=.01, grid=201, n_t=41)
    assert wide["r2"][0] <= bd["r2"][0] + 1e-9 and wide["r2"][1] >= bd["r2"][1] - 1e-9
    # 不是任何二项混合（只有 0 票与 1 票、比例与二项矩不相容）→ 锐集不可行；无全票质量 → 不可行
    assert not I.sigma0_unan_bounds([.5, 0, .5, 0, 0, 0], tol=1e-4, grid=101, n_t=11)["feasible"]
    assert not I.sigma0_unan_bounds([0, 1, 0, 0, 0, 0], tol=1e-4, grid=101, n_t=11)["feasible"]
    # q 为点质量 q0：P = Binom(5, q0)，E[u²|全票] 的识别区间含 (1−q0)²·q0⁵/P(全票) + q0²(1−q0)⁵/P(全票)
    q0 = .9
    Pp = binom.pmf(np.arange(6), 5, q0)
    pt = ((1 - q0) ** 2 * q0 ** 5 + q0 ** 2 * (1 - q0) ** 5) / (q0 ** 5 + (1 - q0) ** 5)
    bp = I.sigma0_unan_bounds(Pp, tol=1e-6, grid=201, n_t=11)
    assert bp["r2"][0] - 1e-6 <= pt <= bp["r2"][1] + 1e-6


def test_sigma0_majority_agreement_hand_and_limits():
    a, b = .8, .15
    k, m = np.array([5, 0, 4, 3]), np.full(4, 5.)
    pm = I.posterior_ref_moments(k, m, a, b)
    assert I.sigma0_majority_agreement(k, m, a, b, 1) == pytest.approx(1 - pm["u1"])        # K = 1
    # 后验退化为点 q0 = .7：K = 3 的多数 = 1 的概率 = P(Bin(3, .7) ≥ 2) = .784
    A = I.sigma0_majority_agreement(np.array([5]), np.array([5.]), 7e6, 3e6, 3)
    assert A == pytest.approx(binom.sf(1, 3, .7), abs=1e-5)
    # μ = 0 时 N2 = N1（求积误差内）；K 偶数报错
    n1 = I.sigma0_majority_agreement(k, m, a, b, 9)
    n2 = I.sigma0_majority_agreement(k, m, a, b, 9, shift=np.zeros(9), n_nodes=4000)
    assert n2 == pytest.approx(n1, abs=2e-3)
    with pytest.raises(ValueError):
        I.sigma0_majority_agreement(k, m, a, b, 4)


def test_poibin_major_matches_binomial():
    p = np.full((3, 7), .3)
    assert I._poibin_major(p) == pytest.approx(binom.sf(3, 7, .3))


# ---------------------------------------------------------------- R12：地板分解
def _panel(rng, n=400, J=5, miss=.15):
    m = rng.choice([3, 5], n)
    k = rng.binomial(m, rng.beta(.8, .2, n)).astype(float)
    keep = 2 * k != m
    k, m = k[keep], m[keep].astype(float)
    n = k.size
    y = (rng.random((n, J)) < np.clip((k / m)[:, None] + rng.normal(0, .2, (n, J)), 0, 1)).astype(float)
    item, judge = np.repeat(np.arange(n), J), np.tile(np.arange(J), n)
    pres = rng.random(n * J) > miss
    q = np.repeat(k / m, J)
    return y.ravel()[pres], q[pres], item[pres], judge[pres], np.repeat(k / m * (1 - k / m) / (m - 1), J)[pres]


def test_eta_floor_decomposition_identity_with_missing():
    y, q, item, judge, hn = _panel(np.random.default_rng(2))
    r = I.eta_floor_decomposition(y, q, item, judge, hn)
    assert abs(r["resid"]) < 1e-12
    assert r["eta"] == pytest.approx(F.shared_item_var(y - q, item, judge, hn)["sigma2_eta"])
    o = I.majority_oracle_votes(q)
    assert r["floor"] == pytest.approx(F.shared_item_var(o - q, item, judge, hn)["sigma2_eta"])    # = 122 oracle 面板
    sv = F.shared_item_var(y - q, item, judge, hn)
    assert I.pair_cross_mean(y - q, y - q, item, judge) == pytest.approx(sv["pair_cov"])


def test_eta_floor_decomposition_unanimous_only_cov():
    # 全票项：a ≡ 0 ⇒ floor = cross = 0，cov = σ̂²_η
    q = np.repeat([1., 1., 0., 1.], 3)
    y = np.array([1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1], float)
    item, judge = np.repeat(np.arange(4), 3), np.tile(np.arange(3), 4)
    r = I.eta_floor_decomposition(y, q, item, judge, np.zeros(12))
    assert r["floor"] == pytest.approx(0) and r["cross"] == pytest.approx(0) and r["cov"] == pytest.approx(r["eta"])


def test_floor_decomposition_null_sums_to_eta0_and_matches_sim():
    a, b = .8, .15
    k = np.array([5, 5, 4, 3, 2, 0, 1, 5, 4, 0], float)
    m = np.full(k.size, 5.)
    z = I.floor_decomposition_null(k, m, a, b)
    assert z["eta0"] == pytest.approx(I.sigma0_eta_null(k, m, a, b)["eta0"])
    # 仿真：σ²_η = 0 面板（p = q）在全部项上三项的期望；且三项和 ≈ 0（不选题）
    rng = np.random.default_rng(9)
    n, J = 150_000, 9
    q = rng.beta(a, b, n)
    kk = rng.binomial(5, q).astype(float)
    y = (rng.random((n, J)) < q[:, None]).astype(float)
    qh = np.repeat(kk / 5, J)
    item, judge = np.repeat(np.arange(n), J), np.tile(np.arange(J), n)
    r = I.eta_floor_decomposition(y.ravel(), qh, item, judge, qh * (1 - qh) / 4)
    z = I.floor_decomposition_null(kk, np.full(n, 5.), a, b)
    assert r["floor"] == pytest.approx(z["floor0"], rel=.02)
    assert r["cross"] == pytest.approx(z["cross0"], rel=.05)
    assert r["cov"] == pytest.approx(z["cov0"], rel=.05)
    assert abs(z["eta0"]) < 2e-4 and abs(r["eta"]) < 1e-3


# ---------------------------------------------------------------- n8：簇全集
def test_joint_cluster_bootstrap_universe():
    keys = ["a", "a", "b", "c", "c", "c"]
    vals = np.arange(6, dtype=float)
    fn = lambda idx: vals[idx].mean() if len(idx) else np.nan
    base = S.joint_cluster_bootstrap({"x": keys}, {"s": ("x", fn)}, b=50, rng=np.random.default_rng(1))["s"]
    same = S.joint_cluster_bootstrap({"x": keys}, {"s": ("x", fn)}, b=50, rng=np.random.default_rng(1),
                                     universe=["c", "b", "a"])["s"]
    assert np.array_equal(base, same)                               # 全集 = 并集时与缺省逐次相同
    # 缺省时多传一张含新簇 "d" 的表会改变 x 的重抽；固定全集后与其他表无关
    other = {"x": keys, "y": ["d"]}
    st = {"s": ("x", fn), "t": ("y", lambda idx: float(len(idx)))}
    shifted = S.joint_cluster_bootstrap(other, st, b=50, rng=np.random.default_rng(1))["s"]
    assert not np.array_equal(base, shifted, equal_nan=True)
    u = ["a", "b", "c", "d"]
    f1 = S.joint_cluster_bootstrap({"x": keys}, {"s": ("x", fn)}, b=50, rng=np.random.default_rng(1), universe=u)["s"]
    f2 = S.joint_cluster_bootstrap(other, st, b=50, rng=np.random.default_rng(1), universe=u)["s"]
    assert np.array_equal(f1, f2, equal_nan=True)
    with pytest.raises(ValueError):
        S.joint_cluster_bootstrap({"x": keys}, {"s": ("x", fn)}, b=2, rng=np.random.default_rng(1), universe=["a", "b"])


def test_task_universe_items(tmp_path):
    from lib import io as libio
    p = tmp_path / "items.jsonl"
    p.write_text('{"item_id": "zh_factqa_02_c01__strong"}\n{"item_id": "zh_creative_01_c01_M1__weak"}\n'
                 '{"item_id": "zh_creative_01_c02__weak"}\n', encoding="utf-8")
    assert libio.task_universe(p) == ["zh_creative_01", "zh_factqa_02"]
