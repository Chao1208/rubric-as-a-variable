"""F2.3（M0 的人类对照）新增公式的手算单测：`crossover_pool_effect`、`pool_adjusted_vote_shift`、`cross_group_flip_excess`。

撰写者：develop agent（G9/G10 入库与 M0 分析）　时间：2026-10-14 17:30
全部离线、无 API。
"""
from __future__ import annotations

import numpy as np
import pytest

from lib import formulas as F, stats as S


def test_crossover_pool_effect_hand():
    # 两半各两个单元：+ 侧 d = 0.2, 0.4（均值 0.3）；− 侧 d = −0.2, 0（均值 −0.1）
    r = F.crossover_pool_effect([0.2, 0.4, -0.2, 0.0], [1, 1, -1, -1])
    assert r["pool"] == pytest.approx(0.2)            # (0.3 − (−0.1)) / 2
    assert r["shift"] == pytest.approx(0.1)           # (0.3 + (−0.1)) / 2
    np.testing.assert_allclose(r["adjusted"], [0.0, 0.2, 0.0, 0.2])
    assert (r["n_pos"], r["n_neg"]) == (2, 2)
    # 两半等大时 mean(adjusted) = shift
    assert np.mean(r["adjusted"]) == pytest.approx(r["shift"])


def test_crossover_pool_effect_edges():
    with pytest.raises(ValueError):
        F.crossover_pool_effect([0.1, 0.2], [1, 1])            # 只有一侧
    with pytest.raises(ValueError):
        F.crossover_pool_effect([0.1, 0.2], [1, 0])            # sign 不合法
    with pytest.raises(ValueError):
        F.crossover_pool_effect([0.1, 0.2, 0.3], [1, -1])      # 不等长


def test_crossover_pool_effect_sim_recovers_pool_and_shift():
    rng = np.random.default_rng(7)
    n = 200_000
    s = np.where(rng.random(n) < .5, 1.0, -1.0)
    delta = -0.01 + rng.normal(0, .05, n)
    d = delta + 0.036 * s + rng.normal(0, .1, n)
    r = F.crossover_pool_effect(d, s)
    assert r["pool"] == pytest.approx(0.036, abs=2e-3)
    assert r["shift"] == pytest.approx(-0.01, abs=2e-3)


def test_pool_adjusted_vote_shift_hand_and_reduces_to_rewrite():
    # 手算：+ 侧单元 base 4/5 → mut 5/5（d = +.2）；− 侧 base 5/5 → mut 4/5（d = −.2）⇒ ĉ = .2、d̃ = 0
    r = F.pool_adjusted_vote_shift([4, 5], [5, 5], [5, 4], [5, 5], [1, -1])
    assert r["pool"] == pytest.approx(0.2)
    assert r["shift"] == pytest.approx(0.0)
    assert r["raw_shift"] == pytest.approx(0.0)
    hn = (.8 * .2 / 4) * 2 / 2                         # 每单元一侧 4/5 一侧 5/5 → 噪声 .04；两单元均值 .04
    assert r["noise"] == pytest.approx(hn)
    assert r["s2"] == pytest.approx(0.0 - hn)          # d̃ 全 0：s² = 0
    assert r["net"] == pytest.approx(r["mu2"] + r["s2"])
    # 池效应恰为 0 时与 rewrite_vote_shift 逐键相同
    m = [5] * 4
    kb2, kk2 = [5, 4, 5, 4], [4, 4, 4, 4]
    a = F.pool_adjusted_vote_shift(kb2, m, kk2, m, [1, 1, -1, -1])
    b = F.rewrite_vote_shift(kb2, m, kk2, m)
    assert a["pool"] == pytest.approx(0.0)
    for k in ("shift", "mu2", "s2", "net", "raw", "noise"):
        assert a[k] == pytest.approx(b[k])
    assert np.isnan(F.pool_adjusted_vote_shift([5], [5], [4], [5], [1])["mu2"])


def test_pool_adjusted_vote_shift_sim_removes_c2_from_s2():
    # 两池差 c = .1，人类真移动为 0：不扣时 σ²_Δ ≈ c²，扣后 ≈ 0
    rng = np.random.default_rng(11)
    n = 100_000
    q = rng.uniform(.2, .7, n)
    s = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    qm, qg = q + .05 * s, q - .05 * s                  # M0 池与 gold 池倾向相差 ±c，c = .1
    kb, kk = rng.binomial(5, qg), rng.binomial(5, qm)
    m = np.full(n, 5)
    raw = F.rewrite_vote_shift(kb, m, kk, m)
    adj = F.pool_adjusted_vote_shift(kb, m, kk, m, s)
    assert raw["s2"] == pytest.approx(0.01, abs=1.5e-3)
    assert adj["pool"] == pytest.approx(0.1, abs=3e-3)
    assert abs(adj["s2"]) < 1.5e-3 and abs(adj["net"]) < 1.5e-3


def test_cross_group_flip_excess_hand():
    # 单元 1：base 4/5、mut 3/5 → flip = (4·2 + 3·1)/25 = 11/25；jitter = 2·4·1/20 = .4
    # 单元 2：base 5/5、mut 5/5 → flip = 0；jitter = 0
    r = F.cross_group_flip_excess([4, 5], [5, 5], [3, 5], [5, 5])
    assert r["flip"] == pytest.approx((11 / 25 + 0) / 2)
    assert r["jitter"] == pytest.approx(.2)
    assert r["excess"] == pytest.approx(11 / 50 - .2)
    # 与逐票展开的全配对不一致率（stats.cross_discordance / discordance）逐单元恒等
    b, k = ["MET"] * 4 + ["UNMET"], ["MET"] * 3 + ["UNMET"] * 2
    assert S.cross_discordance(b, k) == pytest.approx(11 / 25)
    assert S.discordance(b) == pytest.approx(.4)
    with pytest.raises(ValueError):
        F.cross_group_flip_excess([1], [1], [1], [5])          # m_base < 2


def test_cross_group_flip_excess_sim_null_is_zero():
    # 判据不变（q_k = q_b）、两组人同一总体：E[excess] = 0
    rng = np.random.default_rng(5)
    q = rng.beta(.8, .2, 200_000)
    m = np.full(q.size, 5)
    r = F.cross_group_flip_excess(rng.binomial(5, q), m, rng.binomial(5, q), m)
    assert abs(r["excess"]) < 1.5e-3
    # 有移动时 E[excess] = E[(q_k − q_b)²] + E[q_k(1−q_k)] − E[q_b(1−q_b)]
    qk = np.clip(q - .1, 0, 1)
    r1 = F.cross_group_flip_excess(rng.binomial(5, q), m, rng.binomial(5, qk), m)
    want = np.mean((qk - q) ** 2 + qk * (1 - qk) - q * (1 - q))
    assert r1["excess"] == pytest.approx(want, abs=2e-3)


def test_fidelity_from_noise_matches_fidelity_estimate():
    from lib import identifiability as I
    rng = np.random.default_rng(3)
    u = I.simulate_fidelity(0.04, 0.5, rng)
    for mode in ("pooled", "unpooled"):
        e = I.fidelity_estimate(u, mode=mode)
        noise, keep = I.fidelity_noise(u["n"], u["ss"], u["df"], mode)
        g = I.fidelity_from_noise(u["dj"][keep], u["dh"][keep], u["nj"][keep], noise[keep])
        for k in ("beta", "denom", "cov", "var_h", "lo", "hi", "vj", "cons", "n"):
            assert g[k] == pytest.approx(e[k])
    # 手算：dh = [0, 1, 2]、dj = 2·dh、noise = 0.5 → C = 2，V_H = 1，D = 0.5，β̂ = 4；V_J* = 4 → Frisch [2, 2]
    g = I.fidelity_from_noise([0, 2, 4], [0, 1, 2], [0, 0, 0], [.5, .5, .5])
    assert (g["beta"], g["denom"], g["lo"], g["hi"]) == pytest.approx((4.0, 0.5, 2.0, 2.0))
    assert g["cons"] == pytest.approx(0.5 - 4 / 4)
