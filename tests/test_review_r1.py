"""评审复算 R1（二值化地板）的手算单测：`lib.identifiability` 新增的 oracle / 零模型 / 识别区间 / 同错超额函数。

撰写者：develop agent（评审复算 R1–R7）　时间：2026-10-19 14:40
"""
from __future__ import annotations

import numpy as np
import pytest

from lib import formulas as F
from lib import identifiability as I


def test_binarization_floor_item_hand():
    # 5 人：3:2 → a = 2，f = 2·1/(5·4) = 0.1；4:1 → a = 1，f = 0；5:0 → 0
    assert I.binarization_floor_item([3, 2, 4, 1, 5, 0], [5] * 6) == pytest.approx([0.1, 0.1, 0, 0, 0, 0])
    # 7 人 4:3：a = 3，f = 6/42
    assert I.binarization_floor_item(4, 7) == pytest.approx(6 / 42)
    with pytest.raises(ValueError):
        I.binarization_floor_item(2, 4)            # 平票


def test_binarization_floor_equals_estimator_on_oracle_panel():
    k = np.array([5, 4, 3, 2, 0, 5, 3, 1])
    m = np.full(k.size, 5)
    q = k / m
    o = I.majority_oracle_votes(q)
    # 手算：d = o − q̂ = [0, .2, .4, −.4, 0, 0, .4, −.2]；mean f = 3·0.1/8；d̄ = 0.4/8 = 0.05
    assert I.binarization_floor(k, m) == pytest.approx(0.3 / 8 - 0.05 ** 2)
    J = 4                                          # 4 个完全相同的 oracle 成员
    d = np.tile(o - q, J)
    item = np.tile(np.arange(k.size), J)
    judge = np.repeat(np.arange(J), k.size)
    hn = np.tile(q * (1 - q) / (m - 1), J)
    est = F.shared_item_var(d, item, judge, hn)["sigma2_eta"]
    assert est == pytest.approx(I.binarization_floor(k, m))


def test_unanimous_floor_is_zero():
    k, m = np.array([5, 0, 5, 0]), np.full(4, 5)
    assert I.unanimous_mask(k, m).all()
    assert I.binarization_floor(k, m) == pytest.approx(0.0)
    assert not I.unanimous_mask([5, 4], [4, 5]).any()            # m = 4 的 4:0 不算（m_full = 5）


def test_cell_flip_prob_and_flip_votes():
    f = I.cell_flip_prob([1, 0, 1, 1, 1, 1], ["a", "a", "a", "a", "b", "b"])
    assert f == pytest.approx([.25, .25, .25, .25, 0, 0])
    rng = np.random.default_rng(0)
    assert (I.independent_flip_votes([1, 0, 1], 0.0, rng) == [1, 0, 1]).all()
    assert (I.independent_flip_votes([1, 0, 1], 1.0, rng) == [0, 1, 0]).all()
    y = I.independent_flip_votes(np.ones(200_000), 0.1, rng)
    assert y.mean() == pytest.approx(0.9, abs=3e-3)


def test_true_majority_and_eb_floor():
    # 均匀先验 Beta(1,1)、5:0：后验 Beta(6,1)，P(q > ½) = 1 − 0.5⁶
    assert I.true_majority_prob(5, 5, 1, 1) == pytest.approx(1 - 0.5 ** 6)
    # π 退化为 0/1 且与 q̂ 同侧、f = 0 时 = 样本多数 oracle 地板（先验极尖：α = β → 0 时 π → 1{q̂ > ½}？用大样本近似：m 很大）
    k, m = np.array([3, 4, 5, 2]), np.full(4, 5)
    pi = I.true_majority_prob(k, m, 0.78, 0.11)
    qh = k / m
    hand = np.mean(pi * (1 - qh) ** 2 + (1 - pi) * qh ** 2 - qh * (1 - qh) / 4) - np.mean(pi - qh) ** 2
    assert I.oracle_floor_eb(k, m, 0.78, 0.11) == pytest.approx(hand)
    # flip：c = f + (1−2f)o；f = ½ 时 c ≡ ½
    hand_f = np.mean(pi * (0.5 - qh) ** 2 + (1 - pi) * (0.5 - qh) ** 2 - qh * (1 - qh) / 4) - np.mean(0.5 - qh) ** 2
    assert I.oracle_floor_eb(k, m, 0.78, 0.11, flip=0.5) == pytest.approx(hand_f)


def test_deconvolve_flip():
    # D = f + (1 − 2f)e：f = 0.05、e = 0.02 → D = 0.05 + 0.9·0.02 = 0.068
    assert I.deconvolve_flip(0.068, 0.02) == pytest.approx(0.05)
    assert I.deconvolve_flip(0.01, 0.02) == 0.0                   # 截到 0


def test_oracle_floor_bounds_point_mass():
    # q 只取 0.9 的点质量：票数分布 = Binom(5, 0.9)；真值 Var(o − q) = 0.01 − 0.1² = 0。
    # 点质量的前 5 阶矩唯一确定分布，识别区间应收缩到 0（带状外包误差 O(1/n_t)，容差 1e-3）。
    from scipy.stats import binom
    P = binom.pmf(np.arange(6), 5, 0.9)
    b = I.oracle_floor_bounds(P, tol=1e-6, grid=401)
    assert b["feasible"]
    assert b["lo"] == pytest.approx(0.0, abs=1e-3) and b["hi"] == pytest.approx(0.0, abs=2e-3)
    u = I.oracle_floor_bounds(P, tol=1e-6, grid=401, unanimous=True)
    assert u["lo"] == pytest.approx(0.0, abs=1e-4) and u["hi"] == pytest.approx(0.0, abs=1e-3)
    # 两点 {0.4, 0.9} 各半：Var(o − q) 真值 = E r² − (E sr)² = (0.16 + 0.01)/2 − ((−0.4 + 0.1)/2)² = 0.085 − 0.0225
    P2 = 0.5 * binom.pmf(np.arange(6), 5, 0.4) + 0.5 * binom.pmf(np.arange(6), 5, 0.9)
    b2 = I.oracle_floor_bounds(P2, tol=1e-6, grid=401)
    assert b2["lo"] - 1e-3 <= 0.0625 <= b2["hi"] + 1e-3


def test_vote_dist_tol():
    P, se = I.vote_dist_tol([5, 5, 4, 0], m=5)
    assert P == pytest.approx([.25, 0, 0, 0, .25, .5])
    assert se[5] == pytest.approx(1.959964 * np.sqrt(.25 / 4))


def test_shared_error_excess_hand_and_null():
    # 2 项 × 2 judge，同一 cell：e = [[1,1],[0,0]] → coerr = (1 + 0)/2 = 0.5；f = 0.5 → null = 0.25；excess 0.25
    r = I.shared_error_excess([1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 0])
    assert r["coerr"] == pytest.approx(0.5) and r["null"] == pytest.approx(0.25) and r["excess"] == pytest.approx(0.25)
    # 独立出错时 excess ≈ 0
    rng = np.random.default_rng(1)
    n, J = 20_000, 6
    e = (rng.random((n, J)) < 0.1).astype(float).ravel()
    item = np.repeat(np.arange(n), J)
    cell = np.tile(np.arange(J), n)
    assert abs(I.shared_error_excess(e, item, cell)["excess"]) < 1e-3


def test_floor_excess():
    r = I.floor_excess(0.015, 0.007, 0.04)
    assert r["excess"] == pytest.approx(0.008) and r["share"] == pytest.approx(0.375) and r["share_excess"] == pytest.approx(0.2)


def test_oracle_coerror_eb_hand():
    # 2 项，m = 5：k = 5（层 0）与 k = 3（层 2）。先验 Beta(1, 1)。
    k, m = np.array([5, 3]), np.array([5, 5])
    pi = I.true_majority_prob(k, m, 1, 1)
    mis = np.abs(1 - pi)                               # 两项样本多数都是"满足"
    r = I.oracle_coerror_eb(k, m, 1, 1)
    # f = 0：coerr = mean mis；两层各一项，f_c = mis_i → null = mean mis²
    assert r["coerr"] == pytest.approx(mis.mean()) and r["null"] == pytest.approx((mis ** 2).mean())
    # f = ½：P(同错) = ¼ = f_c²，excess = 0
    assert I.oracle_coerror_eb(k, m, 1, 1, flip=0.5)["excess"] == pytest.approx(0.0)
