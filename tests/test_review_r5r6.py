"""评审复算 R5/R6 的公式单测（`formulas.flip_increment_vs_m0`、`formulas.matched_instability_ratio`）。

撰写者：develop agent（评审复算 R1–R7）　时间：2026-10-19 15:15
"""
from __future__ import annotations

import math

import pytest

from lib import formulas as F

M, U = "MET", "UNMET"


def test_flip_increment_hand_computed():
    # g = [M, M, U]：θ_g = 2/3（3 对里 2 对不同）；k = [U, U]：θ_k = 0；z = [M, U]：θ_0 = 1
    # Δ_k = d_cross(g, k) = 4/6 = 2/3（g 的 2 个 M 与 k 的 2 个 U 全不同）
    # Δ_0 = d_cross(g, z) = 3/6 = 1/2（z=M 对 g 的 1 个 U；z=U 对 g 的 2 个 M）
    # 单侧 = 2/3 − 1/2 = 1/6；双侧 = (2/3 − 1/3) − (1/2 − 5/6) = 2/3；gap = −(0 − 1)/2 = 1/2
    r = F.flip_increment_vs_m0([M, M, U], [U, U], [M, U])
    assert r["one_sided"] == pytest.approx(1 / 6)
    assert r["two_sided"] == pytest.approx(2 / 3)
    assert r["gap"] == pytest.approx(0.5)
    assert r["dflip_k"] == pytest.approx(0.0)
    assert r["dflip_0"] == pytest.approx(-1 / 6)


def test_flip_increment_two_sided_equals_invariance_difference():
    # 双侧口径 ≡ net_sensitivity_k − net_sensitivity_0 ≡ V̂_k − V̂_0（invariance_violation 恒等）
    g, k, z = [M, U, M, M, U], [U, U, U, M], [M, M, U, M, M]
    r = F.flip_increment_vs_m0(g, k, z)
    assert r["two_sided"] == pytest.approx(F.net_sensitivity(g, k) - F.net_sensitivity(g, z))
    assert r["two_sided"] == pytest.approx(F.invariance_violation(g, k) - F.invariance_violation(g, z))


def test_flip_increment_single_shot_edge():
    # 单次判定（各 1 条）：单侧 = 1[g≠k] − 1[g≠z] = 1 − 0；θ 不可得 → 双侧 None
    r = F.flip_increment_vs_m0([M], [U], [M])
    assert r["one_sided"] == 1.0
    assert r["two_sided"] is None and r["gap"] is None and r["dflip_k"] is None
    assert F.flip_increment_vs_m0([], [U], [M]) is None


def test_matched_ratio_hand_computed():
    # 等权：a 均值 (0.2 + 0) / 2 = 0.1，b 均值 (0.05 + 0.05) / 2 = 0.05 → 2 倍
    r = F.matched_instability_ratio([0.2, 0.0], [0.05, 0.05])
    assert r["a"] == pytest.approx(0.1) and r["b"] == pytest.approx(0.05) and r["ratio"] == pytest.approx(2.0)
    # a 按对数加权 3:1 → (0.6 + 0)/4 = 0.15 → 3 倍；NaN 项两侧一起剔除
    r = F.matched_instability_ratio([0.2, 0.0, math.nan], [0.05, 0.05, 0.3], w_a=[3, 1, 1])
    assert r["ratio"] == pytest.approx(3.0) and r["n"] == 2


def test_matched_ratio_zero_denominator():
    r = F.matched_instability_ratio([0.1, 0.2], [0.0, 0.0])
    assert math.isnan(r["ratio"])
    with pytest.raises(ValueError):
        F.matched_instability_ratio([0.1], [0.1, 0.2])
