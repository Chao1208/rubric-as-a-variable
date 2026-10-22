"""评审复算 R2 / R7 的 lib 函数单测（族内配对差、剔除率）。

撰写者：develop agent（评审复算 R1–R7）　时间：2026-10-19 13:36
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from lib import formulas as F


def test_family_paired_diff_hand():
    # 单元 u1：改写 1、0；母判据 1 → 差 0、−1；单元 u2：改写 1，母判据两行 (1, 0) 均值 0.5 → 差 +0.5
    # 单元 u3：改写 0 无参照 → 剔除。Δ = (0 − 1 + 0.5) / 3 = −1/6
    r = F.family_paired_diff([1, 0, 1, 0], ["u1", "u1", "u2", "u3"], [1, 1, 0], ["u1", "u2", "u2"])
    assert r["n"] == 3 and r["n_unmatched"] == 1 and r["n_units"] == 2
    assert math.isclose(r["diff"], -1 / 6)
    assert math.isclose(r["mut_mean"], 2 / 3) and math.isclose(r["ref_mean"], 5 / 6)


def test_family_paired_diff_composition_identity():
    # 一一配齐时：Δ_all = Δ_pair + [母判据子集均值 − 参照全体均值]
    rng = np.random.default_rng(0)
    units = [f"u{i}" for i in range(50)]
    a_ref_par = rng.integers(0, 2, 50).astype(float)
    a_ref_other = rng.integers(0, 2, 30).astype(float)          # 不是任何改写母判据的金标准项
    a_mut = rng.integers(0, 2, 50).astype(float)
    a_ref = np.r_[a_ref_par, a_ref_other]
    u_ref = units + [f"x{i}" for i in range(30)]
    r = F.family_paired_diff(a_mut, units, a_ref, u_ref)
    d_all = a_mut.mean() - a_ref.mean()
    assert math.isclose(d_all, r["diff"] + (a_ref_par.mean() - a_ref.mean()))


def test_family_paired_diff_no_match_and_shape():
    r = F.family_paired_diff([1.0], ["a"], [0.0], ["b"])
    assert r["n"] == 0 and math.isnan(r["diff"])
    with pytest.raises(ValueError):
        F.family_paired_diff([1, 0], ["a"], [1], ["a"])


def test_exclusion_rates_hand():
    st = ["ok", "ok", "ok", "parse_failed", "refused", "ok"]
    vd = ["MET", "UNMET", "CANNOT_ASSESS", None, None, "MET"]
    r = F.exclusion_rates(st, vd)
    assert r["n"] == 6
    assert math.isclose(r["error"], 2 / 6) and math.isclose(r["ca"], 1 / 6) and math.isclose(r["kept"], 3 / 6)
    assert r["by_status"] == {"parse_failed": 1, "refused": 1}
    assert math.isclose(r["error"] + r["ca"] + r["kept"] + r["other_ok"], 1.0)


def test_exclusion_rates_empty():
    r = F.exclusion_rates([], [])
    assert r["n"] == 0 and math.isnan(r["error"])
