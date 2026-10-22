"""`94_fidelity.py` 端到端模拟：已知 β 的合成数据走完整管线，β 与 ω 应被恢复。

撰写者：develop agent（主 session）　时间：2026-10-09 16:10
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "m94", REPO / "experiments/analysis/94_fidelity.py")
m94 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m94)


def _simulate(n_unit=3000, n_ann=5, beta=0.5, omega_mean=0.04, seed=3):
    """每单元 5 人各标 S_a/S_b/M1；人类真移动 δ_H ~ U(−0.4, 0.4)；
    judge 真移动 = β·δ_H + ω，judge 一侧直接给面板均值（噪声已知）。"""
    rng = np.random.default_rng(seed)
    recs, J = [], {}
    for u in range(n_unit):
        fam, st = f"zh_factqa_{u // 4:02d}_c{u % 4:02d}", "strong"
        qg = rng.uniform(0.45, 0.55)
        dh = rng.uniform(-0.4, 0.4)
        for i in range(n_ann):
            for cond, q, iid in (("S_a", qg, f"{fam}__{st}"), ("S_b", qg, f"{fam}__{st}"),
                                 ("M1", qg + dh, f"{fam}_M1__{st}")):
                recs.append(dict(item_id=iid, assignee=f"a{i}", condition=cond,
                                 label="MET" if rng.random() < q else "UNMET"))
        J[(fam, st)] = {"M1": {"delta": beta * dh + omega_mean + rng.normal(0, 0.03),
                               "noise": 0.03 ** 2, "n_judges": 9}}
    return recs, J


def test_fidelity_pipeline_recovers_beta_and_omega():
    recs, J = _simulate()
    H = m94.human_units(recs)
    rows = [dict(H[u], h={"M1": H[u]["M1"]}, j=J[u]) for u in sorted(H)]
    e = m94.estimate(rows, "M1")
    assert e["n_unit"] == 3000
    # 同人重测噪声：q ≈ 0.5 → σ²_w ≈ 0.25
    assert e["sigma2_w"] == pytest.approx(0.25, abs=0.01)
    # 朴素斜率被衰减；校正后回到 β = 0.5（主口径 unpooled；本仿真每单元都是 5 人，两种口径应一致）
    assert e["beta_naive"] < 0.4
    assert e["beta"] == pytest.approx(0.5, abs=0.06)
    assert e["omega_mean"] == pytest.approx(0.04, abs=0.01)
    # judge 侧个体性过度反应 = 0（只有已知噪声）→ 超额方差 ≈ 0
    assert e["omega_excess_var"] == pytest.approx(0.0, abs=2e-3)
    for mode in m94.MODES:
        m = e["by_mode"][mode]
        assert m["beta"] == pytest.approx(0.5, abs=0.06)
        assert m["n_unit"] == 3000                       # 每单元 5 人，unpooled 不丢单元
        # Frisch 区间：下界 = C/V_H（衰减后的朴素斜率）< β；本仿真 Var(ω) = 0，上界 V_J*/C 恰好贴在 β 上
        assert m["frisch_lo"] < 0.5
        assert m["frisch_hi"] == pytest.approx(0.5, abs=0.02)
        assert m["cons"] > -0.01                         # 一致性量 D − C²/V_J* 的期望 ≥ 0
    # 前提成立（σ²_d 与 n_u 无关，这里 n_u 全为 5）→ 没有 n_u = 1 的单元，gap 无定义
    assert e["pool_gap"]["n_one"] == 0 and np.isnan(e["pool_gap"]["gap"])


def test_fidelity_unidentifiable_when_humans_do_not_move():
    recs, J = _simulate(n_unit=300, seed=5)
    # 人类不动：所有条件都按 q = 0.5 重抽，δ_H 的真实方差为 0
    rng = np.random.default_rng(9)
    for r in recs:
        r["label"] = "MET" if rng.random() < 0.5 else "UNMET"
    H = m94.human_units(recs)
    rows = [dict(H[u], h={"M1": H[u]["M1"]}, j=J[u]) for u in sorted(H)]
    ci, fieller = m94.boot(rows, "M1", 200, np.random.default_rng(1))
    for mode in m94.MODES:
        assert not m94.formulas.beta_identifiable(ci[f"denom|{mode}"][0])
        # 分母不显著 ≠ 0 时 Fieller 集必须无界（命题 3(d)：Gleser–Hwang）
        assert fieller[mode]["type"] in ("union", "whole")
