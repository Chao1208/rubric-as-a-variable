"""`lib/panel.py` 的单测。

三类：
1. **手算可验证**：小矩阵上逐位对上笔算结果（PR、γ_co、n_eff、ρ̄、ICC、校正式）。
2. **与移植源逐位相等**：六个移植函数在随机输入上与前作 `formulas.py` 比对，
   证明"移植未改口径"这句话。前作不在盘上时该组自动 skip（CI 环境）。
3. **退化情形**：零残差能量、h 退化、E_true ≤ 0、标签全同等，要求显式报错或
   显式 status，**不许静默返回数字**。
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.panel import (  # noqa: E402
    contrast_basis, design_effect, effective_size, effective_size_limit, fleiss_icc,
    nu_mse_corrected,
    onehot_panel, panel_metrics, participation_ratio, residual_gram,
    rho_bar_labels, solve_human_equivalent,
)

PRIOR = Path("../2effective/paper/latex/"
             "EN0.5CH0.4/supplement/analysis_code")


def _prior():
    """加载移植源；不在盘上则返回 None（让第 2 组 skip）。"""
    target = PRIOR / "src" / "formulas.py"
    if not target.exists():
        return None
    spec = importlib.util.spec_from_file_location("prior_formulas", target)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ============================== 1. 手算可验证 ==============================
def test_participation_ratio_identity_matrix():
    """完全不相关的 k 个判者：C = I，λ 全为 1，PR = k²/k = k。"""
    for k in (2, 3, 9):
        assert participation_ratio(np.eye(k)) == pytest.approx(float(k))


def test_participation_ratio_all_ones():
    """完全相同的判者：C 全为 1，只有一个非零特征值 k，PR = k²/k² = 1。"""
    assert participation_ratio(np.ones((5, 5))) == pytest.approx(1.0)


def test_participation_ratio_matches_qbar_formula():
    """对角为 1 时 PR = k / [1 + (k−1)·q̄]，q̄ 为非对角元的平方均值。"""
    k, q = 4, 0.5
    c = np.full((k, k), q)
    np.fill_diagonal(c, 1.0)
    assert participation_ratio(c) == pytest.approx(k / (1 + (k - 1) * q ** 2))


def test_onehot_and_contrast_basis():
    v = onehot_panel([[0, 1], [1, 1]], 2)
    assert v.shape == (2, 2, 2)
    np.testing.assert_allclose(v[0, 0], [1.0, 0.0])
    for n_labels in (2, 3, 4, 7):
        b = contrast_basis(n_labels)
        assert b.shape == (n_labels, n_labels - 1)
        np.testing.assert_allclose(b.sum(axis=0), 0.0, atol=1e-12)          # 零和
        np.testing.assert_allclose(b.T @ b, np.eye(n_labels - 1), atol=1e-12)  # 正交归一


def test_residual_gram_hand_computed():
    """两个判者、两项、二值。r_a = (1,-1)/(−1,1)，r_b = (1,-1)/(1,-1)。

    K_aa = <|r_a|²> = (2+2)/2 = 2；K_bb = 2；K_ab = (2 + (−2))/2 = 0 ⇒ C_ab = 0。
    """
    r = np.array([[[1.0, -1.0], [-1.0, 1.0]],
                  [[1.0, -1.0], [1.0, -1.0]]])
    gram, corr = residual_gram(r)
    np.testing.assert_allclose(np.diag(gram), [2.0, 2.0])
    assert gram[0, 1] == pytest.approx(0.0)
    assert corr[0, 1] == pytest.approx(0.0)


def test_panel_metrics_perfect_panel_matches_human():
    """两判者都恰好复现 h=(1,0) / (0,1)：残差恒为 0 ⇒ Gram 退化，应报错而非返回 0。"""
    idx = np.array([[0, 1], [0, 1]])
    human = np.array([[1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="残差能量"):
        panel_metrics(idx, human, np.array([0, 1]))


def test_panel_metrics_hand_computed_J_and_E():
    """h 每项都是 (0.5,0.5)，两判者各投一边 ⇒ p̄ = h ⇒ E = 0；J = 1 − 0.5 = 0.5。

    E = 0 而 J > 0 时**无有限匹配**，故 nu_MSE 必须是 None 且 status 说明原因。
    """
    idx = np.array([[0, 0], [1, 1]])
    human = np.full((2, 2), 0.5)
    out = panel_metrics(idx, human, np.array([0, 0]))
    assert out["J"] == pytest.approx(0.5)
    assert out["E"] == pytest.approx(0.0)
    assert out["nu_MSE"] is None
    assert out["nu_MSE_status"] == "undefined_zero_panel_MSE"


def test_panel_metrics_gamma_co_and_n_eff_two_identical_judges():
    """两个逐项完全相同的判者：等权平均不消掉任何波动 ⇒ γ_co = 1；
    二值误差也完全相同 ⇒ φ̄ = 1 ⇒ n_eff = 2/(1+1) = 1。"""
    idx = np.array([[0, 1, 0, 1], [0, 1, 0, 1]])
    human = np.tile([0.7, 0.3], (4, 1))
    out = panel_metrics(idx, human, np.array([0, 0, 0, 0]))
    assert out["gamma_co_all"] == pytest.approx(1.0)
    assert out["phi_bar"] == pytest.approx(1.0)
    assert out["n_eff"] == pytest.approx(1.0)


def test_panel_metrics_n_eff_zero_variance_is_reported():
    """某判者二值误差无方差（永远对或永远错）⇒ n_eff 无定义，须显式 status。"""
    idx = np.array([[0, 0, 0], [0, 1, 0]])
    human = np.tile([0.5, 0.5], (3, 1))
    out = panel_metrics(idx, human, np.array([0, 0, 0]))
    assert out["n_eff"] is None
    assert out["n_eff_status"] == "undefined_zero_binary_error_variance"


def test_solve_human_equivalent_interpolates_and_bounds():
    ms, ys = [2.0, 4.0, 8.0], [1.5, 3.0, 6.0]
    assert solve_human_equivalent(ms, ys, 2.25) == (3.0, "ok")   # 落在 2–4 中点
    assert solve_human_equivalent(ms, ys, 1.0) == (2.0, "nu_H_le_first_grid")
    assert solve_human_equivalent(ms, ys, 99.0) == (None, "above_calibration_range")
    with pytest.raises(ValueError, match="严格递增"):
        solve_human_equivalent([2.0, 1.0], [1.0, 2.0], 1.5)


# --------------------------- 本文新增的五个 ---------------------------
def test_nu_mse_corrected_hand_computed():
    """Ĵ=0.08, Ê=0.05, m=5 ⇒ J_true = 0.08·5/4 = 0.1；E_true = 0.05 − 0.1/5 = 0.03；
    ν = 0.1/0.03 = 3.333…（校正必定抬高：未校正的 0.08/0.05 = 1.6）。"""
    out = nu_mse_corrected(0.08, 0.05, 5)
    assert out["J_true"] == pytest.approx(0.10)
    assert out["E_true"] == pytest.approx(0.03)
    assert out["nu_corrected"] == pytest.approx(10.0 / 3.0)
    assert out["status"] == "ok"
    assert out["nu_corrected"] > 0.08 / 0.05          # 校正一定抬高


def test_nu_mse_corrected_matches_measured_876():
    """对上 58 脚本在全 876 上的实测：Ĵ=0.0645, Ê=0.0637, m=5 ⇒ ν 由 1.01 校正到 ~1.69。"""
    out = nu_mse_corrected(0.0645, 0.0637, 5)
    assert out["nu_corrected"] == pytest.approx(1.693, abs=5e-3)


def test_nu_mse_corrected_degenerate_returns_none():
    """E_true ≤ 0 时不许返回大数字冒充结果（实测 M4 臂就险些踩到）。"""
    out = nu_mse_corrected(0.10, 0.02, 5)              # E_true = 0.02 − 0.025 < 0
    assert out["nu_corrected"] is None
    assert out["status"] == "undefined_nonpositive_corrected_E"
    with pytest.raises(ValueError, match="m 必须 > 1"):
        nu_mse_corrected(0.08, 0.05, 1)


def test_nu_mse_corrected_exactness_by_simulation():
    """蒙特卡洛验两条偏差式的**无偏性**：多次重复取平均，应回到真值。

    为什么要跨重复取平均、而不是单次跑就比：`E_true = Ê − Ĵ/(m−1)` 是两个大得多的数
    相减（本例 0.113 − 0.084），差值的相对噪声被放大约 4 倍。这不是测试写法问题，
    正是 docstring 里警告的那件事 —— `E_true` 接近 0 时校正不稳定。
    """
    rng = np.random.default_rng(20260923)
    n, m, reps = 2000, 5, 120
    j_rec, e_rec, j_tru, e_tru = [], [], [], []
    for _ in range(reps):
        h1 = rng.uniform(0.15, 0.85, n)                      # 每项的真 h = (h1, 1−h1)
        p1 = np.clip(h1 + rng.normal(0, 0.12, n), 0, 1)      # 面板频率，与 h 有真实偏离
        j_tru.append(np.mean(2 * h1 * (1 - h1)))
        e_tru.append(np.mean(2 * (p1 - h1) ** 2))
        draws = rng.binomial(m, h1) / m                      # ĥ1
        out = nu_mse_corrected(float(np.mean(2 * draws * (1 - draws))),
                               float(np.mean(2 * (p1 - draws) ** 2)), m)
        j_rec.append(out["J_true"])
        e_rec.append(out["E_true"])
    assert np.mean(j_rec) == pytest.approx(np.mean(j_tru), rel=0.01)
    assert np.mean(e_rec) == pytest.approx(np.mean(e_tru), rel=0.02)


def test_nu_mse_corrected_bias_direction_single_draw():
    """单次抽样下偏差方向必须与推导一致：Ĵ 偏小、Ê 偏大，故未校正的 ν 偏小。"""
    rng = np.random.default_rng(11)
    n, m = 50_000, 5
    h1 = rng.uniform(0.15, 0.85, n)
    p1 = np.clip(h1 + rng.normal(0, 0.12, n), 0, 1)
    j_true = float(np.mean(2 * h1 * (1 - h1)))
    e_true = float(np.mean(2 * (p1 - h1) ** 2))
    draws = rng.binomial(m, h1) / m
    j_hat = float(np.mean(2 * draws * (1 - draws)))
    e_hat = float(np.mean(2 * (p1 - draws) ** 2))
    assert j_hat < j_true, "Ĵ 应偏小"
    assert e_hat > e_true, "Ê 应偏大"
    assert j_hat / e_hat < j_true / e_true, "未校正的 ν_MSE 应偏小"
    out = nu_mse_corrected(j_hat, e_hat, m)
    assert abs(out["nu_corrected"] - j_true / e_true) < abs(j_hat / e_hat - j_true / e_true)



def test_rho_bar_labels_hand_computed():
    """两个完全相同的标注员 ρ̄ = 1；一个是另一个的取反 ρ̄ = −1。"""
    a = np.array([[0, 1, 0, 1, 1], [0, 1, 0, 1, 1]], float)
    assert rho_bar_labels(a) == pytest.approx(1.0)
    b = np.array([[0, 1, 0, 1, 1], [1, 0, 1, 0, 0]], float)
    assert rho_bar_labels(b) == pytest.approx(-1.0)


def test_rho_bar_labels_three_judges_is_pair_mean():
    x = np.array([[0, 1, 0, 1], [0, 1, 1, 1], [1, 1, 0, 1]], float)
    c = np.corrcoef(x)
    expected = (c[0, 1] + c[0, 2] + c[1, 2]) / 3
    assert rho_bar_labels(x) == pytest.approx(expected)


def test_rho_bar_labels_rejects_constant_annotator():
    with pytest.raises(ValueError, match="全同"):
        rho_bar_labels(np.array([[1, 1, 1, 1], [0, 1, 0, 1]], float))


def test_design_effect_and_effective_size():
    assert design_effect(5, 0.0) == pytest.approx(1.0)      # 无相关 ⇒ 无惩罚
    assert effective_size(5, 0.0) == pytest.approx(5.0)
    assert design_effect(5, 1.0) == pytest.approx(5.0)      # 完全相关 ⇒ 只值 1 份
    assert effective_size(5, 1.0) == pytest.approx(1.0)
    # 实测值：9 judge、φ̄=0.5377 ⇒ 设计效应 4.84、n_eff 1.698、k→∞ 上限 1/φ̄ = 1.860
    assert effective_size(9, 0.5377) == pytest.approx(1.698, abs=1e-3)
    assert effective_size(10 ** 7, 0.5377) == pytest.approx(1 / 0.5377, rel=1e-4)
    # 单调递增且被上限夹住
    sizes = [effective_size(k, 0.5377) for k in (9, 18, 32, 100)]
    assert sizes == sorted(sizes) and max(sizes) < 1 / 0.5377


def test_effective_size_limit():
    assert effective_size_limit(0.5) == pytest.approx(2.0)          # 手算：1/0.5
    assert effective_size_limit(1.0) == pytest.approx(1.0)          # 完全相关 ⇒ 上限 1 份
    assert effective_size_limit(0.5377) == pytest.approx(1.860, abs=1e-3)
    assert effective_size(10 ** 7, 0.5377) == pytest.approx(effective_size_limit(0.5377), rel=1e-5)
    for bad in (0.0, -0.1, float("nan")):
        with pytest.raises(ValueError):
            effective_size_limit(bad)


def test_fleiss_icc_hand_computed():
    """全一致 ⇒ ICC = 1。"""
    x = np.array([[0, 1, 0, 1], [0, 1, 0, 1], [0, 1, 0, 1]], float)
    assert fleiss_icc(x) == pytest.approx(1.0)


def test_fleiss_icc_same_order_as_rho_bar():
    """随机相关结构下，ICC 与逐对 Pearson 同量级（实测四组差 < 0.02）。"""
    rng = np.random.default_rng(7)
    n = 3000
    latent = rng.random(n) < 0.6
    for flip in (0.05, 0.2, 0.35):
        x = np.array([np.where(rng.random(n) < flip, ~latent, latent).astype(float)
                      for _ in range(5)])
        assert fleiss_icc(x) == pytest.approx(rho_bar_labels(x), abs=0.05)


def test_fleiss_icc_rejects_non_binary():
    with pytest.raises(ValueError, match="0/1"):
        fleiss_icc(np.array([[0, 2], [1, 0]], float))


# ==================== 2. 与移植源逐位相等（证明移植未改口径）====================
@pytest.mark.skipif(_prior() is None, reason="前作源码不在本机，跳过逐位比对")
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("n_labels", [2, 3])
def test_ported_functions_bit_identical_to_source(seed, n_labels):
    """随机面板上，六个移植函数的输出与前作 formulas.py **逐位相等**。

    这是"移植未改变任何计算口径"这句话的可执行证明；口径一旦被改动，本测试立刻红。
    """
    prior = _prior()
    rng = np.random.default_rng(seed)
    k, n = 6, 120
    idx = rng.integers(0, n_labels, size=(k, n))
    raw = rng.random((n, n_labels)) + 0.05
    human = raw / raw.sum(axis=1, keepdims=True)
    gold = rng.integers(0, n_labels, size=n)

    np.testing.assert_array_equal(onehot_panel(idx, n_labels),
                                  prior.onehot_panel(idx, n_labels))
    np.testing.assert_array_equal(contrast_basis(n_labels),
                                  prior.contrast_basis(n_labels))
    residual = onehot_panel(idx, n_labels) - human[None, :, :]
    g1, c1 = residual_gram(residual)
    g0, c0 = prior.residual_gram(residual)
    np.testing.assert_array_equal(g1, g0)
    np.testing.assert_array_equal(c1, c0)
    assert participation_ratio(c1) == prior.participation_ratio(c0)

    mine, theirs = panel_metrics(idx, human, gold), prior.panel_metrics(idx, human, gold)
    assert set(mine) == set(theirs)
    for field, value in theirs.items():
        if isinstance(value, float):
            assert mine[field] == value, f"{field} 不逐位相等"
        else:
            assert mine[field] == value, f"{field} 不相等"


@pytest.mark.skipif(_prior() is None, reason="前作源码不在本机，跳过逐位比对")
def test_solve_human_equivalent_bit_identical_to_source():
    prior = _prior()
    ms = [2.0, 3.0, 4.0, 8.0, 16.0]
    ys = [1.4, 2.1, 2.9, 5.5, 10.2]
    for target in (1.0, 1.4, 2.0, 2.9, 7.0, 10.2, 99.0):
        assert solve_human_equivalent(ms, ys, target) == prior.solve_human_equivalent(ms, ys, target)


# ============================== 3. 退化情形 ==============================
def test_residual_gram_rejects_bad_shapes():
    with pytest.raises(ValueError, match="三维"):
        residual_gram(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="三维"):
        residual_gram(np.full((2, 2, 2), np.nan))


def test_onehot_panel_rejects_bad_input():
    with pytest.raises(ValueError, match="整数二维数组"):
        onehot_panel(np.array([0.5, 1.5]), 2)
    with pytest.raises(ValueError, match="越界"):
        onehot_panel(np.array([[0, 2]]), 2)


def test_panel_metrics_rejects_bad_human_and_gold():
    idx = np.array([[0, 1], [1, 0]])
    with pytest.raises(ValueError, match="和为 1"):
        panel_metrics(idx, np.array([[0.5, 0.2], [0.5, 0.5]]), np.array([0, 1]))
    with pytest.raises(ValueError, match="非负"):
        panel_metrics(idx, np.array([[1.5, -0.5], [0.5, 0.5]]), np.array([0, 1]))
    with pytest.raises(ValueError, match="越界"):
        panel_metrics(idx, np.full((2, 2), 0.5), np.array([0, 9]))
    with pytest.raises(ValueError, match="2 判者"):
        panel_metrics(np.array([[0, 1]]), np.full((2, 2), 0.5), np.array([0, 1]))


def test_panel_metrics_degenerate_human_reference():
    """h 全为 one-hot（人类零分歧）⇒ J = 0 ⇒ ν_MSE 的参照退化，须显式报 status。"""
    idx = np.array([[0, 1, 0], [1, 0, 1]])
    human = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    out = panel_metrics(idx, human, np.array([0, 0, 0]))
    assert out["J"] == pytest.approx(0.0)
    assert out["nu_MSE"] is None
    assert out["nu_MSE_status"] == "undefined_degenerate_human_reference"


def test_effective_size_rejects_too_negative_rho():
    with pytest.raises(ValueError, match="设计效应非正"):
        effective_size(5, -0.3)          # 1 + 4(−0.3) = −0.2


def test_no_silent_nan_anywhere():
    """本模块不允许把退化情形悄悄变成 nan/inf —— 要么报错，要么给 None + status。"""
    idx = np.array([[0, 1, 0, 1], [1, 0, 1, 0], [0, 0, 1, 1]])
    human = np.tile([0.6, 0.4], (4, 1))
    out = panel_metrics(idx, human, np.array([0, 1, 0, 1]))
    for field, value in out.items():
        if isinstance(value, float):
            assert math.isfinite(value), f"{field} 出现了 nan/inf"


