"""数学家第五轮复审复算 R16（v0.9 复审 v2 / v4）新增函数的手算单测。

撰写者：develop agent（数学家第五轮复审复算）　时间：2026-10-20 22:10
覆盖：identifiability.coin_band_disagreement / calibrate_response_family（d1_fn、|D1 − 目标| 校验）/ shape_basis / shape_q_grid /
shape_functional / shape_combine / shape_eval / shape_constraint_violation / shape_free_bound / shape_free_ratio_bound。
确界的核心检查：小问题上与值格点穷举对照——穷举值 ≤ 严格上界、可行值 ≥ 穷举值 − 格点分辨率；无约束时与闭式端点解一致。
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy import integrate
from scipy.stats import beta as Bd, binom

from lib import identifiability as I

A0, B0 = .8, .15


# ---------------------------------------------------------------- v4：硬币带族闭式
@pytest.mark.parametrize("c", [0.0, 0.07, 0.23, 0.41])
def test_coin_band_closed_form_matches_quad(c):
    k, m = np.array([5., 0., 4., 1., 3.]), np.full(5, 5.)
    got = I.coin_band_disagreement(k, m, A0, B0, c)
    ref = []
    for kk, mm in zip(k, m):
        a, b = A0 + kk, B0 + mm - kk
        eg = integrate.quad(lambda q: I.coin_band_response(q, c) * Bd.pdf(q, a, b), 0, 1,
                            points=[.5 - c, .5, .5 + c], limit=200, epsabs=1e-13)[0]
        o = float(kk / mm > .5)
        ref.append(o * (1 - eg) + (1 - o) * eg)
    assert got == pytest.approx(np.mean(ref), abs=1e-9)
    if c == 0.0:                                         # c = 0：E g = P(q > ½)
        p = 1 - Bd.cdf(.5, A0 + k, B0 + m - k)
        o = (k / m > .5).astype(float)
        assert got == pytest.approx(np.mean(o * (1 - p) + (1 - o) * p), abs=1e-12)


def test_calibrate_response_family_checks_residual():
    """v4：固定节点下硬币带族的 D1(c) 是阶梯函数，brentq 停在跳跃点；新版只在 |D1 − 目标| ≤ tol 时置 ok，闭式 d1_fn 可精确复现。"""
    k, m = np.array([5., 5., 4., 1., 3., 2.]), np.full(6, 5.)
    grid = np.linspace(0.01, 0.49, 400)
    d1q = np.array([I.response_family_disagreement(k, m, A0, B0, lambda q, c=c: I.coin_band_response(q, c), (1,), "seg:4")[1] for c in grid])
    jumps = np.flatnonzero(np.abs(np.diff(d1q)) > 1e-4)
    assert len(jumps) > 0                                # 阶梯
    tgt = 0.5 * (d1q[jumps[0]] + d1q[jumps[0] + 1])      # 落在一个跳跃里
    r = I.calibrate_response_family(k, m, A0, B0, I.coin_band_response, tgt, (0.0, 0.5), "seg:4")
    assert not r["ok"] and abs(r["d1"] - tgt) > 1e-7
    rc = I.calibrate_response_family(k, m, A0, B0, I.coin_band_response, tgt, (0.0, 0.5),
                                     d1_fn=lambda c: I.coin_band_disagreement(k, m, A0, B0, c))
    assert rc["ok"] and abs(rc["d1"] - tgt) <= 1e-7


# ---------------------------------------------------------------- v2：基函数、网格、泛函
def test_shape_basis_values_and_derivs():
    x = np.linspace(0.01, 0.99, 37)
    B = I.shape_basis(x)
    assert np.allclose(B[0], x) and np.allclose(B[1], x ** 2) and np.allclose(B[2], (1 - x) ** 2)
    for i, K in enumerate((3, 5, 7, 9)):
        assert np.allclose(B[3 + i], binom.sf((K - 1) // 2, K, x), atol=1e-13)
    h = 1e-6
    fd = (I.shape_basis(x + h) - I.shape_basis(x - h)) / (2 * h)
    assert np.allclose(I.shape_basis(x, 1), fd, atol=1e-6)


def test_shape_q_grid_rows_and_nesting():
    ab = [(A0 + 5, B0), (A0, B0 + 5), (A0 + 3, B0 + 2)]
    g1, g2 = I.shape_q_grid(ab, 10, 20), I.shape_q_grid(ab, 20, 40)
    for g in (g1, g2):
        assert np.allclose(g["M"].sum(1), 1) and (g["M"] >= 0).all()
        assert g["upper"].sum() + (~g["upper"]).sum() == g["M"].shape[1]
        e = g["q_edges"]
        lo = e[: (~g["upper"]).sum() + 1]
        assert np.allclose(g["M"][2, : len(lo) - 1], np.diff(Bd.cdf(lo, *ab[2])), atol=1e-12)
    assert set(np.round(g1["q_edges"], 12)) <= set(np.round(g2["q_edges"], 12))      # 嵌套
    ex = I.shape_q_grid(ab, 10, 20, extra=[0.123, 0.876])
    assert np.isclose(ex["q_edges"], 0.123).any() and np.isclose(ex["q_edges"], 0.876).any()


def _small():
    ab = [(A0 + 5, B0), (A0, B0 + 5)]
    G = I.shape_q_grid(ab, 3, 4)
    o, w = np.array([1., 0.]), np.array([.8, .2])
    return ab, G, o, w


def test_shape_functional_matches_direct_and_family():
    ab, G, o, w = _small()
    S = G["M"].shape[1]
    rng = np.random.default_rng(0)
    g = np.sort(rng.uniform(0, 1, S))
    g = np.where(G["upper"], np.maximum(g, .5), np.minimum(g, .5))
    for K in (1, 3, 9):
        f = I.shape_functional(o, w, K)
        T = binom.sf((K - 1) // 2, K, g)
        direct = sum(w[u] * (o[u] - (2 * o[u] - 1) * (G["M"][u] @ T)) for u in range(2))
        assert I.shape_eval(f, G["M"], g) == pytest.approx(direct, abs=1e-13)
    co = I.shape_functional(o, w, kind="coerr")
    assert I.shape_eval(co, G["M"], g) == pytest.approx(sum(w[u] * (G["M"][u] @ (g - o[u]) ** 2) for u in range(2)), abs=1e-13)
    f = I.shape_combine((2.0, I.shape_functional(o, w, 1)), (-1.0, I.shape_functional(o, w, 9)))
    assert I.shape_eval(f, G["M"], g) == pytest.approx(2 * I.shape_eval(I.shape_functional(o, w, 1), G["M"], g)
                                                       - I.shape_eval(I.shape_functional(o, w, 9), G["M"], g), abs=1e-13)


def test_shape_functional_converges_to_family_on_fine_grid():
    """细网格上 logit 曲线的阶梯近似 → `response_family_disagreement`（同一 D_K 定义）。"""
    k, m = np.array([5., 0.]), np.full(2, 5.)
    ab = [(A0 + 5, B0), (A0, B0 + 5)]
    G = I.shape_q_grid(ab, 400, 4000)
    e = G["q_edges"]
    qm = np.sqrt(np.maximum(e[:-1], 1e-300) * e[1:])
    qm = np.where(G["upper"], 1 - np.sqrt(np.maximum(1 - e[1:], 1e-300) * (1 - e[:-1])), qm)
    g = I.logit_slope_response(qm, 1.3)
    ref = I.response_family_disagreement(k, m, A0, B0, lambda q: I.logit_slope_response(q, 1.3), (1, 9), "seg:12")
    for K in (1, 9):
        assert I.shape_eval(I.shape_functional(np.array([1., 0.]), np.array([.5, .5]), K), G["M"], g) == pytest.approx(ref[K], abs=2e-4)


# ---------------------------------------------------------------- v2：确界（分支定界）
def test_bound_unconstrained_closed_form():
    """单个 o = 1 组、无分层约束：D_K = 1 − E T_K(g)。inf 取 g = ½（q < ½）、1（q > ½）⇒ ½P(q < ½)；sup 取 g = 0、½ ⇒ 1 − ½P(q > ½)。
    两者都与 K 无关（T_K(0) = 0、T_K(½) = ½、T_K(1) = 1），且 inf 是凸规划（根结点即收敛）。"""
    a, b = A0 + 5, B0
    G = I.shape_q_grid([(a, b)], 6, 8)
    p_lo = Bd.cdf(.5, a, b)
    for K in (1, 5, 9):
        f = I.shape_functional(np.array([1.]), np.array([1.]), K)
        lo = I.shape_free_bound(G, f, [], -1, tol=1e-10)
        hi = I.shape_free_bound(G, f, [], 1, tol=1e-10)
        assert lo["lo"] == pytest.approx(.5 * p_lo, abs=1e-9) and lo["hi"] == pytest.approx(.5 * p_lo, abs=1e-9)
        assert hi["hi"] == pytest.approx(1 - .5 * (1 - p_lo), abs=1e-9) and hi["lo"] == pytest.approx(1 - .5 * (1 - p_lo), abs=1e-9)


def _lattice(G, step):
    """值格点上全部单调同侧阶梯函数（穷举）。"""
    S = G["M"].shape[1]
    nlo, nup = int((~G["upper"]).sum()), int(G["upper"].sum())
    vl, vu = np.arange(0, .5 + 1e-12, step), np.arange(.5, 1 + 1e-12, step)
    out = []
    for a in itertools.combinations_with_replacement(vl, nlo):
        for b in itertools.combinations_with_replacement(vu, nup):
            out.append(np.r_[a, b])
    return np.array(out).reshape(-1, S)


def _ev(f, G, L):
    """格点矩阵 L（n, S）上的 Φ（向量化 `shape_eval`）。"""
    C = f[1].T @ G["M"]
    return f[0] + np.einsum("rs,rns->n", C, I.shape_basis(L))


@pytest.mark.parametrize("K", [5, 9])
def test_bound_vs_lattice_with_strata_box(K):
    """两组后验（o = 1 / 0）、一条区间约束（单 judge 不一致率 ∈ [lo, hi]）：穷举格点 ⊂ 阶梯函数类 ⇒ 穷举极值 ∈ [可行值 − 分辨率, 上界]。"""
    ab, G, o, w = _small()
    f = I.shape_functional(o, w, K)
    d1 = I.shape_functional(o, w, 1)
    L = _lattice(G, 1 / 16)
    D1 = _ev(d1, G, L)
    cons = [(d1, .06, .09)]
    ok = (D1 >= .06) & (D1 <= .09)
    assert ok.sum() > 10
    vals = _ev(f, G, L[ok])
    for sense in (1, -1):
        r = I.shape_free_bound(G, f, cons, sense, tol=1e-9)
        assert r["status"] == "optimal" and r["viol"] <= 1e-8
        assert I.shape_eval(f, G["M"], r["g"]) == pytest.approx(r["lo"] if sense == 1 else r["hi"], abs=1e-12)
        if sense == 1:
            assert vals.max() <= r["hi"] + 1e-10 and r["lo"] >= vals.max() - 5e-3
        else:
            assert vals.min() >= r["lo"] - 1e-10 and r["hi"] <= vals.min() + 5e-3
        assert r["hi"] - r["lo"] <= 1e-9


def test_bound_equality_constraint_and_infeasible():
    ab, G, o, w = _small()
    d1, d9 = I.shape_functional(o, w, 1), I.shape_functional(o, w, 9)
    r = I.shape_free_bound(G, d9, [(d1, .07, .07)], 1, tol=1e-9)
    assert abs(I.shape_eval(d1, G["M"], r["g"]) - .07) <= 1e-8 and r["lo"] <= r["hi"] + 1e-15
    inf = I.shape_free_bound(G, d9, [(d1, .07, .07)], -1, tol=1e-9)
    assert inf["lo"] <= inf["hi"] <= r["lo"]                     # inf ≤ sup
    bad = I.shape_free_bound(G, d9, [(d1, .9, .9)], 1)            # D1 ≤ ½ 恒成立（同侧）⇒ 不可行
    assert bad["status"] == "infeasible" and np.isnan(bad["lo"])
    with pytest.raises(ValueError):
        I.shape_free_bound(G, d9, [(d9, .0, .1)], 1)              # 约束须线性


def test_ratio_bound_vs_lattice():
    """消除比例 (D1 − D9)/D1 与再降比例 (D5 − D9)/D5 的 inf / sup：穷举格点极值落在区间内（区间严格，与是否收敛无关）；
    消除比例在小问题上收敛到 rtol，再降比例只限结点数（D5 可很小，证书 U/D_min 收敛慢），只检查包含关系。"""
    ab, G, o, w = _small()
    d1, d5, d9 = (I.shape_functional(o, w, K) for K in (1, 5, 9))
    cons = [(d1, .06, .09)]
    L = _lattice(G, 1 / 16)
    D = {K: _ev(f, G, L) for K, f in ((1, d1), (5, d5), (9, d9))}
    ok = (D[1] >= .06) & (D[1] <= .09)
    cases = ((I.shape_combine((1, d1), (-1, d9)), d1, 1 - D[9] / D[1], True), (I.shape_combine((1, d5), (-1, d9)), d5, 1 - D[9] / D[5], False))
    for N, Dn, rat, tight in cases:
        for sense in (1, -1):
            r = I.shape_free_ratio_bound(G, N, Dn, cons, sense, rtol=1e-6, tol=1e-10, max_nodes=200 if not tight else 5000, time_limit=10 if tight else 1,
                                         iters=40 if tight else 3)
            v = I.shape_eval(N, G["M"], r["g"]) / I.shape_eval(Dn, G["M"], r["g"])
            assert I.shape_constraint_violation(G, cons, r["g"]) <= 1e-8
            assert v == pytest.approx(r["lo"] if sense == 1 else r["hi"], abs=1e-10)
            assert r["lo"] <= r["hi"] + 1e-12
            if sense == 1:
                assert rat[ok].max() <= r["hi"] + 1e-8                   # 严格一侧
                assert not tight or r["lo"] >= rat[ok].max() - .05       # 可行一侧（只在收敛时有意义）
            else:
                assert rat[ok].min() >= r["lo"] - 1e-8
                assert not tight or r["hi"] <= rat[ok].min() + .05
            if tight:
                assert r["hi"] - r["lo"] <= 1e-5
