"""`lib.ranking` 单元测试（F3.2 线 B）。手算过程写在各用例注释里。

撰写者：develop agent（线 B）　时间：2026-10-12 12:58
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from lib import formulas as F
from lib import ranking as RK


# ------------------------------------------------------------------ 得分矩阵
def test_score_matrix_drops_tasks_missing_any_model():
    ts = {"A": {"t1": 1.0, "t2": 0.5, "t3": None},
          "B": {"t1": 0.0, "t2": 0.25, "t3": 1.0}}
    X, order = RK.score_matrix(ts, ["A", "B"])
    # t3 在 A 下是 None → 整行剔除；t2/t1 按字典序
    assert order == ["t1", "t2"]
    assert X.tolist() == [[1.0, 0.0], [0.5, 0.25]]
    X2, o2 = RK.score_matrix(ts, ["A", "B"], tasks=["t2"])
    assert o2 == ["t2"] and X2.shape == (1, 2)


def test_score_matrix_empty():
    X, order = RK.score_matrix({"A": {"t1": None}}, ["A"])
    assert order == [] and X.shape == (0, 1)


def test_model_scores_task_equal_weight_and_bootstrap_idx():
    X = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
    # 任务等权平均：A = (1+0.5+0)/3 = 0.5，B = 0.5
    assert RK.model_scores(X).tolist() == [0.5, 0.5]
    # 重抽下标 [0,0,1]：A = (1+1+0.5)/3 = 5/6，B = 1/6
    np.testing.assert_allclose(RK.model_scores(X, np.array([0, 0, 1])), [5 / 6, 1 / 6])
    assert np.isnan(RK.model_scores(X, np.array([], int))).all()


# ------------------------------------------------------------------ 排名
def test_pair_index_and_margins():
    assert RK.pair_index(3) == [(0, 1), (0, 2), (1, 2)]
    # s = (0.9, 0.5, 0.7) → d01 = .4, d02 = .2, d12 = −.2
    np.testing.assert_allclose(RK.pair_margins(np.array([0.9, 0.5, 0.7])), [0.4, 0.2, -0.2])
    assert RK.pair_margins(np.array([0.3])).shape == (0,)
    # 批量：(2, 3) → (2, 3 对)
    assert RK.pair_margins(np.zeros((2, 3))).shape == (2, 3)


def test_pair_margins_float_pseudo_ties_are_zero():
    """多 judge 逐元素平均后的浮点伪并列不能被当成胜负（F3.2 评审 B2）。"""
    # 两个 judge：模型 0/1 在 judge A 下 (0.1, 0.2)、judge B 下 (0.2, 0.1) → 平均后本应都为 0.15
    a = np.array([[0.1, 0.2], [0.2, 0.1]]).mean(axis=0)
    d = RK.pair_margins(a)
    assert d.tolist() == [0.0]
    assert F.flip_stats(d, np.array([1.0]))["tie"] == 1.0
    # 构造一个确实会残留浮点误差的例子：0.1+0.2 与 0.3
    s = np.array([0.1 + 0.2, 0.3])
    assert s[0] - s[1] != 0.0                       # 原始减法残留 ~5.6e-17
    assert RK.pair_margins(s).tolist() == [0.0]
    # 真实的小分差（>= 1 / (判据数 × 任务数) 量级）不受影响
    np.testing.assert_allclose(RK.pair_margins(np.array([0.5, 0.5 - 1e-4])), [1e-4])


def test_ranks_with_ties():
    assert RK.ranks([0.9, 0.5, 0.9]).tolist() == [1.5, 3.0, 1.5]


def test_leaderboard_flip_hand_computed():
    ref = np.array([0.9, 0.7, 0.5, 0.3])        # 排名 A>B>C>D，6 对全有胜负
    test = np.array([0.6, 0.7, 0.5, 0.3])       # A 掉到 B 之后：只有 (A,B) 一对翻转
    r = RK.leaderboard_flip(ref, test)
    assert r["n"] == 6
    assert r["flip"] == pytest.approx(1 / 6)
    assert r["concord"] == pytest.approx(5 / 6)
    assert r["tie"] == 0
    # 无并列时 τ = 1 − 2·flip = 2/3
    assert r["tau"] == pytest.approx(2 / 3)


def test_leaderboard_flip_identity_and_reversal():
    s = np.array([0.1, 0.4, 0.8])
    assert RK.leaderboard_flip(s, s)["flip"] == 0 and RK.leaderboard_flip(s, s)["tau"] == pytest.approx(1)
    r = RK.leaderboard_flip(s, -s)
    assert r["flip"] == 1 and r["tau"] == pytest.approx(-1)


def test_leaderboard_flip_tie_in_test_counts_as_tie_not_flip():
    ref = np.array([0.9, 0.5])
    r = RK.leaderboard_flip(ref, np.array([0.5, 0.5]))
    assert r == {"n": 1, "concord": 0.0, "flip": 0.0, "tie": 1.0, "tau": r["tau"]}


def test_task_pair_flip_unit_level():
    # 2 任务 × 2 模型：任务 1 分差 +1 → +1（一致），任务 2 分差 +0.5 → −0.5（翻转）
    XR = np.array([[1.0, 0.0], [1.0, 0.5]])
    XT = np.array([[1.0, 0.0], [0.5, 1.0]])
    r = RK.task_pair_flip(XR, XT)
    assert r["n"] == 2 and r["flip"] == 0.5
    # 参照打平的单元不进分母
    r2 = RK.task_pair_flip(np.array([[0.5, 0.5], [1.0, 0.0]]), np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert r2["n"] == 1 and r2["flip"] == 1.0


def test_kendall_tau_is_reexport():
    from lib import stats as S
    assert RK.kendall_tau is S.kendall_tau


# ------------------------------------------------------- 超出重跑噪声的检验
def _three_mats(n_tasks: int, flip_test: bool, seed=0):
    """3 个模型、真实差距 0.6 / 0.5 / 0.4；N = R 加小噪声；T 在 flip_test 时把模型 0 拉到最后。"""
    rng = np.random.default_rng(seed)
    base = np.array([0.6, 0.5, 0.4])
    XR = np.clip(base + rng.normal(0, .05, (n_tasks, 3)), 0, 1)
    XN = np.clip(base + rng.normal(0, .05, (n_tasks, 3)), 0, 1)
    shift = np.array([-0.35, 0, 0]) if flip_test else 0
    XT = np.clip(base + shift + rng.normal(0, .05, (n_tasks, 3)), 0, 1)
    return XR, XT, XN


def test_excess_flip_detects_real_rewrite_effect():
    XR, XT, XN = _three_mats(60, flip_test=True)
    r = RK.excess_flip(XR, XT, XN, b=300, n_perm=300, rng=np.random.default_rng(1))
    # 榜单级：T 下模型 0 从第 1 掉到第 3 → (0,1)、(0,2) 两对翻转 = 2/3；N 下 0 翻转
    assert r["flip_test"]["est"] == pytest.approx(2 / 3)
    assert r["flip_noise"]["est"] == 0
    assert r["delta"]["est"] == pytest.approx(2 / 3)
    assert r["delta"]["ci"][0] > 0
    assert r["p_perm"] < 0.01
    assert r["n_tasks"] == 60


def test_excess_flip_null_when_rewrite_equals_rerun():
    XR, XT, XN = _three_mats(60, flip_test=False, seed=3)
    r = RK.excess_flip(XR, XT, XN, level="task", b=300, n_perm=300, rng=np.random.default_rng(2))
    # T 与 N 同分布：Δflip 的 CI 含 0，置换 p 不显著
    lo, hi = r["delta"]["ci"]
    assert lo <= 0 <= hi
    assert r["p_perm"] > 0.05


def test_excess_flip_exact_when_T_equals_N():
    XR, XT, _ = _three_mats(20, flip_test=True)
    r = RK.excess_flip(XR, XT, XT.copy(), b=50, n_perm=50, rng=np.random.default_rng(0))
    # T ≡ N：Δflip 恒 0，每次置换都 ≥ 0 → p = 1
    assert r["delta"]["est"] == 0 and r["delta"]["ci"] == [0.0, 0.0]
    assert r["p_perm"] == 1.0


def test_tau_shift_hand_computed():
    # 4 模型、1 个任务（bootstrap 只能重抽这一行 → CI 退化为点）
    XR = np.array([[0.9, 0.7, 0.5, 0.3]])
    XT = np.array([[0.6, 0.7, 0.5, 0.3]])      # 一对翻转 → τ = 2/3
    XN = XR.copy()                              # 重跑不变 → τ = 1
    r = RK.tau_shift(XR, XT, XN, b=20, rng=np.random.default_rng(0))
    assert r["tau_test"]["est"] == pytest.approx(2 / 3)
    assert r["tau_noise"]["est"] == pytest.approx(1)
    assert r["delta"]["est"] == pytest.approx(-1 / 3)
    np.testing.assert_allclose(r["delta"]["ci"], [-1 / 3, -1 / 3])
    assert RK.tau_shift(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)))["n_tasks"] == 0


def test_excess_flip_shape_and_level_checks():
    with pytest.raises(ValueError):
        RK.excess_flip(np.zeros((3, 2)), np.zeros((3, 2)), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        RK.excess_flip(np.zeros((3, 2)), np.zeros((3, 2)), np.zeros((3, 2)), level="bogus")
    r = RK.excess_flip(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 2)))
    assert r["n_tasks"] == 0 and np.isnan(r["p_perm"])


# ------------------------------------------------------------------ 人类锚点
@pytest.mark.parametrize("a,b,exp", [(0.2, 0.1, True), (0.2, -0.1, False), (-0.3, -0.01, True),
                                     (0.0, 0.1, None), (None, 0.1, None), (float("nan"), 1, None)])
def test_sign_agree(a, b, exp):
    assert RK.sign_agree(a, b) == exp


# ------------------------------------------------------------------ 读判定
def test_load_verdicts_by_sample_splits_samples_and_redo_overrides(tmp_path):
    rows = [
        {"key": "k0", "item_id": "x__m", "sample_idx": 0, "status": "ok", "verdict": "MET"},
        {"key": "k1", "item_id": "x__m", "sample_idx": 1, "status": "error", "verdict": None},
        {"key": "k1", "item_id": "x__m", "sample_idx": 1, "status": "ok", "verdict": "UNMET"},   # redo 覆盖
        {"key": "k2", "item_id": "y__m", "sample_idx": 0, "status": "ok", "verdict": "MET"},
        {"key": "k2", "item_id": "y__m", "sample_idx": 0, "status": "invalid", "verdict": None},  # 后写失败 → 丢
    ]
    p = tmp_path / "results.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"half', encoding="utf-8")
    out = RK.load_verdicts_by_sample(p)
    assert out == {0: {"x__m": "MET"}, 1: {"x__m": "UNMET"}}


# ======================================================================
# F3.2 评审修正新增（develop agent（F3.1/F3.2 评审修正），2026-10-14 16:31）
# ======================================================================
def test_perm_p_plus_one_and_alternative():
    assert RK.perm_p(0, 2000) == pytest.approx(1 / 2001)
    assert RK.perm_p(2000, 2000) == 1.0
    XR, XT, _ = _three_mats(20, flip_test=True)
    r = RK.excess_flip(XR, XT, XT.copy(), b=20, n_perm=30, rng=np.random.default_rng(0), alternative="two-sided")
    assert r["p_perm"] == 1.0 and r["n_ge"] == 30 and r["alternative"] == "two-sided"
    with pytest.raises(ValueError):
        RK.excess_flip(XR, XT, XT, b=5, n_perm=5, alternative="less")


def test_excess_flip_reports_tie_and_per_coverage():
    # 2 模型 1 题：R 有胜负 (1, 0)；T 打平 (.5, .5) → tie_test = 1，flip_test = 0；N = R → tie_noise = 0
    XR = np.array([[1.0, 0.0]])
    XT = np.array([[0.5, 0.5]])
    r = RK.excess_flip(XR, XT, XR.copy(), level="task", b=10, n_perm=10, rng=np.random.default_rng(0))
    assert r["tie_test"] == 1.0 and r["tie_noise"] == 0.0 and r["flip_test"]["est"] == 0.0
    # 覆盖率归一：Δflip = 2/3（见 test_excess_flip_detects_real_rewrite_effect），mean(cov) = 0.5 → 4/3
    XR, XT, XN = _three_mats(60, flip_test=True)
    r = RK.excess_flip(XR, XT, XN, b=50, n_perm=20, rng=np.random.default_rng(1), cov=np.full(60, 0.5))
    assert r["cov_mean"] == 0.5 and r["delta_per_cov"]["est"] == pytest.approx(4 / 3)


def _score_mean(iids, verdicts):
    """测试用聚合分：MET → 1、UNMET → 0 的等权平均；缺判定 → None。"""
    v = [verdicts.get(i) for i in iids]
    return None if any(x is None for x in v) else float(np.mean([x == "MET" for x in v]))


def test_coverage_and_build_rtn_swap_hand_computed():
    gold = {"f1": "g1", "f2": "g2", "f3": "g3", "f4": "g4"}
    var = {"f1": ["m1"], "f3": ["m3"], "fx": ["mx"]}            # fx 不在 gold → 不计
    assert RK.coverage(gold, var) == 0.5
    assert RK.coverage(gold, var, whole=True) == 1.0
    v0 = {"g1": "MET", "g2": "MET", "g3": "UNMET", "g4": "UNMET", "m1": "UNMET", "m3": "MET", "mx": "MET"}
    v1 = {"g1": "UNMET", "g2": "UNMET", "g3": "UNMET", "g4": "UNMET"}
    R, T, N, cov = RK.build_rtn(gold, var, v0, v1, _score_mean)
    # R = (1+1+0+0)/4；T 把 g1→m1(0)、g3→m3(1)：(0+1+1+0)/4；N 只把 g1、g3 换成 v1：(0+1+0+0)/4
    assert (R, T, N, cov) == (0.5, 0.5, 0.25, 0.5)
    # restricted：只含 f1、f3：R = (1+0)/2，T = (0+1)/2，N = (0+0)/2
    assert RK.build_rtn(gold, var, v0, v1, _score_mean, scope="restricted") == (0.5, 0.5, 0.0, 1.0)
    # whole（M5）：T = m1、m3、mx 全部；N = 全部 gold 第 2 遍
    R, T, N, cov = RK.build_rtn(gold, var, v0, v1, _score_mean, whole=True)
    assert (R, T, N, cov) == (0.5, pytest.approx(2 / 3), 0.0, 1.0)
    # 无版本 / 被替换位置缺第 2 遍判定（→ N 未定义）
    assert RK.build_rtn(gold, {}, v0, v1, _score_mean) is None
    assert RK.build_rtn(gold, {"fx": ["mx"]}, v0, v1, _score_mean) is None
    assert RK.build_rtn(gold, var, v0, {"g1": "MET"}, _score_mean)[2] is None
    with pytest.raises(ValueError):
        RK.build_rtn(gold, var, v0, v1, _score_mean, scope="bogus")


def test_ensemble_mats_common_tasks_and_pseudo_tie():
    a = (np.array([[0.1, 0.2], [1.0, 0.0]]), np.zeros((2, 2)), np.zeros((2, 2)), ["t1", "t2"], np.array([.5, .25]))
    b = (np.array([[0.2, 0.1]]), np.ones((1, 2)), np.ones((1, 2)), ["t1"], np.array([.5]))
    XR, XT, XN, o, cov = RK.ensemble_mats({"A": a, "B": b, "C": None})
    assert o == ["t1"] and cov.tolist() == [0.5]
    np.testing.assert_allclose(XR, [[0.15, 0.15]])
    np.testing.assert_allclose(XT, [[0.5, 0.5]])
    assert RK.pair_margins(XR).tolist() == [[0.0]]          # 浮点伪并列 → 0
    assert RK.ensemble_mats({}) is None
    assert len(RK.ensemble_mats({"A": a[:4]})) == 4          # 不给 cov → 4 元组


def test_shift_sd_hand_computed():
    XR = np.zeros((2, 3))
    XT = np.array([[0.1, 0.3, 0.2], [0.1, 0.3, 0.2]])        # 平移 (.1, .3, .2) → 总体 SD = sqrt(2/300)
    assert RK.shift_sd(XR, XT) == pytest.approx(np.sqrt(2 / 300))
    assert RK.shift_sd(XR, XR + 0.4) == pytest.approx(0.0)    # 同向同量 → 0


def test_excess_shift_sd_detects_and_null():
    XR, XT, XN = _three_mats(60, flip_test=True)
    r = RK.excess_shift_sd(XR, XT, XN, b=200, n_perm=200, rng=np.random.default_rng(3))
    assert r["delta"]["est"] > 0.1 and r["delta"]["ci"][0] > 0 and r["p_perm"] < 0.01
    r0 = RK.excess_shift_sd(XR, XT, XT.copy(), b=20, n_perm=20, rng=np.random.default_rng(0))
    assert r0["delta"]["est"] == 0 and r0["p_perm"] == 1.0


def test_version_contrast_identical_and_detects():
    XR, XT, XN = _three_mats(60, flip_test=True)
    _, XT0, XN0 = _three_mats(60, flip_test=False, seed=5)
    # 两版本完全相同 → C ≡ 0，双侧置换每次都 |d| ≥ 0 → p = 1
    r = RK.version_contrast(XR, (XT, XN), (XT, XN), stat="sd", b=20, n_perm=20, rng=np.random.default_rng(0))
    assert r["delta"]["est"] == 0 and r["p_perm"] == 1.0
    # A 有真实写法效应、B 是零效应 → 显著
    r = RK.version_contrast(XR, (XT, XN), (XT0, XN0), stat="flip_lb", b=200, n_perm=200, rng=np.random.default_rng(1))
    assert r["delta"]["est"] == pytest.approx(r["a"]["est"] - r["b"]["est"])
    assert r["a"]["est"] == pytest.approx(2 / 3) and r["p_perm"] < 0.05
    # 覆盖率归一：A 的 cov = 0.5 → A 的超额量翻倍
    r2 = RK.version_contrast(XR, (XT, XN, np.full(60, .5)), (XT0, XN0, np.ones(60)), stat="flip_lb",
                             per_cov=True, b=20, n_perm=20, rng=np.random.default_rng(1))
    assert r2["a"]["est"] == pytest.approx(4 / 3)
    with pytest.raises(ValueError):
        RK.version_contrast(XR, (XT, XN), (XT0, XN0), per_cov=True)
    with pytest.raises(ValueError):
        RK.version_contrast(XR, (XT, XN), (XT0[:5], XN0[:5]))


def test_holm_hand_computed():
    # p 升序 .01, .02, .04 → 3×.01 = .03，max(.03, 2×.02) = .04，max(.04, 1×.04) = .04
    out = RK.holm({"a": 0.04, "b": 0.01, "c": 0.02, "d": float("nan")})
    assert out["b"] == pytest.approx(.03) and out["c"] == pytest.approx(.04) and out["a"] == pytest.approx(.04)
    assert np.isnan(out["d"])
    assert RK.holm({"x": 0.6, "y": 0.7})["x"] == 1.0


def test_pick_subsets_size_and_shared_across_models():
    fam = {"t1": ["a", "b", "c", "d"], "t2": ["x"]}
    d = RK.pick_subsets(fam, 2, 5, np.random.default_rng(0))
    assert len(d) == 5
    assert all(len(x["t1"]) == 2 and set(x["t1"]) <= set(fam["t1"]) and x["t2"] == ["x"] for x in d)
    assert d == RK.pick_subsets(fam, 2, 5, np.random.default_rng(0))       # 同种子可复现


def test_subset_control_identical_control():
    XR, XT, _ = _three_mats(30, flip_test=True)
    C = XT.copy()
    C[0, 1] = np.nan                                # 第 1 行未定义 → 只用 29 行
    r = RK.subset_control(XR, XT, [C, C])
    assert r["n_draw"] == 2 and r["n_tasks_median"] == 29
    assert r["flip_lb"]["ctrl_mean"] == pytest.approx(r["flip_lb"]["test"]) and r["sd"]["frac_ge"] == 1.0


def test_anchor_gap_hand_computed():
    # 配对：d_h = (1, 0, 0, −1)，d_j = (1, 0, 1, 0) → gap = mean(0, 0, 1, 1) = 0.5
    r = RK.anchor_gap([1, 0, 0, -1], [1, 0, 1, 0], ["t1", "t1", "t2", "t2"], b=50, rng=np.random.default_rng(0))
    assert r["gap"]["est"] == 0.5 and r["frac_dh_zero"] == 0.5
    # d_h ≠ 0 的两对：(1,1) 同号、(−1,0) 不同号 → 0.5
    assert r["sign_agree_dh_nonzero"] == 0.5 and r["n_task"] == 2
    assert RK.anchor_gap([], [], [])["n"] == 0


def test_version_contrast_cov_identity_and_holm_family():
    """R4（develop agent（评审复算 R1–R7），2026-10-19，RM-05）：同一组任务上，归一与未归一两侧之比恰为平均覆盖率
    （108 的 cov_common 依此从 json 反推）；Holm 对归一口径 10 个 p 同族校正（手算：升序 .001 .004 … ）。"""
    XR, XT, XN = _three_mats(40, flip_test=True)
    _, XT0, XN0 = _three_mats(40, flip_test=False, seed=5)
    cA, cB = np.linspace(.2, .6, 40), np.full(40, .3)
    r0 = RK.version_contrast(XR, (XT, XN), (XT0, XN0), stat="flip_task", b=10, n_perm=10, rng=np.random.default_rng(2))
    r1 = RK.version_contrast(XR, (XT, XN, cA), (XT0, XN0, cB), stat="flip_task", per_cov=True, b=10, n_perm=10,
                             rng=np.random.default_rng(2))
    assert r0["a"]["est"] / r1["a"]["est"] == pytest.approx(cA.mean())
    assert r1["b"]["est"] == pytest.approx(r0["b"]["est"] / .3)
    p = {"a": .001, "b": .004, "c": .03, "d": .5}
    h = RK.holm(p)
    # 4 × .001 = .004；max(.004, 3 × .004) = .012；max(.012, 2 × .03) = .06；max(.06, .5) = .5
    assert h == pytest.approx({"a": .004, "b": .012, "c": .06, "d": .5})


# ------------------------------------------------- 人类锚点排名对比（F3.7，2026-10-20 develop agent（G11–G16 人类锚点））
def test_item_credit_from_votes():
    assert RK.item_credit_from_votes(["满足", "满足", "不满足"], "positive") == 1.0
    assert RK.item_credit_from_votes(["满足", "满足", "不满足"], "negative") == 0.0
    # 平票 → CANNOT_ASSESS → 0（ca=zero），与极性无关
    assert RK.item_credit_from_votes(["满足", "不满足"], "positive") == 0.0
    assert RK.item_credit_from_votes(["MET", "UNMET"], "negative") == 0.0
    # 票数占比：1 + 1 + 0 + 0（CA）= 2 / 4
    assert RK.item_credit_from_votes(["满足", "满足", "不满足", "无法判定"], "positive", mode="share") == 0.5
    assert RK.item_credit_from_votes([], "positive") is None
    with pytest.raises(ValueError):
        RK.item_credit_from_votes(["满足"], "positive", mode="bad")


def test_max_rank_shift():
    assert RK.max_rank_shift([3, 2, 1], [1, 2, 3]) == 2.0
    # 并列取平均名次：[1.5, 1.5, 3] vs [1.5, 3, 1.5] → 1.5
    assert RK.max_rank_shift([1, 1, 0], [1, 0, 1]) == 1.5
    with pytest.raises(ValueError):
        RK.max_rank_shift([1, 2], [1, 2, 3])


def test_rank_shift_point_reversal():
    XA = np.array([[1.0, 0.5, 0.0]])
    XB = np.array([[0.0, 0.5, 1.0]])
    r = RK.rank_shift_point(XA, XB)
    assert r["tau"] == pytest.approx(-1.0)
    assert r["flip"] == 1.0 and r["maxshift"] == 2.0
    # 得分差 [-1, 0, 1]，总体 SD = sqrt(2/3)
    assert r["sd"] == pytest.approx(np.sqrt(2 / 3))
    assert r["dscore"].tolist() == [-1.0, 0.0, 1.0] and r["dmean"] == 0.0


def test_anchor_rank_shift_identical_human_judge_gives_zero_diff():
    rng = np.random.default_rng(3)
    XA = rng.random((6, 4))
    XB = XA + rng.normal(0, .2, XA.shape)
    r = RK.anchor_rank_shift(XA, XB, XA, XB, b=200, rng=np.random.default_rng(1))
    assert r["n_tasks"] == 6
    for k in ("tau", "flip", "sd", "maxshift"):
        assert r["diff"][k]["est"] == 0.0 and r["diff"][k]["ci"] == [0.0, 0.0]
        assert r["human"][k]["est"] == r["judge"][k]["est"]
    assert r["diff"]["dscore"]["est"] == [0.0] * 4
    with pytest.raises(ValueError):
        RK.anchor_rank_shift(XA, XB, XA[:5], XB, b=10)
    with pytest.raises(ValueError):
        RK.anchor_rank_shift(XA[:1], XB[:1], XA[:1], XB[:1], b=10)


def test_rank_agreement_identity_and_shift():
    X = np.array([[1.0, 0.5, 0.0], [0.8, 0.4, 0.2]])
    r = RK.rank_agreement(X, X + 0.1, b=100, rng=np.random.default_rng(0))
    assert r["tau"]["est"] == pytest.approx(1.0) and r["rho"]["est"] == pytest.approx(1.0)
    assert r["dmean"]["est"] == pytest.approx(0.1) and r["dmean"]["ci"] == pytest.approx([0.1, 0.1])
    with pytest.raises(ValueError):
        RK.rank_agreement(X[:1], X[:1])


def test_rank_shift_perm_null_and_consistent_shift():
    rng = np.random.default_rng(0)
    X = rng.random((8, 3))
    # 任务内加同一常数（池松紧差）：排序与跨模型 SD 都不变 → sd = 0、τ = 1，p = 1
    r = RK.rank_shift_perm(X, X + 0.2, n_perm=200, rng=np.random.default_rng(0))
    assert r["sd"]["obs"] == pytest.approx(0.0, abs=1e-12) and r["sd"]["p"] == 1.0 and r["tau"]["p"] == 1.0
    # 每个任务都加同一个"版本 × 模型"平移 δ = (+.3, 0, −.3)：互换 w 比例的任务后平移缩成 (1 − 2w)·δ，
    # 只有全不换 / 全换（2/256）能达到观测 SD → p ≈ (1 + 2/256·n_perm)/(1 + n_perm)，远小于 .05
    r2 = RK.rank_shift_perm(X, X + np.array([.3, 0, -.3]), n_perm=400, rng=np.random.default_rng(0))
    assert r2["sd"]["obs"] == pytest.approx(np.std([.3, 0, -.3]))
    assert r2["sd"]["p"] < 0.05
    with pytest.raises(ValueError):
        RK.rank_shift_perm(X[:1], X[:1])


def test_mean_score_ties_do_not_depend_on_column_order():
    # 人工 gold 的分子。两组共四个并列对，其余 24 对与评委同向。
    h = np.array([128, 128, 124, 124, 134, 124, 120, 106]) / 174
    j = np.array([538, 516, 502, 512, 551, 503, 491, 432]) / 696
    h[0] = np.nextafter(h[0], 0)
    h[3] = np.nextafter(h[3], 0)
    h[5] = np.nextafter(h[5], 1)
    raw = h.copy()
    for k in [np.arange(8), np.arange(8)[::-1]]:
        assert RK.leaderboard_flip(h[k], j[k])["tau"] == pytest.approx(np.sqrt(24 / 28))
        X, Y = np.tile(h[k], (2, 1)), np.tile(j[k], (2, 1))
        assert RK.rank_agreement(X, Y, b=3)["tau"]["est"] == pytest.approx(np.sqrt(24 / 28))
        assert RK.rank_shift_point(X, Y)["tau"] == pytest.approx(np.sqrt(24 / 28))
        assert RK.tau_shift(X, Y, Y, b=3)["tau_test"]["est"] == pytest.approx(np.sqrt(24 / 28))
        np.testing.assert_array_equal(RK.rank_shift_point(X, Y)["dscore"], j[k] - h[k])
    np.testing.assert_array_equal(h, raw)
    np.testing.assert_array_equal(RK.ranks(h), [2.5, 2.5, 5, 5, 1, 5, 7, 8])


def test_tie_group_has_bounded_diameter():
    # 严格小于容差，不能沿相邻分数传递到整个链，缺失值保持不变。
    x = np.array([1.5, 0, 0.75, 1.0]) * RK.TIE_TOL
    np.testing.assert_array_equal(RK.ranks(x), [1.5, 3.5, 3.5, 1.5])
    np.testing.assert_array_equal(RK.ranks([0.0, RK.TIE_TOL]), [2, 1])
    assert np.isnan(RK._rank_values([float("nan")])[0])
    assert np.isnan(RK.leaderboard_flip([0, 1e-16], [1, 0])["tau"])


def test_ties_affect_only_rank_statistics():
    x = np.tile([0.1 + 0.2, 0.3, 0.2, 0.1], (2, 1))
    y = np.tile([0.3, 0.3, 0.2, 0.1], (2, 1))
    assert RK.rank_agreement(x, y, b=3)["rho"]["est"] == pytest.approx(1)
    obs = RK.rank_shift_point(x, y)
    assert obs["maxshift"] == 0
    assert obs["dmean"] == (y[0] - x[0]).mean() != 0
    assert obs["sd"] > 0
