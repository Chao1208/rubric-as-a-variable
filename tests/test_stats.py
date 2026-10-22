"""`lib.stats` 单元测试。手算过程写在各用例注释里。

撰写者：develop agent　时间：2026-09-10 18:52
"""
from __future__ import annotations

import math
import random

import numpy as np
import pytest

from lib import stats as S


# ---------------------------------------------------------------- 簇的构造
def test_build_clusters_order_matters():
    keys = ["t2", "t1", "t2", "t1", "t3"]
    first = S.build_clusters(keys)                       # 47 的 defaultdict 顺序
    srt = S.build_clusters(keys, order="sorted")         # 37/36/48 的 np.unique 顺序
    assert [list(c) for c in first] == [[0, 2], [1, 3], [4]]
    assert [list(c) for c in srt] == [[1, 3], [0, 2], [4]]
    # 同一串随机整数在两种顺序下选中的簇不同 → CI 会不同，这正是必须显式区分的原因
    assert [list(c) for c in first] != [list(c) for c in srt]


def test_build_clusters_rejects_bad_order():
    with pytest.raises(ValueError):
        S.build_clusters(["a"], order="random")


# ------------------------------------------------------------- bootstrap
def test_bootstrap_mean_ci_degenerate_input_is_exact():
    # 全同值：任何重抽的均值都是 3.0 → CI 退化为 (3,3)
    lo, hi = S.bootstrap_mean_ci([3.0] * 20, b=50, rng=np.random.default_rng(0))
    assert (lo, hi) == (3.0, 3.0)


def test_bootstrap_mean_ci_empty_and_single():
    assert all(np.isnan(v) for v in S.bootstrap_mean_ci([]))
    lo, hi = S.bootstrap_mean_ci([7.0], b=10, rng=np.random.default_rng(1))
    assert (lo, hi) == (7.0, 7.0)


def test_bootstrap_mean_ci_brackets_the_mean_and_is_reproducible():
    v = list(range(100))
    a = S.bootstrap_mean_ci(v, b=500, rng=np.random.default_rng(20260909))
    b = S.bootstrap_mean_ci(v, b=500, rng=np.random.default_rng(20260909))
    assert a == b                                       # 同种子逐位一致
    assert a[0] < np.mean(v) < a[1]


def test_bootstrap_mean_ci_single_cluster_is_exact():
    # 一个簇 → 每次重抽都取到全部行 → CI = 均值
    lo, hi = S.bootstrap_mean_ci([1.0, 2.0, 3.0], ["t"] * 3, b=20,
                                 rng=np.random.default_rng(0))
    assert lo == hi == pytest.approx(2.0)


def test_bootstrap_mean_ci_cluster_order_changes_ci():
    vals = [0.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    keys = ["b", "b", "a", "a", "c", "c"]
    s = S.bootstrap_mean_ci(vals, keys, b=200, rng=np.random.default_rng(7),
                            cluster_order="sorted")
    f = S.bootstrap_mean_ci(vals, keys, b=200, rng=np.random.default_rng(7),
                            cluster_order="first_seen")
    assert s != f


def test_bootstrap_stat_ci_omits_nan():
    clusters = [np.array([0, 1]), np.array([2])]
    # stat 在只抽到第二个簇时返回 NaN；nan_policy="omit" 应忽略它而不是整体变 NaN
    def stat(idx):
        return float("nan") if set(idx.tolist()) == {2} else 1.0
    lo, hi = S.bootstrap_stat_ci(clusters, stat, b=200, rng=np.random.default_rng(3))
    assert (lo, hi) == (1.0, 1.0)
    assert all(np.isnan(v) for v in S.bootstrap_stat_ci([], stat, b=5))


def test_bootstrap_ci_py_index_quantile_is_exact_for_constant_fn():
    lo, hi = S.bootstrap_ci_py([1, 2, 3], lambda s: 0.5, n_boot=1000,
                               rng=random.Random(0))
    assert (lo, hi) == (0.5, 0.5)


def test_bootstrap_ci_py_reproducible_and_brackets_mean():
    items = list(range(50))
    fn = lambda s: sum(s) / len(s)                      # noqa: E731
    a = S.bootstrap_ci_py(items, fn, n_boot=400, rng=random.Random(20260909))
    b = S.bootstrap_ci_py(items, fn, n_boot=400, rng=random.Random(20260909))
    assert a == b
    assert a[0] < 24.5 < a[1]


def test_bootstrap_ci_py_index_vs_interp_differ():
    items = list(range(50))
    fn = lambda s: sum(s) / len(s)                      # noqa: E731
    idx = S.bootstrap_ci_py(items, fn, n_boot=400, rng=random.Random(1))
    itp = S.bootstrap_ci_py(items, fn, n_boot=400, rng=random.Random(1),
                            quantile="interp")
    assert idx != itp                                   # 取下标 vs 线性插值
    with pytest.raises(ValueError):
        S.bootstrap_ci_py(items, fn, quantile="bca")


def test_bootstrap_ci_py_drop_none_and_empty():
    assert all(np.isnan(v) for v in S.bootstrap_ci_py([], lambda s: 1.0))
    out = S.bootstrap_ci_py([1, 2], lambda s: None, n_boot=10,
                            rng=random.Random(0), drop_none=True)
    assert all(np.isnan(v) for v in out)


# ---------------------------------------------------- Kish n_eff 与面板一致性
def test_kish_neff_reproduces_paper_number():
    # arXiv:2605.29800 ChaosNLI-MNLI 主结果：k=9, phē=0.391 → n_eff=2.18
    # 手算 9 / (1 + 8*0.391) = 9 / 4.128 = 2.18023...
    assert S.kish_neff(9, 0.391) == pytest.approx(2.18023, abs=1e-5)


def test_kish_neff_edge_cases():
    assert S.kish_neff(5, 0.0) == 5.0                   # 完全独立 → n_eff = k
    assert S.kish_neff(5, 1.0) == 1.0                   # 完全相关 → n_eff = 1
    assert S.kish_neff(2, -1.0) == float("inf")         # 分母为 0（见裁决项 D1）


def test_pairwise_phi_hand_computed():
    # 行 0 与 1 完全相同 → phi=+1；行 2 是行 0 的取反 → phi=−1（两对）
    # 手算均值 = (1 + (−1) + (−1)) / 3 = −1/3
    E = np.array([[1, 0, 1, 0], [1, 0, 1, 0], [0, 1, 0, 1]])
    pb, vals = S.pairwise_phi(E)
    assert sorted(round(v, 10) for v in vals) == [-1.0, -1.0, 1.0]
    assert pb == pytest.approx(-1 / 3)


def test_pairwise_phi_skips_constant_rows():
    E = np.array([[1, 1, 1, 1], [1, 0, 1, 0]])          # 行 0 全对 → phi 无定义
    pb, vals = S.pairwise_phi(E)
    assert vals == [] and np.isnan(pb)


def test_eigen_neff():
    # 两行完全相同 → 相关矩阵 [[1,1],[1,1]]，λ_max = 2 → n_eff = 2/2 = 1
    E = np.array([[1, 0, 1, 0], [1, 0, 1, 0]])
    assert S.eigen_neff(E) == pytest.approx(1.0)
    assert S.eigen_neff(np.array([[1, 1], [1, 0]])) is None      # 有效行不足 2


# ------------------------------------------------------------ 一致性系数
def test_cohen_kappa_hand_computed():
    # 混淆表 AA=20, AB=5, BA=10, BB=15，n=50
    # p_o = (20+15)/50 = 0.7
    # 边际：rater1 A=25 B=25；rater2 A=30 B=20
    # p_e = (25*30 + 25*20) / 50^2 = 1250/2500 = 0.5
    # κ = (0.7 − 0.5) / (1 − 0.5) = 0.4
    pairs = [("A", "A")] * 20 + [("A", "B")] * 5 + [("B", "A")] * 10 + [("B", "B")] * 15
    assert S.cohen_kappa(pairs) == pytest.approx(0.4)


def test_cohen_kappa_edge_cases():
    assert np.isnan(S.cohen_kappa([]))
    # 单一类别：p_o = 1 且 p_e = 1 → κ 无定义
    assert np.isnan(S.cohen_kappa([("A", "A")] * 5))


def test_krippendorff_alpha_perfect_and_worst():
    # 完全一致：D_o = 0 → α = 1
    assert S.krippendorff_alpha_nominal([["a", "a"], ["b", "b"]]) == pytest.approx(1.0)
    # 2 单元 × 2 评分者完全不一致：手算 o[(a,b)]=o[(b,a)]=2，n_c[a]=n_c[b]=2，n=4
    #   D_o = 4；D_e = 2*2/3 + 2*2/3 = 8/3；α = 1 − 4/(8/3) = −0.5
    assert S.krippendorff_alpha_nominal([["a", "b"], ["b", "a"]]) == pytest.approx(-0.5)


def test_krippendorff_alpha_returns_none_on_degenerate_input():
    assert S.krippendorff_alpha_nominal([]) is None
    assert S.krippendorff_alpha_nominal([["a"], ["b"]]) is None     # 每单元只 1 人
    assert S.krippendorff_alpha_nominal([["a", "a"]]) is None       # 只有一个类别 → D_e = 0


def test_kendall_tau():
    assert S.kendall_tau([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
    assert S.kendall_tau([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert np.isnan(S.kendall_tau([1], [1]))


# --------------------------------------------------------------- TV 与错误率
def test_tv_2class_hand_computed():
    # p=(0.6,0.4), q=(0.2,0.8) → TV = ½(0.4+0.4) = 0.4
    assert S.tv_2class(0.6, 0.2) == pytest.approx(0.4)
    assert S.tv_2class(0.5, 0.5) == 0.0


def test_conditional_error_rates_hand_computed():
    # correct = [T,T,F,F,F]，mask（人类 5/5）= [T,T,T,F,F]
    # mask 内 3 条、错 1 条 → err_in = 1/3
    # mask 外 2 条、错 2 条 → err_out = 1.0
    # diff = 2/3，rr = 1.0 / (1/3) = 3.0
    out = S.conditional_error_rates([True, True, False, False, False],
                                    [True, True, True, False, False])
    assert out["err_in"] == pytest.approx(1 / 3)
    assert out["err_out"] == pytest.approx(1.0)
    assert out["diff"] == pytest.approx(2 / 3)
    assert out["rr"] == pytest.approx(3.0)
    assert (out["n_in"], out["n_out"]) == (3, 2)


def test_conditional_error_rates_zero_division_and_empty_side():
    out = S.conditional_error_rates([True, True, False], [True, True, False])
    assert out["err_in"] == 0.0 and np.isnan(out["rr"])     # err_in = 0 → RR 无定义
    out2 = S.conditional_error_rates([True, False], [True, True])
    assert np.isnan(out2["err_out"])                        # mask 外无样本


# ------------------------------------------------------- 召回 / balanced acc
PAIRS = [("满足", "满足"), ("满足", "不满足"), ("不满足", "不满足")]


def test_two_class_recall_and_balanced_accuracy_hand_computed():
    # 真值"满足" 2 条、判对 1 条 → R=0.5；真值"不满足" 1 条、判对 1 条 → R=1.0
    # balanced acc = (0.5 + 1.0)/2 = 0.75；accuracy = 2/3
    rec = S.two_class_recall(PAIRS, ("满足", "不满足"))
    assert rec == {"满足": 0.5, "不满足": 1.0}
    assert S.balanced_accuracy(PAIRS, ("满足", "不满足")) == pytest.approx(0.75)
    assert S.accuracy(PAIRS) == pytest.approx(2 / 3)


def test_balanced_accuracy_nan_policies_differ_on_missing_class():
    only_pos = [("满足", "满足"), ("满足", "不满足")]           # "不满足" 一条都没有
    assert np.isnan(S.balanced_accuracy(only_pos, ("满足", "不满足")))
    assert S.balanced_accuracy(only_pos, ("满足", "不满足"),
                               nan_policy="omit") == pytest.approx(0.5)


def test_accuracy_and_recall_empty():
    assert np.isnan(S.accuracy([]))
    assert np.isnan(S.two_class_recall([], ("满足",))["满足"])


# ------------------------------------------------------ 重测不一致率（37 口径）
def test_discordance_hand_computed():
    # ["MET","MET","UNMET"]：3 对中 (0,2) 与 (1,2) 不一致 → 2/3
    assert S.discordance(["MET", "MET", "UNMET"]) == pytest.approx(2 / 3)
    assert S.discordance(["MET"] * 5) == 0.0
    assert S.discordance(["MET"]) is None                  # 不足 2 次判定


def test_cross_discordance_hand_computed():
    # gold=["MET","MET","UNMET"] vs mut=["UNMET"]*3：9 对中 6 对不一致 → 2/3
    assert S.cross_discordance(["MET", "MET", "UNMET"], ["UNMET"] * 3) == pytest.approx(2 / 3)
    assert S.cross_discordance([], ["MET"]) is None


# ---------- 复现 Huynh et al. 2026（arXiv:2605.06283）的 CI 下标约定 ----------
def test_huynh_diff_ci_index_convention_exact():
    """用一个**确定性**的 diff_fn 把下标约定钉死：差值 = 重抽样本的均值。

    构造：units = 0..999 各一次。把 diff_fn 换成"直接返回第 k 次重抽的序号"不现实，
    故改用可解析检验的办法 —— 令 diff_fn 返回样本第一个元素，则 1000 次重抽得到
    1000 个来自 units 的独立抽样；排序后第 25 / 975 个（1-based）就是经验 2.5%/97.5% 分位。
    这里只断言：返回的两个值确实是排序后 1-based 第 25 与第 975 个元素。
    """
    import random as _r
    units = list(range(1000))
    seen = []

    def diff_fn(sample):
        seen.append(float(sample[0]))
        return float(sample[0])

    lo, hi = S.huynh_diff_ci(units, diff_fn, n_boot=1000, rng=_r.Random(0))
    srt = sorted(seen)
    assert len(srt) == 1000
    assert lo == srt[24]            # 1-based 第 25 个 → 0-based 24
    assert hi == srt[974]           # 1-based 第 975 个 → 0-based 974


def test_huynh_diff_ci_bonferroni_three_conditions():
    import random as _r
    units = list(range(1000))
    seen = []

    def diff_fn(sample):
        seen.append(float(sample[0]))
        return float(sample[0])

    lo, hi = S.huynh_diff_ci(units, diff_fn, n_boot=1000, n_conditions=3,
                             rng=_r.Random(0))
    srt = sorted(seen)
    assert lo == pytest.approx((srt[7] + srt[8]) / 2)        # 第 8、9 个取平均
    assert hi == pytest.approx((srt[990] + srt[991]) / 2)    # 第 991、992 个取平均


def test_huynh_diff_ci_differs_from_project_convention_by_one_index():
    """与本项目既有 bootstrap_ci_py 的下标**故意相差一位**，两者都要保留。"""
    assert S._idx(25, 1000) == 24
    assert int(0.025 * 1000) == 25          # bootstrap_ci_py 的 0-based 下标
    assert S._idx(975, 1000) == 974
    assert int(0.975 * 1000) == 975


def test_huynh_diff_ci_edge_cases():
    import random as _r
    assert all(math.isnan(v) for v in S.huynh_diff_ci([], lambda s: 1.0))
    with pytest.raises(ValueError):
        S.huynh_diff_ci([1, 2], lambda s: 1.0, n_conditions=4)
    # 全部重抽都算不出差值 → NaN 而不是崩
    assert all(math.isnan(v) for v in
               S.huynh_diff_ci([1, 2], lambda s: float("nan"), n_boot=10, rng=_r.Random(1)))


# ------------------- 复现 Weng et al. 2026（arXiv:2605.06161）的 item 级 cluster BCa
def test_norm_ppf_matches_known_quantiles():
    assert S._norm_ppf(0.5) == pytest.approx(0.0, abs=1e-9)
    assert S._norm_ppf(0.975) == pytest.approx(1.959964, abs=1e-6)
    assert S._norm_ppf(0.025) == pytest.approx(-1.959964, abs=1e-6)
    assert S._norm_ppf(0.01) == pytest.approx(-2.326348, abs=1e-6)   # 走 plow 分支
    assert S._norm_ppf(0.99) == pytest.approx(2.326348, abs=1e-6)    # 走 phigh 分支
    assert S._norm_cdf(0.0) == pytest.approx(0.5)
    assert S._norm_cdf(1.959964) == pytest.approx(0.975, abs=1e-6)
    for p in (0.001, 0.2, 0.5, 0.8, 0.999):                          # 两函数互逆
        assert S._norm_cdf(S._norm_ppf(p)) == pytest.approx(p, abs=1e-8)
    with pytest.raises(ValueError):
        S._norm_ppf(0.0)


def test_bca_ci_clustered_degenerates_to_percentile_when_symmetric():
    """对称分布上 z0≈0、a≈0，BCa 应退回 percentile 区间（这里与理论 CI 比对）。"""
    import random as _r
    rng = _r.Random(20260916)
    units = [rng.gauss(0.0, 1.0) for _ in range(400)]
    lo, hi = S.bca_ci_clustered(units, lambda s: sum(s) / len(s),
                                n_boot=2000, rng=_r.Random(7))
    se = 1.0 / math.sqrt(400)                       # 均值的理论标准误
    assert lo == pytest.approx(-1.96 * se, abs=4 * se / 10)
    assert hi == pytest.approx(+1.96 * se, abs=4 * se / 10)
    assert lo < 0 < hi                              # 真值 0 落在区间内


def test_bca_ci_clustered_shifts_for_skewed_statistic():
    """右偏统计量上 BCa 的偏差校正应把区间整体推离朴素 percentile。"""
    import random as _r
    units = [float(x) for x in range(1, 61)]
    stat = lambda s: (sum(v ** 3 for v in s) / len(s)) ** (1 / 3)   # noqa: E731
    bca = S.bca_ci_clustered(units, stat, n_boot=2000, rng=_r.Random(11))
    pct = S.bootstrap_ci_py(units, stat, n_boot=2000, rng=_r.Random(11))
    assert bca != pct                       # 校正确实生效
    assert bca[0] < bca[1]
    assert bca[0] < stat(units) < bca[1]    # 点估计仍在区间内


def test_bca_ci_clustered_respects_item_clustering():
    """把同一 item 的多条判定捆成一个 unit 后，区间应比按条重抽更宽（相关性被承认）。"""
    import random as _r
    rng = _r.Random(3)
    # 20 个 item，每个 10 条完全相同的判定 → item 内相关性为 1，有效样本量只有 20
    items = [[rng.choice([0.0, 1.0])] * 10 for _ in range(20)]
    flat = [v for it in items for v in it]
    mean = lambda s: sum(s) / len(s)                                # noqa: E731
    clustered = S.bca_ci_clustered(items, lambda s: mean([v for it in s for v in it]),
                                   n_boot=1000, rng=_r.Random(5))
    naive = S.bca_ci_clustered(flat, mean, n_boot=1000, rng=_r.Random(5))
    assert (clustered[1] - clustered[0]) > (naive[1] - naive[0])


def test_bca_ci_clustered_edge_cases():
    import random as _r
    assert all(math.isnan(v) for v in S.bca_ci_clustered([], lambda s: 1.0))
    # 点估计算不出来 → NaN 而不是崩
    assert all(math.isnan(v) for v in
               S.bca_ci_clustered([1, 2], lambda s: None, n_boot=10, rng=_r.Random(1)))
    # 常数统计量：重抽分布退化为一个点，区间上下界相等而非报错
    lo, hi = S.bca_ci_clustered([1, 2, 3], lambda s: 7.0, n_boot=50, rng=_r.Random(2))
    assert lo == hi == 7.0


def test_bca_ci_clustered_coverage_is_near_nominal():
    """蒙特卡洛覆盖率检验：真值已知时 95% 区间应盖住约 95% 次。

    这是对 BCa 实现的**唯一真正的正确性检验** —— 手算 BCa 的分位数不现实，
    但"名义 95% 是否真的 95%"可以直接模拟。构造与 Δflip 同形的数据：
    每个 item 3 个 certified 条件的翻转指示 + 一个 jitter 值，
    真值 = Pflip − E[jitter]。300 次试跑的完整结果（2026-09-16 20:55 实测）：
        n=500 真值 +5.0pp → 93.7%；n=300 真值 +1.0pp → 95.0%；n=200 真值 +18.0pp → 93.0%
    本测试为保持速度只跑 n=200、60 次，故阈值放宽到 [0.85, 1.0]。
    """
    import random as _r
    rng = _r.Random(11)
    n, pf, q = 200, 0.20, 0.06
    truth = pf - q / 3                  # jitter_i = 1/3 以概率 q，否则 0

    def dflip(sample):
        fl = [x for u in sample for x in u[0]]
        jt = [u[1] for u in sample]
        return sum(fl) / len(fl) - sum(jt) / len(jt) if fl and jt else None

    cov = 0
    for _ in range(60):
        units = [([1.0 if rng.random() < pf else 0.0 for _ in range(3)],
                  (1 / 3 if rng.random() < q else 0.0)) for _ in range(n)]
        lo, hi = S.bca_ci_clustered(units, dflip, n_boot=300, rng=rng)
        cov += lo <= truth <= hi
    assert 0.85 <= cov / 60 <= 1.0, f"覆盖率 {cov/60:.0%} 偏离名义 95% 太多"


# ------------------------------------------------------------ 分层抽样的名额分配
def test_alloc_largest_remainder_hits_the_exact_total():
    got = S.alloc_largest_remainder({"a": 100, "b": 50, "c": 10}, 40)
    assert sum(got.values()) == 40
    assert got == {"a": 25, "b": 13, "c": 2}     # 手算：比例 62.5/31.25/6.25 → 25/13/2


def test_alloc_largest_remainder_never_exceeds_stock():
    got = S.alloc_largest_remainder({"big": 1000, "tiny": 2}, 100)
    assert got["tiny"] <= 2 and sum(got.values()) == 100


def test_alloc_largest_remainder_returns_all_stock_when_short():
    """库存不够时给全部而不是报错 —— 小数据集上抽样脚本要能跑通。"""
    assert S.alloc_largest_remainder({"a": 3, "b": 2}, 100) == {"a": 3, "b": 2}


def test_alloc_largest_remainder_is_insertion_order_independent():
    """并列余数按标签升序破平，结果不依赖 dict 的插入顺序（可复现）。"""
    a = S.alloc_largest_remainder({"x": 7, "y": 7, "z": 7}, 10)
    b = S.alloc_largest_remainder({"z": 7, "y": 7, "x": 7}, 10)
    assert a == b and sum(a.values()) == 10


# ------------------------------- F3.5：bootstrap 双侧 p（develop agent（F3.5 判定提示稳健性分析），2026-10-16 14:10）
def test_bootstrap_p_two_sided_hand():
    # 10 个重抽值，≤ 0 的 2 个、≥ 0 的 8 个 → p = 2·(1 + 2)/(1 + 10) = 6/11
    d = [-2, -1, 1, 2, 3, 4, 5, 6, 7, 8]
    assert S.bootstrap_p_two_sided(d) == pytest.approx(6 / 11)
    # 全部 > 0：p = 2·1/11（加一口径的下限）；对称时截到 1
    assert S.bootstrap_p_two_sided([1] * 10) == pytest.approx(2 / 11)
    assert S.bootstrap_p_two_sided([-1, 1]) == 1.0
    # null 可移动；NaN 忽略；全 NaN → NaN
    assert S.bootstrap_p_two_sided([1, 2, 3, float("nan")], null=2) == pytest.approx(1.0)
    assert math.isnan(S.bootstrap_p_two_sided([float("nan")]))


# ------------------------------------------------- Fleiss κ / 两两一致率（F3.7，2026-10-20 develop agent（G11–G16 人类锚点））
def test_fleiss_kappa_hand_computed():
    # 3 人 × 3 单元：P_i = 1, 1/3, 1/3 → P̄ = 5/9；p_A = 6/9, p_B = 3/9 → P̄_e = 5/9 → κ = 0
    assert S.fleiss_kappa([["A", "A", "A"], ["A", "A", "B"], ["A", "B", "B"]]) == pytest.approx(0.0, abs=1e-12)
    # 完全一致且两类各半：P̄ = 1，P̄_e = 1/2 → κ = 1
    assert S.fleiss_kappa([["A", "A"], ["B", "B"]]) == pytest.approx(1.0)


def test_fleiss_kappa_equals_panel_fleiss_icc_on_binary():
    from lib.panel import fleiss_icc
    rng = np.random.default_rng(7)
    X = (rng.random((5, 40)) < 0.7).astype(float)          # 5 人 × 40 单元
    units = [["M" if X[a, i] else "U" for a in range(5)] for i in range(40)]
    assert S.fleiss_kappa(units) == pytest.approx(fleiss_icc(X), abs=1e-12)


def test_fleiss_kappa_edge_cases():
    assert math.isnan(S.fleiss_kappa([]))
    assert math.isnan(S.fleiss_kappa([["A", "A"], ["A", "A"]]))          # P̄_e = 1
    with pytest.raises(ValueError):
        S.fleiss_kappa([["A", "A"], ["A", "B", "B"]])                     # 人数不等
    with pytest.raises(ValueError):
        S.fleiss_kappa([["A"], ["B"]])                                    # 每单元 < 2 人


def test_pairwise_agreement_hand_computed():
    # 5:0 → 1；4:1 → 12/20 = 0.6；3:2 → (6 + 2)/20 = 0.4；单元等权平均 = 2/3
    u = [["A"] * 5, ["A"] * 4 + ["B"], ["A"] * 3 + ["B"] * 2]
    assert S.pairwise_agreement(u) == pytest.approx(2 / 3)
    assert S.pairwise_agreement([["A"], ["A", "B"]]) == pytest.approx(0.0)  # 单人单元跳过
    assert math.isnan(S.pairwise_agreement([["A"]]))
